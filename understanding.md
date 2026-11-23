# CV26 Assignment 3: What we are doing and how

The assignment builds two **generative models**: models that learn to produce new images resembling
their training data.

| | Part A (100 pts) | Part B (50 bonus pts) |
|---|---|---|
| Model | Variational autoencoder (VAE), plus a conditional VAE (CVAE) | Diffusion model (DDPM) |
| Data | MNIST digits, 28×28 grey | AFHQ cat faces, shrunk to 32×32 colour |
| Our code | `assignment3/vae.py` | `A3_PartB/diffusion.py` |
| Deliverable | Notebook with outputs | Loss curve, FID curve, forward/backward figures |

The optional Parts 5–6 repeat Part B with 10,000 training steps instead of 1,000.

---

## Part A: Variational autoencoder

### The idea
An **encoder** compresses an image into a small vector `z` (the *latent*, 15 numbers here). A **decoder**
rebuilds the image from `z`.

A plain autoencoder does this too, but its `z` space has gaps: decode a random `z` and you get garbage.
A VAE fixes that in two ways:

1. The encoder outputs a **distribution** for each image (a mean and a variance per latent dimension),
   not a single point.
2. The loss pushes all those distributions toward a standard normal, N(0, I).

After training, any `z` drawn from N(0, I) decodes to a plausible digit.

### Encoder (`VAE.__init__`)
```
image (1×28×28) → Flatten (784) → [Linear → ReLU] × 3 (width 400) → mu (15)
                                                                  → logvar (15)
```
- The hidden width of 400 is our choice; the notebook only requires that it is the same everywhere.
- `mu` and `logvar` come from two separate linear layers.
- The network predicts **log-variance**, not variance. A log-variance can be any real number, so the
  layer needs no constraint, and it is numerically stabler.

### Reparametrization trick (`reparametrize`)
We need a random `z` drawn from N(mu, sigma²), but gradients cannot flow through a random draw.
So the randomness is moved outside the network:

```
eps   ~ N(0, I)
sigma = exp(0.5 * logvar)
z     = mu + sigma * eps
```

`z` is now an ordinary function of `mu` and `logvar`, so backpropagation works. The distribution of `z`
is unchanged.

### Decoder (`VAE.__init__`)
```
z (15) → [Linear → ReLU] × 3 (width 400) → Linear (784) → Sigmoid → reshape to 1×28×28
```
The Sigmoid keeps each pixel in [0, 1], matching the data and the loss below.

### Forward pass (`VAE.forward`)
`x → encoder → (mu, logvar) → reparametrize → z → decoder → x_hat`. It returns `x_hat`, `mu` and `logvar`,
because the loss needs all three.

### Loss (`loss_function`)
```
loss = [ BCE(x_hat, x) + KL ] / N

BCE = binary cross-entropy, summed over all pixels
KL  = -0.5 * sum( 1 + logvar - mu² - exp(logvar) ),  summed over latent dimensions
N   = batch size
```

- **Reconstruction term (BCE).** The output should match the input pixel by pixel. Alone, this gives a
  plain autoencoder.
- **KL divergence term.** A penalty for how far the encoder's distribution N(mu, sigma²) is from the
  prior N(0, I). This keeps the `z` space gap-free and makes sampling possible.

The two pull against each other: good reconstruction wants distinct, narrow codes; the KL term wants
them all to look like N(0, I). Together they are the negative of the **ELBO** (evidence lower bound),
a computable lower bound on the log-probability of the data. Minimising the loss maximises that bound.

### What the notebook does after training
- **Generation.** Draw random `z` from N(0, I), run only the decoder, and get new digits.
- **Latent interpolation.** Decode points on the straight line between two random `z` vectors. Smooth
  transitions from one digit to another show the latent space is well organised.

### Conditional VAE (`CVAE`)
Same architecture, with the digit label supplied as a one-hot vector `c` (10 numbers):

| | VAE | CVAE |
|---|---|---|
| Encoder input | image (784) | image + label (784 + 10) |
| Decoder input | `z` (15) | `z` + label (15 + 10) |

- In `CVAE.forward` the image is flattened by hand and joined to `c` with `torch.cat`, so the CVAE
  encoder has no `Flatten` layer.
- Since the label is supplied, `z` only has to capture style (slant, thickness), not which digit it is.
- At generation time you pick `c`, so you choose which digit to draw. The notebook generates one of
  each digit using `torch.eye(10)` as the labels.

---

## Part B: Diffusion model (DDPM)

### The idea
1. **Forward process (fixed, nothing learned).** Gradually destroy an image with Gaussian noise over
   T = 50 steps, until only noise is left.
2. **Reverse process (learned).** Train a network to undo one step of noising.
3. **Generation.** Start from pure noise and apply the learned reverse step 50 times.

Images are scaled to [-1, 1] for all of this.

### Forward process (`q_sample`)
Each step keeps a fraction `α_t` of the signal and adds a little noise:

```
x_t = sqrt(α_t) * x_{t-1} + sqrt(1 - α_t) * noise
```

Let `ᾱ_t` be the running product `α_1 · α_2 · … · α_t`. Then you can jump from the clean image `x_0`
straight to any step, with no loop:

```
x_t = sqrt(ᾱ_t) * x_0 + sqrt(1 - ᾱ_t) * eps,      eps ~ N(0, I)
```

`ᾱ_t` is the share of the original image left at step `t`. In our setup it goes from 0.998 at the first
step to about 1e-6 at the last, so the image ends as pure noise.

### Noise schedule (`cosine_schedule`, used in `__init__`)
The schedule decides how fast `ᾱ_t` falls. The cosine schedule (Nichol & Dhariwal, 2021) is:

```
ᾱ_t = f(t) / f(0),    f(t) = cos²( (t/T + s) / (1 + s) · π/2 ),    s = 0.008
α_t = clip( ᾱ_t / ᾱ_{t-1}, 0.001, 1 )
```

It destroys information evenly across the steps, rather than mostly in the early ones as a linear
schedule does. `__init__` computes it once and stores every derived coefficient as a buffer, so the
values move to the GPU with the model:

| Buffer | Formula | Used for |
|---|---|---|
| `sqrt_alphas_cumprod` | `sqrt(ᾱ_t)` | forward process |
| `sqrt_one_minus_alphas_cumprod` | `sqrt(1 - ᾱ_t)` | forward process, x₀ estimate |
| `sqrt_recip_alphas_cumprod` | `1 / sqrt(ᾱ_t)` | x₀ estimate |
| `posterior_mean_coef_xt` | `sqrt(α_t)(1 - ᾱ_{t-1}) / (1 - ᾱ_t)` | reverse step mean |
| `posterior_mean_coef_x0` | `sqrt(ᾱ_{t-1})(1 - α_t) / (1 - ᾱ_t)` | reverse step mean |
| `posterior_variance` | `(1 - ᾱ_{t-1}) / (1 - ᾱ_t) · (1 - α_t)` | reverse step noise |

`ᾱ` before the first step is defined as 1 (no noise yet). The code uses 0-indexed steps, so `t = 0`
is the handout's `t = 1`.

### What the network learns
The network is a **U-Net** (`unet.py`, provided). It takes the noisy image `x_t` and the step number
`t`, and predicts the noise `eps` that was added.

Why predict noise? If you know the noise, you know the clean image: rearranging the forward formula
gives

```
x_0 = ( x_t - sqrt(1 - ᾱ_t) * eps ) / sqrt(ᾱ_t)
```

The handout shows that training this noise predictor is equivalent to maximising the ELBO of the
diffusion model.

### Training (Algorithm 1: `forward` and `p_losses`)
For each batch:
1. `forward` picks a random step `t` for each image, uniformly from 0 to 49.
2. `p_losses` noises each image to its step with a known `eps` (via `q_sample`).
3. The U-Net predicts `eps` from `(x_t, t)`.
4. The loss is the **L1 distance** between predicted and true noise.

The trainer uses batch size 32, learning rate 1e-3, and accumulates gradients over 2 batches per
optimiser step.

### The reverse step
If we knew the clean image `x_0`, the exact distribution of the previous image given the current one
would be a Gaussian with known mean and variance (handout Eq. 7):

```
mean     = coef_xt * x_t + coef_x0 * x_0
variance = posterior_variance
```

We do not know `x_0` while generating, so we substitute the network's estimate of it.

### Sampling (Algorithm 2: `sample`, `p_sample_loop`, `p_sample`)
`sample` draws pure noise of shape (batch, 3, 32, 32). `p_sample_loop` then runs `p_sample` for
t = 49 down to 0. Each `p_sample` call:

1. Predicts the noise: `eps = model(x_t, t)`.
2. Estimates the clean image `x0_hat` with the formula above, and clamps it to [-1, 1]. The clamp
   stops early, poor estimates from drifting out of range.
3. Computes the mean of the previous image as the weighted mix of `x_t` and `x0_hat`.
4. Adds fresh noise scaled by `sqrt(posterior_variance)`, except at the final step, which returns
   the mean alone.

At the end the result is clamped and rescaled from [-1, 1] to [0, 1] for saving.

### The `extract` helper
Each image in a batch can be at a different step. `extract(buffer, t, shape)` looks up the coefficient
for each image's `t` and reshapes it to (batch, 1, 1, 1), so it multiplies cleanly against a batch of
images.

### Evaluation: FID
**FID (Fréchet Inception Distance)** scores sample quality:

1. A pretrained Inception network turns real and generated images into feature vectors.
2. Each set of features is summarised by its mean and covariance.
3. FID is the distance between the two summaries. **Lower is better.**

Every `save_and_sample_every` steps the trainer generates 512 images and compares them with the
training cats resized to 32×32, using the `clean-fid` package.

### The parts
| Part | What it shows | Where it comes from |
|---|---|---|
| 1 (10 pts) | Training loss over 1,000 steps | wandb `loss` chart |
| 2 (20 pts) | FID every 100 steps; should trend down | wandb `fid` chart (run with `--fid`) |
| 3 (10 pts) | A training batch noised to 0%, 25%, 50%, 75%, 99% of T (steps 0, 12, 25, 37, 49) | `--visualize`, `forward_diffusion` |
| 4 (10 pts) | The 99% noisy images denoised back, shown at the same steps | `--visualize`, `backward_diffusion` |
| 5 (ungraded) | Samples after 10,000 training steps | final `sample_*.png` |
| 6 (ungraded) | Parts 3 and 4 with the 10,000-step model | `--visualize` |

In Part 4, the 99% noisy images have essentially none of the original left (`ᾱ` ≈ 1e-6). So the
backward pass does not recover the original cats; it generates new ones from that noise.

---

## VAE and diffusion side by side

| | VAE | Diffusion |
|---|---|---|
| Path from image to noise | Learned encoder, one jump to a 15-number code | Fixed noising, 50 small steps, same size as the image |
| What is learned | Encoder and decoder | Only the denoiser (U-Net) |
| Training target | Reconstruct the image, keep codes near N(0, I) | Predict the noise that was added |
| Generation | One decoder pass | 50 denoiser passes |
| Typical result | Fast but blurry | Slower but sharper |
