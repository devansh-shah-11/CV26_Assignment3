# CV26 Assignment 3: How to run (Colab or Kaggle)

You fill in the `.py` files. The notebooks stay as the course provided them; you only replace
their placeholders (paths and flags) and add a few small helper cells.

| File | Status |
|---|---|
| `assignment3/vae.py` | **Part A solution** (all TODOs filled) |
| `A3_PartB/diffusion.py` | **Part B solution** (all TODOs filled) |
| `A3_PartB/trainer.py` | 3 small bug fixes (see bottom) |
| `assignment3/variational_autoencoders.ipynb`, `A3_PartB/run_diffusion.ipynb` | Unchanged starter notebooks. You run them and fill in their placeholders. |

### What to submit
- **Part A:** one zip containing `variational_autoencoders.ipynb` **with all outputs** and `vae.py`.
- **Part B:** `diffusion.py`, `trainer.py`, plus evidence for Parts 1–4: the wandb loss and FID charts, and the
  forward/backward figures. The simplest option is to also hand in `run_diffusion.ipynb` with its outputs.
  Ask the TA if you're unsure how they want the figures.

Use **one GPU** in both environments. Every command below works the same on Colab and Kaggle; only the paths differ.

---

## Part A: VAE (about 10 minutes of GPU time)

### Colab
1. Upload the `assignment3/` folder to Google Drive, e.g. `MyDrive/CV26/A3/assignment3/`.
2. Open `variational_autoencoders.ipynb` from Drive with Colab. Then **Runtime → Change runtime type → T4 GPU**.
3. In the cell with the TODO, set:
   ```python
   GOOGLE_DRIVE_PATH_AFTER_MYDRIVE = 'CV26/A3/assignment3'
   ```
4. **Runtime → Run all**. Expected results:
   - Reparametrization error ≤ 1e-4 and loss error ≤ 1e-5.
   - VAE and CVAE loss under about 120 after 10 epochs.
   - `vae_generation.jpg` and `conditional_vae_generation.jpg` saved to that Drive folder.
5. **File → Download → .ipynb** to get the notebook with outputs.

### Kaggle
1. Kaggle → **Create → New Notebook**, then **File → Import Notebook** and upload `variational_autoencoders.ipynb`.
2. Right panel → **Session options**:
   - **Accelerator: GPU T4 x2**. Only one GPU is used. Prefer it over P100, which newer PyTorch builds may not support.
   - **Internet: On**. This is needed to download MNIST. Kaggle requires a phone-verified account for GPU and internet.
3. Upload the code: **Add Input → Upload → New Dataset**, add `vae.py` and `a3_helper.py`, and name it e.g. `cv-a3-vae`.
4. **Skip** the `drive.mount(...)` cell. Replace the body of the `GOOGLE_DRIVE_PATH` cell with:
   ```python
   import os, shutil, glob
   GOOGLE_DRIVE_PATH = '/kaggle/working/assignment3'
   os.makedirs(GOOGLE_DRIVE_PATH, exist_ok=True)
   for f in glob.glob('/kaggle/input/**/*.py', recursive=True):   # copy code to a writable folder
       shutil.copy(f, GOOGLE_DRIVE_PATH)
   print(os.listdir(GOOGLE_DRIVE_PATH))
   ```
   If the list doesn't show `vae.py` and `a3_helper.py`, run `!ls -R /kaggle/input` to see where the input landed.
5. Run the remaining cells in order. Then **File → Download notebook** to get it with outputs.
   - If you change `vae.py` later, upload a new dataset version. You can also overwrite the copy with a
     `%%writefile /kaggle/working/assignment3/vae.py` cell, then restart the kernel.

---

## Part B: Diffusion (DDPM)

### Prerequisites (both environments)
- **wandb account.** Get an API key at <https://wandb.ai/authorize>. The loss and FID charts appear in project
  `DDPM_AFHQ`, one run per `--save_folder` name.
  - `main.py` runs as a subprocess (`!python main.py`), so it **can't prompt** for the key. Log in from the
    notebook first (see below), or you'll get `api_key not configured (no-tty)`.
- **Dependencies.** The starter `pip install -r requirements.txt` pins `scipy==1.11.1`, which has no wheel for
  Python 3.12 (current Colab). If that cell fails, or downgrades scipy, run this instead:
  ```
  !pip install -q clean-fid einops wandb
  ```
  torch, torchvision, Pillow, tqdm and scipy are already installed on both platforms.
- **Dataset size.** About 6.5 GB zipped and roughly as much unzipped. Keep it on the machine's local disk, not on
  Drive or in `/kaggle/working`. Free Drive has 15 GB, Kaggle's `/kaggle/working` caps at 20 GB, and reading
  15k small files from Drive is very slow.

### Runs to do
All runs share these flags:
`--time_steps 50 --image_size 32 --batch_size 32 --learning_rate 1e-3 --unet_dim 16`

| Handout part | Extra flags | `--save_folder` | Time on T4 |
|---|---|---|---|
| **1** loss curve (10 pts) | `--train_steps 1000 --save_and_sample_every 100` | `$OUT/ddpm_1k` | 5–10 min |
| **2** FID curve (20 pts) | `--train_steps 1000 --save_and_sample_every 100 --fid` | `$OUT/ddpm_1k_fid` | 15–60 min |
| **3 + 4** forward/backward (20 pts) | `--load_path $OUT/ddpm_1k/model.pt --visualize` | `$OUT/ddpm_1k` | about 1 min |
| **5** 10k-step model (ungraded) | `--train_steps 10000 --save_and_sample_every 1000` | `$OUT/ddpm_10k` | about 2 h |
| **6** forward/backward with the 10k model (ungraded) | `--load_path $OUT/ddpm_10k/model.pt --visualize` | `$OUT/ddpm_10k` | about 1 min |

Notes:
- The trainer creates `--save_folder` but **not its parents**, so run `mkdir -p $OUT` first. Don't end the path
  with `/`, because the wandb run name is taken from its last part.
- The Part 2 run also logs loss. If you're short on time, it can provide both the Part 1 and Part 2 charts.
- `--visualize` logs `forward_diffusion` and `backward_diffusion` to wandb. It also writes
  `forward_diffusion.png` and `backward_diffusion.png` into `--save_folder`.
- The final sample grid is `sample_9.png` in each run's folder; this name is correct for both the 1k and 10k
  settings. The per-checkpoint samples are in `sample_ddpm_*/`.
- A warning that the DataLoader asked for 16 workers but only 2 or 4 CPUs exist is harmless.

### Colab
1. Upload the `A3_PartB/` folder to Drive, e.g. `MyDrive/A3_PartB/`, and open `run_diffusion.ipynb` from there.
   Select **T4 GPU**.
2. Run the mount cell, and set its `%cd` line to your folder (`%cd /content/drive/MyDrive/A3_PartB/`).
3. **Dataset (recommended deviation):** download the zip once into Drive, but unzip it onto the fast local disk.
   Run this in place of the starter's download cell. Re-run it in every new session; the unzip takes a few minutes.
   ```
   !mkdir -p ./data /content/data
   ![ -f ./data/afhq_v2.zip ] || gdown 1-1npXlqCw1CYQ5SBbrlSgZdA9TEwZre4 -O ./data/afhq_v2.zip
   ![ -d /content/data/train/cat ] || unzip -q ./data/afhq_v2.zip -d /content/data
   !ls /content/data/train/cat | wc -l
   ```
   If your Drive is short on space, download straight to `/content/data/afhq_v2.zip` instead. That repeats the
   download every session.
4. Install the dependencies (see Prerequisites), then log in to wandb in a new cell:
   ```python
   import wandb; wandb.login()
   ```
5. Fill in the starter training cell for each row of the table. Use `OUT=./runs` so checkpoints persist in Drive,
   and `--data_path /content/data/train`. For example, Part 1:
   ```
   !mkdir -p ./runs
   !python main.py \
       --data_path /content/data/train \
       --save_folder ./runs/ddpm_1k \
       --time_steps 50 --image_size 32 --batch_size 32 --learning_rate 1e-3 --unet_dim 16 \
       --train_steps 1000 --save_and_sample_every 100
   ```
   Then Parts 3 and 4, in the starter's visualize cell:
   ```
   !python main.py \
       --data_path /content/data/train \
       --load_path ./runs/ddpm_1k/model.pt \
       --save_folder ./runs/ddpm_1k \
       --time_steps 50 --image_size 32 --batch_size 32 --learning_rate 1e-3 --unet_dim 16 \
       --visualize
   ```
   To show a figure inline: `from IPython.display import Image; Image('./runs/ddpm_1k/forward_diffusion.png')`
6. For the 2-hour Part 5 run, keep the tab open. Colab disconnects idle sessions.

### Kaggle
1. **Create → New Notebook → File → Import Notebook** and upload `run_diffusion.ipynb`. Set
   **Accelerator: GPU T4 x2** and **Internet: On**.
2. Upload the code: **Add Input → Upload → New Dataset**, add all `A3_PartB/*.py` files, and name it e.g.
   `cv-a3-ddpm`. **Skip** the Drive cell and use this one instead:
   ```
   !mkdir -p /kaggle/working/A3_PartB
   !find /kaggle/input -name "*.py" -path "*ddpm*" -exec cp {} /kaggle/working/A3_PartB/ \;
   %cd /kaggle/working/A3_PartB
   !ls
   ```
   If `ls` comes back empty, check `!ls -R /kaggle/input` and fix the path.
3. **Dataset.** Put it in `/tmp`, outside `/kaggle/working`, because of the 20 GB output cap:
   ```
   !mkdir -p /tmp/data && df -h /tmp
   !gdown 1-1npXlqCw1CYQ5SBbrlSgZdA9TEwZre4 -O /tmp/data/afhq_v2.zip
   !unzip -q /tmp/data/afhq_v2.zip -d /tmp/data && rm /tmp/data/afhq_v2.zip
   !ls /tmp/data/train/cat | wc -l
   ```
   - If gdown fails with *"Too many users have viewed or downloaded this file recently"*, wait and retry.
   - Alternatively, add a public AFHQ dataset from Kaggle as an input (search "AFHQ" or "animal faces") and point
     `--data_path` at its `train` folder. The folder only needs to contain `cat/*.jpg` or `cat/*.png`. That copy is
     read-only, and the trainer handles that by writing the FID reference images into the results folder.
4. **wandb.** Go to **Add-ons → Secrets**, add `WANDB_API_KEY`, attach it to the notebook, then run:
   ```python
   import os
   from kaggle_secrets import UserSecretsClient
   os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
   ```
   The `!python main.py` subprocesses inherit this variable.
5. Install the dependencies (see Prerequisites). Run the table rows with `--data_path /tmp/data/train` and
   `--save_folder /kaggle/working/runs/<name>`, after `!mkdir -p /kaggle/working/runs`. The commands are otherwise
   the same as the Colab examples.
6. For Part 5, use **Save Version → Save & Run All (Commit)** so the 2-hour run continues in the background with
   the browser closed. Everything in `/kaggle/working` (checkpoints and PNGs) appears under the version's
   **Output** tab. Since `/tmp` is empty in a committed run, the dataset cells must be part of the notebook.
   Kaggle's GPU quota is 30 h/week, and sessions are capped at 12 h.

---

## Changes made to `trainer.py`, and why
1. **Checkpoint saved at every sampling step.** The starter only saved `model.pt` when `--fid` was set, so the
   Part 5 run (no FID) left no model for Part 6.
2. **FID reference folder.** The starter compared against `<data>/val`. That folder holds cat + dog + wild at
   512 px, or is missing. It now uses the training cats resized to `image_size`, in `<data>/fid_ref_cat_32`, or
   in the results folder when the data folder is read-only. This matches the starter's own comment, "resize the
   images in the training set".
3. **Visualization logging.** Current wandb versions reject a 4-D image batch in `wandb.Image`, so the
   forward/backward batches are logged as grids instead. They are also saved as PNGs.
