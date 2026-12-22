# Make an image with ComfyUI 0.49.3

Check **Settings → Subscription** for an eligible paid plan and a positive compute unit balance. Free trials don’t qualify. Read the [Colab FAQ](https://research.google.com/colaboratory/faq.html#disallowed-activities) and check the usage rate. Setup and transfers can use compute units. Colab doesn’t guarantee access, a GPU or a minimum session length.

1. Choose a GPU under **Runtime → Change runtime type**. Click ▶ beside **Show workshop controls** below. Check free disk space and GPU memory (VRAM).
2. For public files, keep **This session only** and leave **Use Colab secret HF_TOKEN** unchecked. For Drive or gated files, see **Optional settings** first.
3. Confirm eligibility and balance. Click **Start ComfyUI**. Keep the session address private.

Free managed runtimes without a positive balance prohibit working primarily through a web interface. Restrictions can return when units run out. Never host services for others or bypass access, session or idle limits.

## Install one model

Close **Get Started With A Template** with **×** if shown. Click the downward arrow in the left sidebar to open **Atelier Models**. No model installs automatically.

- Click **Show catalog**, set **Folder** to `checkpoints` and type `base` in **Search**. This only filters names. Private notebooks also offer **Prepared selection**.
- Open **Model card, license and terms**. Confirm the file is an **all-in-one checkpoint** for image generation compatible with `CheckpointLoaderSimple` (diffusion model, text encoder and VAE together). Skip video models, upscalers, refiners, split components and add-ons.
- Check permissions and memory requirements. If the size is missing, click **Check size**. Click **Install** and wait for verification even at 100%. Click **Refresh lists** if prompted.

## Run and save

1. In **Workflows**, open `text-to-image.json` or `image-to-image.json`. Close the sidebar to reveal node 1. Click the canvas and press the period key (`.`) for **Fit View**. If labels look tiny, zoom in.
2. Select the installed file in node **1**. Describe the image in **2**, for example “A paper boat on a quiet lake at sunrise.”
   - **Text to image** — Set the size in **3**. Leave **4** unchanged.
   - **Image to image** — In **3**, upload an image you have permission to use. In **4**, lower `denoise` for smaller changes or raise it for larger ones.
3. Click **Run**. Right-click the preview, choose **Save Image** and check your download. **The Drive cache does not save images.**
4. Click **Stop ComfyUI**, then **Runtime → Disconnect and delete runtime**. Temporary files disappear. Drive copies remain. Closing the tab alone can leave units in use.

## Optional settings

Stop and restart ComfyUI to change cache or token settings.

- **Read from Drive** reuses verified copies in `AtelierImages/models`. **Read and save to Drive** also attempts backups. Allow local space for all files plus at least 4 MiB. If Drive fails, local storage still works.
- **Gated files** — Accept Hugging Face terms and wait for approval. Store a limited read token only in Colab **Secrets** as `HF_TOKEN`. Grant access and check **Use Colab secret HF_TOKEN** only if you trust this notebook. Never paste tokens into cells, links or messages.
- **Direct Hugging Face link** — In **Files and versions**, copy the download link. Remove `?download=true` before pasting into **File link**. Use only `https://huggingface.co/` links containing `/resolve/` and ending in `.safetensors`, without credentials, parameters or signatures. Set **Folder (required)** to `checkpoints`.

## If a transfer stops

Check **Transfer details**. **Resume tracking** checks status without resubmitting. Wait for other transfers and check the model picker before retrying **Install** on the same file in this session. Without a trusted SHA-256 hash, the download restarts alongside the partial copy. Allow space for both. If the cache is ambiguous, keep files together, save results and restart in a fresh session without Drive.
