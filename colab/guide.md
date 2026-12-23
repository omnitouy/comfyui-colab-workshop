# ComfyUI 0.49.3 image and video workshop

## Before you start

This workshop takes a few manual steps in Colab and ComfyUI. It isn’t a ready-to-use app. Some paid Colab and Google AI plans include compute. Check **Settings → Subscription** for an eligible paid plan with a **positive compute unit balance**. Free trials don’t qualify. Preparation can use compute units. No GPU or session length is guaranteed.

Allow time for notebook dependencies, ComfyUI startup, then model installation. Even files you own need transfer from Hugging Face, Drive or your computer, verification and first load. A new runtime repeats setup. Choose one path. SDXL Base 1.0 transfers about **6.5 GiB**, Qwen-Image about **28 GiB**. GPU memory (VRAM) is separate from disk space.

You can start without Git or AI. For help from the optional clone through setup, your first workflow, daily use and troubleshooting, keep your favorite AI assistant in split screen.

> Guide me through https://github.com/omnitouy/comfyui-colab-workshop step by step. Read README.md and, for a custom list, README-AGENTS.md. Explain waits and costs first.

Never share session links, Cloudflare codes, tokens, private data or unredacted logs.

## Start in Colab

Read the [Colab FAQ](https://research.google.com/colaboratory/faq.html#disallowed-activities). Free managed runtimes without a positive balance prohibit primary use through a web UI. Restrictions can return when units run out. Never host for others or bypass limits.

1. Choose a GPU under **Runtime → Change runtime type**. Click ▶ beside **Show workshop controls** below. Check disk space and VRAM.
2. Keep **This session only** and leave **Use Colab secret HF_TOKEN** unchecked for public files. See optional settings below for Drive or gated files.
3. Confirm eligibility and balance. Click **Start ComfyUI**. Wait for the embedded view. **Enlarge ComfyUI** gives it more room. No tunnel opens by default.

## Pick one workflow

Close **Get Started with a Template** if shown. Click the downward arrow on the left for **Atelier Models**. Each use offers three choices. Start with the first one.

- **Create image → SDXL Base 1.0** for a text description.
- **Edit image → FLUX.2 Klein 4B FP8 (distilled)** for a picture and an instruction.
- **Make video → Wan 2.2 TI2V 5B** for a wide picture and a motion description.

1. Check size and each **Model card, license and terms**. Click **Install all files**. Wait for verification even at 100%. Closing the sidebar or clicking **Stop after this file** pauses remaining files. Reopen it and click **Resume installation**.
2. **Open workflow** opens a tab inside ComfyUI. Close the sidebar, click the canvas and press the period key (`.`) for **Fit View**. You can zoom in. Fill in the empty boxes, use only pictures you have permission to edit and click **Run**.
3. Right-click a picture for **Save Image**. Download MP4 clips from Colab **Files** under `AtelierImages/ComfyUI/output/video`. Use **File → Export** in ComfyUI to download the workflow JSON, especially if **Save** fails. Reload it with **File → Open**.

## Optional browser tab

Only if Colab and your environment allow tunnels, click **Enable protected Cloudflare tab**. A public sign-in page opens access to your session. Cloudflare handles traffic including pictures and prompts under its [terms](https://www.cloudflare.com/website-terms/). Keep the link and code private.

Wait for the tool download, verification, tunnel startup and address check. Once the sign-in page responds, click **Open ComfyUI in a new tab**. Paste the separate access code and repeat if asked. If activation fails, continue in the embedded view. The tunnel can end unexpectedly. **Stop external access** revokes access. Enable it again for a new link and code.

## Optional settings and original workflows

- Stop and restart ComfyUI to change settings. Upload existing files from your computer to the [matching Drive folders](https://github.com/omnitouy/comfyui-colab-workshop/blob/main/DEPENDENCIES.md#ready-choices) under `AtelierImages/models`. Choose **Read from Drive**, then click **Install all files** to verify and copy. Nothing imports automatically. **Read and save to Drive** also attempts backups. Allow room locally for all files plus 4 MiB. Save results separately.
- For gated files, accept terms and wait for approval. Store a limited read token only in Colab **Secrets** as `HF_TOKEN`. Grant access and check **Use Colab secret HF_TOKEN** only if you trust this notebook.
- For the two original **Workflows**, use **Prepared selection** or **Advanced · Install individual files**. Under **Direct Hugging Face link**, paste a public `https://huggingface.co/` URL with `/resolve/` or `/blob/`, a revision and a `.safetensors` path. Only the optional `?download=true` suffix is accepted. Never paste credentials or signed links.
- Choose `checkpoints` for an **all-in-one checkpoint** compatible with `CheckpointLoaderSimple`. Verify terms and size, then click **Install**. Open `text-to-image.json` or `image-to-image.json` in **Workflows**. Select the checkpoint in node 1, describe the result in 2 and set dimensions or upload a picture in 3. If opening fails, use **Can’t open or save a workflow? Export or recover JSON** above the view.

## Troubleshooting and shutdown

Check **Transfer details**. **Resume tracking** checks status without resending. Use **Refresh lists** if prompted. Check the model picker before retrying. Keep partial files together. Without a trusted hash, a transfer may restart alongside the partial copy.

Check your downloads, click **Stop ComfyUI**, then **Runtime → Disconnect and delete runtime**. Closing a tab can leave units in use. Saved notebooks don’t update themselves. After saving your work, open the updated notebook in a fresh runtime. Keep private notebook and recovery files together.

[Full guide and local test scope](https://github.com/omnitouy/comfyui-colab-workshop/blob/main/GUIDE.md) · Live Colab, Cloudflare and GPU generation remain unverified.
