# ComfyUI 0.49.3 image and video workshop

**Start here:** scroll to the code cell below and click ▶ beside **Show workshop controls**. For a GPU, first select one under **Runtime → Change runtime type**.

## Before you start

This step-by-step workshop isn’t a ready-to-use app. Check **Settings → Subscription** for an eligible paid Colab or Google AI plan with a **positive compute unit balance**. Free trials don’t qualify. Preparation uses compute units. No GPU or session length is guaranteed. Without that balance, free runtimes forbid working mainly in a web UI ([Colab FAQ](https://research.google.com/colaboratory/faq.html#disallowed-activities)). Never host for others or bypass limits.

Expect waits for setup, model transfers from Hugging Face, Drive or your computer (even files you own), verification and first load. A new runtime repeats setup. SDXL Base 1.0 transfers about **6.5 GiB**, Qwen-Image about **28 GiB**. GPU memory (VRAM) is separate from disk space.

For help, keep your AI assistant in split screen:

> Guide me through https://github.com/omnitouy/comfyui-colab-workshop step by step. Explain costs first.

Never share session links, Cloudflare codes, tokens, private data or unredacted logs.

## Start and create

1. Check disk space and VRAM. For public files, keep the default settings.
2. Confirm your plan and balance, click **Start ComfyUI** and wait for the embedded view.
3. Close **Get Started with a Template** if shown. Open **Atelier Models** (downward arrow, left) and choose one:
   - **Create image → SDXL Base 1.0** (from text)
   - **Edit image → FLUX.2 Klein 4B FP8 (distilled)** (picture and instruction)
   - **Make video → Wan 2.2 TI2V 5B** (wide picture and motion)
4. Read each **Model card, license and terms**, click **Install all files** and wait for verification, even at 100%. Closing the sidebar or **Stop after this file** pauses; **Resume installation** continues.
5. Click **Open workflow**, close the sidebar, click the canvas and press the period key (`.`) for **Fit View** (zoom in if needed). Fill the empty boxes, using only pictures you may edit, and click **Run**.

## Save and stop

Right-click a picture for **Save Image**. Download MP4 clips from Colab **Files** in `AtelierImages/ComfyUI/output/video`. **File → Export** downloads the workflow and **File → Open** reloads it. Check your downloads, click **Stop ComfyUI**, then **Runtime → Disconnect and delete runtime**. Closing the tab can leave units in use.

## Options

- **Browser tab**, only where tunnels are allowed: **Enable protected Cloudflare tab** puts a sign-in page on the Internet, and Cloudflare carries your pictures and prompts ([terms](https://www.cloudflare.com/website-terms/)). Keep link and code private. **Stop external access** revokes them.
- **Drive:** choose **Read from Drive** before starting, then **Install all files** ([folder setup](https://github.com/omnitouy/comfyui-colab-workshop/blob/main/GUIDE.md#use-files-you-already-have)). Drive doesn’t save your results.
- **Your own checkpoint:** check its terms and size, then install an **all-in-one checkpoint** into `checkpoints` from **Prepared selection** or **Direct Hugging Face link** (`/resolve/` or `/blob/` `.safetensors` URL; only `?download=true` may follow, never credentials). Select it in **Workflows** ([details](https://github.com/omnitouy/comfyui-colab-workshop/blob/main/GUIDE.md#use-your-own-checkpoint-advanced)).
- **Gated files:** accept their terms and wait for approval. Add a limited read token only in Colab **Secrets** as `HF_TOKEN`. Grant access and check **Use Colab secret HF_TOKEN** only if you trust this notebook.

## Troubleshooting

Check **Transfer details**. **Resume tracking** checks status without resending and **Refresh lists** updates ComfyUI. Keep partial files together. [Full guide](https://github.com/omnitouy/comfyui-colab-workshop/blob/main/GUIDE.md) · [Common problems](https://github.com/omnitouy/comfyui-colab-workshop/blob/main/GUIDE.md#troubleshooting)

Keep a private notebook with its recovery file. Live Colab, Cloudflare and GPU generation remain unverified.
