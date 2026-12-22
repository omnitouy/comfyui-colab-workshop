# ComfyUI image workshop for Google Colab

Turn a description into an image or transform a picture you upload. Both workflows run in Colab, so you don’t need a powerful GPU at home.

**You need an eligible paid plan and a positive compute unit balance.** Check **Settings → Subscription** in Colab and read the [official Colab FAQ](https://research.google.com/colaboratory/faq.html). Free trials don’t qualify. Setup and downloads can use units. Colab doesn’t guarantee a GPU or a minimum session length.

**[Open in Colab](https://colab.research.google.com/github/omnitouy/comfyui-colab-workshop/blob/main/ComfyUI.ipynb)** · [Download ComfyUI.ipynb](https://raw.githubusercontent.com/omnitouy/comfyui-colab-workshop/main/ComfyUI.ipynb) · [Full guide](GUIDE.md) · [Troubleshooting](GUIDE.md#troubleshooting)

![Open the notebook on your computer, use compute units in Colab and preview the image in ComfyUI.](assets/workshop.svg)

## Make your first image

Start in your browser without Git or a coding agent. For a downloaded notebook, choose **File → Open notebook → Upload** in Colab.

1. Choose a GPU under **Runtime → Change runtime type**. Click ▶ beside **Show workshop controls**. Check free disk space and GPU memory (VRAM).
2. For public files, keep **This session only** and leave **Use Colab secret HF_TOKEN** unchecked. [Gated files require extra steps](GUIDE.md#files-that-require-a-token). Confirm eligibility and balance, then click **Start ComfyUI**. Keep the session address private.
3. Close **Get Started With A Template** with **×** if it appears. Click the downward arrow in the left sidebar to open **Atelier Models**. No model installs automatically.
4. Click **Show catalog**, set **Folder** to `checkpoints` and type `base` in **Search**. This only filters names. Open **Model card, license and terms**. Confirm the file is an [all-in-one checkpoint](GUIDE.md#choose-a-checkpoint) for image generation that works with `CheckpointLoaderSimple`. Skip video models, upscalers, refiners, split components and add-ons.
5. Check the license and memory requirements. Use **Check size** if needed. Click **Install** and wait for verification. Click **Refresh lists** if prompted.
6. In **Workflows**, open `text-to-image.json`. Close the sidebar, click the canvas and press `.` for **Fit View**. Select the installed file in node **1**. In node **2**, try “A paper boat on a quiet lake at sunrise, soft watercolor washes.”
7. Click **Run**. Right-click the preview and choose **Save Image**. Check the file on your device. To edit an image, [try `image-to-image.json`](GUIDE.md#make-and-save-an-image).

**When you finish**, click **Stop ComfyUI**, then **Runtime → Disconnect and delete runtime**. Closing the tab alone can leave units in use.

## Prepare a model list with a coding agent

Give your agent the full project folder and [README for AI agents](README-AGENTS.md).

```sh
git clone https://github.com/omnitouy/comfyui-colab-workshop.git
cd comfyui-colab-workshop
```

Copy this request and adapt the goal.

```text
Use my local copy of https://github.com/omnitouy/comfyui-colab-workshop
Read AGENTS.md and README-AGENTS.md. I want to turn sketches into
watercolor illustrations. Help me choose one checkpoint for both workflows.
Review it with me. Edit only models.json and build with --local.
Keep both outputs private. Never send them to GitHub.
Only ComfyUI.local.ipynb goes into Colab via File → Open notebook → Upload.
```

Keep `models.local.json` for recovery. In **Atelier Models**, use **Prepared selection** and click **Install** yourself.

[MIT license](LICENSE) for original work only · [Other software and model terms](DEPENDENCIES.md)
