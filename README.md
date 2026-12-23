# ComfyUI image and video workshop for Google Colab

Create an image, edit a picture or make a short video.

## Before you start

This workshop takes a few manual steps in Colab and ComfyUI. It isn’t a ready-to-use app. You need compute included in an eligible paid Colab or Google AI plan and a **positive compute unit balance**. Check both under **Settings → Subscription**, on the account that holds the plan. Free trials don’t qualify. Preparation can use units. No GPU or session length is guaranteed. [Colab FAQ](https://research.google.com/colaboratory/faq.html)

Allow time for dependencies, interface startup, model transfers from Hugging Face, Drive or your computer, verification and first load. A new runtime repeats setup. Start with one choice. SDXL Base transfers about **6.5 GiB** on disk. GPU memory (VRAM) is separate.

**[Open in Colab](https://colab.research.google.com/github/omnitouy/comfyui-colab-workshop/blob/main/ComfyUI.ipynb)** · [Download ComfyUI.ipynb](https://raw.githubusercontent.com/omnitouy/comfyui-colab-workshop/main/ComfyUI.ipynb) · [Full guide](GUIDE.md) · [Troubleshooting](GUIDE.md#troubleshooting)

## Keep an AI assistant beside you

You can open Colab directly without Git or AI. For help, open your favorite assistant in split screen from the optional clone through setup, your first workflow, daily use and troubleshooting.

```text
Guide me step by step through https://github.com/omnitouy/comfyui-colab-workshop
Read README.md and, for a custom list, README-AGENTS.md. Explain waits and costs first.
```

Keep session links, Cloudflare codes, tokens, private data and unredacted logs out of chat.

## Your first image

1. Choose a GPU under **Runtime → Change runtime type**. Click ▶ beside **Show workshop controls**.
2. Confirm eligibility and balance, then click **Start ComfyUI**. Wait for the embedded view. The optional [Cloudflare tab](GUIDE.md#optional-cloudflare-tab) stays off.
3. Close **Get Started with a Template** if shown. Open **Atelier Models** with the left download arrow.
4. Choose **Create image → SDXL Base 1.0**. Read **Model card, license and terms**. Click **Install all files** and wait for **File verified.**
5. Click **Open workflow**, then close the sidebar. If needed, click the canvas and press `.` for **Fit View**. Describe your image in the new ComfyUI tab and click **Run**.
6. Right-click the preview, choose **Save Image** and check your download.
7. Click **Stop ComfyUI**, then **Runtime → Disconnect and delete runtime** to release compute.

Try [editing or video](GUIDE.md#choose-what-to-make) next. [Local checks](GUIDE.md#what-was-tested) don’t cover live Colab or GPU generation.

![The notebook connects to a temporary Colab machine for an image preview in ComfyUI.](assets/workshop.svg)

## Optional: your own model list

For other files, follow the [agent guide](README-AGENTS.md) with a complete copy.

```sh
git clone https://github.com/omnitouy/comfyui-colab-workshop.git
cd comfyui-colab-workshop
```

Upload only `ComfyUI.local.ipynb` in Colab under **File → Open notebook → Upload**. Keep it and `models.local.json` private.

[MIT license](LICENSE) · [Other software and model terms](DEPENDENCIES.md)
