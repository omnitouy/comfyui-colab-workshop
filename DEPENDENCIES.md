# Dependencies and licenses

## What this repository includes

The [MIT License](LICENSE) covers this workshop's original code and documentation. This includes the notebook, builder, launcher, both original workflows, the nine ready-choice graphs in [presets/](presets/), illustrations and the `atelier_models` extension with its transfer engine. Keep the copyright and permission notices with copies or substantial portions of this work.

Third-party programs, catalog data and model weights are distributed separately under their own terms. If you distribute a combined work that includes ComfyUI or its frontend, GPL v3 may require you to provide the corresponding source code. Check each component's license and notices for other obligations.

## In the runtime

Colab provides the Python environment. **Start ComfyUI** fetches the pinned ComfyUI source from Comfy-Org and uses pip to install its requirements, including the frontend. The launcher allows only one custom extension, `atelier_models`. It uses the built-in sidebar and native command for refreshing lists.

| Software and source | Purpose | Software license |
| --- | --- | --- |
| [Python](https://docs.python.org/3/license.html) | Notebook execution and local assembly | PSF 2.0 and associated notices |
| [Colab Python tools](https://github.com/googlecolab/colabtools/blob/b82964b68358d9e6304689cc3db59b5e035a88ad/LICENSE) | Secrets, Drive access and display in Colab | Apache 2.0 |
| [IPython](https://github.com/ipython/ipython) and [ipywidgets](https://github.com/jupyter-widgets/ipywidgets) | Display panel and buttons | BSD 3-Clause |
| [Git](https://github.com/git/git/blob/master/COPYING) and [pip](https://github.com/pypa/pip) | Fetch source code and install packages | GPL v2 for Git, MIT for pip |
| [ComfyUI 0.49.3](https://github.com/Comfy-Org/ComfyUI/blob/a75193d3fb7218b5bc53d8be6f2542a6cbcc5def/LICENSE) | Run workflows | GPL v3 |
| [ComfyUI frontend 1.61.21](https://github.com/Comfy-Org/ComfyUI_frontend/blob/1082394b04f364e9298afc4a00741fff05ecc423/LICENSE) | Edit nodes and preview images | GPL v3 |
| [aiohttp](https://github.com/aio-libs/aiohttp) | ComfyUI server and extension routes. ComfyUI requires at least 3.11.8. | `Apache-2.0 AND MIT` for version 3.14.5 used in tests |
| [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) and [TorchVision](https://github.com/pytorch/vision) | Computation and image processing | BSD 3-Clause with additional notices depending on the distribution |
| [aria2](https://github.com/aria2/aria2) | Optional external program. The engine uses `aria2c` for segmented transfers when available. | GPL v2 or later |
| [cloudflared 2026.12.2 for Linux amd64](https://github.com/cloudflare/cloudflared/releases/download/2026.12.2/cloudflared-linux-amd64) | Optional HTTP/2 Quick Tunnel to the local sign-in gateway | [Apache 2.0](https://github.com/cloudflare/cloudflared/blob/2026.12.2/LICENSE) |

**Enable protected Cloudflare tab** downloads the official executable on demand and verifies its size (40,733,367 bytes) and SHA-256 (`758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2`) before use. The external service has [separate Cloudflare terms](https://www.cloudflare.com/website-terms/). Read the [privacy, permission and shutdown notes](GUIDE.md#optional-cloudflare-tab) before enabling it. The embedded Colab view requires no tunnel.

The launcher requires PyTorch and protects the installed versions of `torch`, `torchvision` and [TorchAudio](https://github.com/pytorch/audio) (BSD 2-Clause). The [ComfyUI requirements file](https://github.com/Comfy-Org/ComfyUI/blob/a75193d3fb7218b5bc53d8be6f2542a6cbcc5def/requirements.txt) lists other packages, including [PyYAML](https://github.com/yaml/pyyaml) (MIT). Without `aria2c`, new transfers run sequentially.

## Catalog and models

**Show catalog** retrieves public [ComfyUI-Manager 4.6 catalog metadata](https://github.com/Comfy-Org/ComfyUI-Manager/blob/4f43344425839148ad345f73f10f827b1f308246/comfyui_manager/model-list.json) on demand. The engine pins the revision, checks the SHA-256 hash and filters entries by supported format and destination. [Manager's code](https://github.com/Comfy-Org/ComfyUI-Manager/blob/4f43344425839148ad345f73f10f827b1f308246/LICENSE.txt) is licensed under GPL v3. The workshop does not install Manager or bundle its code or catalog. Check the terms for the catalog data separately before reusing it.

The workshop includes no model weights. You choose each file to install from Hugging Face. Check the model publisher's access, use and redistribution terms under **Model card, license and terms** before installing it. Colab and Drive rules apply separately to their respective services.

## Ready choices

The nine ready choices in **Atelier Models** name files on Hugging Face, each pinned to an exact commit, size and SHA-256. The workshop hosts none of them, and nothing downloads until you click **Install all files**. The terms below are those each publisher showed in December 2026. They can change, and this table is not legal advice. Read the model card and license before you use a model or share its results.

| Ready choice | Repository and files | Terms shown by the publisher |
| --- | --- | --- |
| SDXL Base 1.0 (create and edit) | [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0): `checkpoints/sd_xl_base_1.0.safetensors` | [CreativeML Open RAIL++-M](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md), with use restrictions |
| FLUX.1 Schnell (FP8) | [Comfy-Org/Flux-1-Schnell](https://huggingface.co/Comfy-Org/Flux-1-Schnell), repackaged from [black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell): `checkpoints/flux1-schnell-fp8.safetensors` | Apache 2.0 |
| Qwen-Image (August 2025, FP8) | [Comfy-Org/Qwen-Image](https://huggingface.co/Comfy-Org/Qwen-Image), repackaged from [Qwen/Qwen-Image](https://huggingface.co/Qwen/Qwen-Image): `diffusion_models/qwen_image_fp8_e4m3fn.safetensors`, `text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors`, `vae/qwen_image_vae.safetensors` | Apache 2.0 |
| Qwen Image Edit 2509 FP8 | [Comfy-Org/Qwen-Image-Edit](https://huggingface.co/Comfy-Org/Qwen-Image-Edit), repackaged from [Qwen/Qwen-Image-Edit-2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509): `diffusion_models/qwen_image_edit_2509_fp8_e4m3fn.safetensors`. Same text encoder and VAE as Qwen-Image | Apache 2.0 |
| FLUX.2 Klein 4B FP8 (distilled) | [black-forest-labs/FLUX.2-klein-4b-fp8](https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-fp8): `diffusion_models/flux-2-klein-4b-fp8.safetensors`. Text encoder and VAE from [Comfy-Org/Flux-2-Klein-4B](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B): `text_encoders/qwen_3_4b.safetensors`, `vae/flux2-vae.safetensors` | Apache 2.0 for both repositories |
| LTX-Video 2B v0.9.5 | [Lightricks/LTX-Video](https://huggingface.co/Lightricks/LTX-Video): `checkpoints/ltx-video-2b-v0.9.5.safetensors`. Text encoder from [comfyanonymous/flux_text_encoders](https://huggingface.co/comfyanonymous/flux_text_encoders): `text_encoders/t5xxl_fp8_e4m3fn_scaled.safetensors` | [Open RAIL-M license for LTXV 0.9.5](https://huggingface.co/Lightricks/LTX-Video/blob/main/ltx-video-2b-v0.9.5.license.txt), with use restrictions. The encoder repository shows Apache 2.0 |
| Stable Video Diffusion XT | [stabilityai/stable-video-diffusion-img2vid-xt](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt): `checkpoints/svd_xt.safetensors` | [Stability AI Community License](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt/blob/main/LICENSE.md). Commercial use requires registering with Stability AI, and an enterprise license above US$1 million in annual revenue |
| Wan 2.2 TI2V 5B | [Comfy-Org/Wan-2.2](https://huggingface.co/Comfy-Org/Wan-2.2), repackaged from [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B): `diffusion_models/wan2.2_ti2v_5B_fp16.safetensors`, `text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors`, `vae/wan2.2_vae.safetensors` | Apache 2.0 |

Each path is the folder and file name under ComfyUI's `models` folder, and under `AtelierImages/models` on Drive. The Wan ready choice still uses the repository's former name, `Comfy-Org/Wan_2.2_ComfyUI_Repackaged`, which Hugging Face redirects.

## Local testing

- [pytest](https://github.com/pytest-dev/pytest) (MIT) runs the Python tests. [nbformat](https://github.com/jupyter/nbformat) (BSD 3-Clause) validates notebook structure. Panel tests use IPython and ipywidgets. Route tests use aiohttp 3.14.5.
- [Node.js](https://nodejs.org/) is used only for the JavaScript sidebar tests. The built-in modules in Node.js 24 suffice without installing npm packages.
- The optional CPU checks use an existing ComfyUI 0.49.3 environment and download no model weights.

[Getting started](README.md) · [README for AI agents](README-AGENTS.md)
