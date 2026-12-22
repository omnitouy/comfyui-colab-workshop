# Dependencies and licenses

## What this repository includes

The [MIT License](LICENSE) covers this workshop's original code and documentation. This includes the notebook, builder, launcher, both workflows, illustrations and the `atelier_models` extension with its transfer engine. Keep the copyright and permission notices with copies or substantial portions of this work.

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

The launcher requires PyTorch and protects the installed versions of `torch`, `torchvision` and [TorchAudio](https://github.com/pytorch/audio) (BSD 2-Clause). The [ComfyUI requirements file](https://github.com/Comfy-Org/ComfyUI/blob/a75193d3fb7218b5bc53d8be6f2542a6cbcc5def/requirements.txt) lists other packages, including [PyYAML](https://github.com/yaml/pyyaml) (MIT). Without `aria2c`, new transfers run sequentially.

## Catalog and models

**Show catalog** retrieves public [ComfyUI-Manager 4.6 catalog metadata](https://github.com/Comfy-Org/ComfyUI-Manager/blob/4f43344425839148ad345f73f10f827b1f308246/comfyui_manager/model-list.json) on demand. The engine pins the revision, checks the SHA-256 hash and filters entries by supported format and destination. [Manager's code](https://github.com/Comfy-Org/ComfyUI-Manager/blob/4f43344425839148ad345f73f10f827b1f308246/LICENSE.txt) is licensed under GPL v3. The workshop does not install Manager or bundle its code or catalog. Check the terms for the catalog data separately before reusing it.

The workshop includes no model weights. You choose each file to install from Hugging Face. Check the model publisher's access, use and redistribution terms under **Model card, license and terms** before installing it. Colab and Drive rules apply separately to their respective services.

## Local testing

- [pytest](https://github.com/pytest-dev/pytest) (MIT) runs the Python tests. [nbformat](https://github.com/jupyter/nbformat) (BSD 3-Clause) validates notebook structure. Panel tests use IPython and ipywidgets. Route tests use aiohttp 3.14.5.
- [Node.js](https://nodejs.org/) is used only for the JavaScript sidebar tests. The built-in modules in Node.js 24 suffice without installing npm packages.

[Getting started](README.md) · [README for AI agents](README-AGENTS.md)
