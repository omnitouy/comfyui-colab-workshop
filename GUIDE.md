# ComfyUI workshop guide

[Quick start](README.md) · [Choose a checkpoint](#choose-a-checkpoint) · [Make and save an image](#make-and-save-an-image) · [Troubleshooting](#troubleshooting)

## Check your Colab account

Sign in to [Google Colab](https://colab.research.google.com/) with the account that holds your plan. Under **Settings → Subscription**, confirm you have an **eligible paid plan and a positive compute unit balance**. Paid Colab plans and some Google AI plans may qualify. Eligibility varies by region. Free trial benefits do not qualify.

Read the [Colab FAQ on restricted activities](https://research.google.com/colaboratory/faq.html#disallowed-activities) before starting.

- **Eligibility.** Free managed runtimes without a positive balance prohibit using a web interface like ComfyUI as the primary way to work. Sessions can end without warning. An eligible paid plan with units remaining can lift that particular restriction. Do not use a free managed runtime for this workshop.
- **Cost and availability.** Colab charges compute units for using the machine. Check your balance and the displayed usage rate. Setup and transfers can consume units too. Free-tier restrictions can return when your balance runs out. No plan guarantees access, a GPU or a session length.
- **Privacy.** General Colab rules still apply. Keep the session address private. Do not host services for others or bypass remote access, session duration or inactivity limits. This project claims no endorsement from Google.

## Open a notebook

The notebook is a standalone `.ipynb` file. Both versions include the same two workflows. Neither downloads a model until you click **Install**.

- **Choose as you go.** [Open the public notebook in Colab](https://colab.research.google.com/github/omnitouy/comfyui-colab-workshop/blob/main/ComfyUI.ipynb) or [download ComfyUI.ipynb](https://raw.githubusercontent.com/omnitouy/comfyui-colab-workshop/main/ComfyUI.ipynb). The model list starts empty.
- **Bring a prepared list.** Follow the [optional setup with a coding agent](README.md#prepare-a-model-list-with-a-coding-agent). Tell the agent what you want to make, how you intend to use it and your resource limits. Keep both `ComfyUI.local.ipynb` and its recovery file `models.local.json` private. Never send either to GitHub.

For a file on your computer, choose **File → Open notebook → Upload** in Colab and select only the `.ipynb` file. To rebuild a private notebook, keep the previous pair together and follow the [recovery instructions](README-AGENTS.md#recovery).

## Start ComfyUI

1. Under **Runtime → Change runtime type**, select an available GPU (graphics processor).
2. Click ▶ beside **Show workshop controls**. Check free disk space and **VRAM**, the GPU's memory. A file can fit on disk but need more VRAM to run. The panel shows sizes in MiB (mebibytes) and GiB (gibibytes). One GiB equals 1,024 MiB. On CPU, generation may be slow.
3. For a public file, leave **Cache** at **This session only** and **Use Colab secret HF_TOKEN** unchecked. For other options, see [model storage](#model-storage) and [files that require a token](#files-that-require-a-token) before starting.
4. Confirm your eligibility and positive balance, then click **Start ComfyUI**. Wait for the app to appear inside the notebook. You can also click **Open in a new tab**. To change the cache or token settings, click **Stop ComfyUI**, change the options and start it again.

### Model storage

| Cache setting | What happens |
| --- | --- |
| **This session only** (default) | Keep model files on the temporary Colab machine. |
| **Read from Drive** | Reuse verifiable model copies from `AtelierImages/models` on Google Drive. |
| **Read and save to Drive** | Also try to back up models in that folder. |

If you choose Drive, authorize the connection at startup. The workshop uses local storage if the connection fails. Even with Drive, you need local space for ComfyUI, the images and all model files, plus **at least 4 MiB** of transfer space. Save images separately.

### Files that require a token

For a gated file, accept the conditions on Hugging Face and wait for approval. Create a read token limited to the required files. Store it only in Colab **Secrets** as `HF_TOKEN`. If you trust the notebook, grant it access and check **Use Colab secret HF_TOKEN**.

With this option enabled, the notebook reads the token at startup and passes it in memory only to the ComfyUI server. It does not write the token to disk. The server sends it only to the Hugging Face Hub after an access denial. Never put a token in a model list, cell, URL, message or log.

## Choose a checkpoint

If **Get Started With A Template** appears, close it with **×**. Click the downward arrow in the left sidebar to open **Atelier Models**. You can install more files here without restarting ComfyUI.

![Browse the catalog or open a prepared list. Check the license and size, install the file, then select it in node 1. Both paths also accept direct links.](assets/install.svg)

| Source | How to find a file |
| --- | --- |
| B · Catalog | Click **Show catalog**, set **Folder** to `checkpoints` and type `base` in **Search**. This filters filenames and repository names. |
| A · Prepared list | In a private notebook, find your file under **Prepared selection**. The catalog is still available. |
| Direct link | Expand **Direct Hugging Face link**. Paste the [clean file address](#copy-a-direct-link) into **File link** and set **Folder (required)** to `checkpoints`. |

Open **Model card, license and terms** for the file. Even the first result in `checkpoints` could be an upscaler or a video model. The folder, the word `base` and the `.safetensors` extension cannot establish compatibility.

Both workflows need **one all-in-one image generation checkpoint** compatible with ComfyUI's built-in `CheckpointLoaderSimple` node. Check that the **same file** contains all three parts.

- The **diffusion model** creates the image.
- The **text encoder** interprets your description.
- The **VAE** converts between images and the model's internal format.

Skip video models, upscalers, refiners, separate components and files that only add to another model. If the card leaves compatibility unclear, choose another file. Check access conditions, permitted uses and memory requirements before installing.

### Copy a direct link

Open **Files and versions** in the Hugging Face repository. Right-click the download icon on the file's row and copy the link address. Remove `?download=true` **before** pasting. The field clears addresses containing parameters. Use a link that starts with `https://huggingface.co/`, contains `/resolve/` and ends in `.safetensors`. Never use credentials, parameters or a temporary signed address from a redirect.

### Install and verify

1. Compare the file size with free disk space. If the size is missing, click **Check size** to look it up without downloading the model.
2. Click **Install** for one file at a time. Watch the bytes, percentage and speed. **Transfer details** keeps recent readings even for fast transfers. Wait for verification or an error message. Reaching 100% alone does not confirm success.
3. The sidebar requests a list update automatically. If the update is unconfirmed, click **Refresh lists**. You still choose the file in the workflow yourself.

The catalog loads on request. The workshop checks a pinned version of the public ComfyUI-Manager 4.6 metadata against its SHA-256 hash and filters out unsafe or unsupported formats and destinations. The notebook bundles no catalog.

## Make and save an image

1. In **Workflows**, open `text-to-image.json` or `image-to-image.json`. Each box on the canvas is a step called a **node**. The checkpoint, description and any input image start blank.
2. Close the **Workflows** sidebar to reveal node 1. Click an empty spot on the canvas and press the period key (`.`) for **Fit View**. If the node labels look tiny, zoom in.
3. In **1 · Choose an all-in-one checkpoint**, select the installed file. In **2 · Describe the image**, enter a prompt, for example “A paper boat on a quiet lake at sunrise, soft watercolor washes.” The optional text box lets you describe what to avoid.
4. Set up nodes **3** and **4** for your workflow.

   | Workflow | First try |
   | --- | --- |
   | [text-to-image.json](workflows/text-to-image.json) | Set the width and height in pixels. Leave the sampling settings in node 4 unchanged. |
   | [image-to-image.json](workflows/image-to-image.json) | Upload an image you have permission to use. Lower `denoise` to stay close to the original, or raise it for a bigger change. |

5. Click **Run**. In **Preview · Right-click to save**, right-click the result and choose **Save Image**. Check the file on your device. **The Drive cache does not save images.**

## Release the machine

Save your results first. Closing a tab can leave the server running and units in use. Click **Stop ComfyUI** in the notebook to stop the app. Colab still has the machine allocated. Choose **Runtime → Disconnect and delete runtime** to release it. Temporary files disappear. Saved Drive copies remain.

## Troubleshooting

| Problem | What to do |
| --- | --- |
| Blank frame | Check your Colab connection and startup message. Try **Open in a new tab**. Stop and restart ComfyUI if necessary. |
| No catalog results | Clear **Search**, broaden the folder filter or use a [direct link](#copy-a-direct-link). Check compatibility before installing. |
| Access denied (401 or 403) | Check Hugging Face permissions and [access to `HF_TOKEN`](#files-that-require-a-token). Stop and restart ComfyUI after changes. |
| Low disk space or VRAM | For disk space, choose a smaller file. For VRAM, reduce image dimensions or choose a less demanding model. |
| Tracking stopped | Reopen **Atelier Models** or click **Resume tracking**. This checks status without submitting another request. |
| Installation request unconfirmed | If another transfer appears, wait for it to finish. Check the workflow's model picker before clicking **Install** again. |
| Transfer interrupted | Click **Install** for the same file in the same session. Without a trusted SHA-256 hash for verification, the workshop preserves partial files in a `.resume-…` folder and starts over. Allow room for both copies. |
| Size or hash mismatch | Check the file source and revision before retrying. |
| Ambiguous cache after a crash | An empty file or two names pointing to one file may remain. Keep the files together and delete nothing. If only Drive is affected, use the verified local copy. Otherwise save your results and start a fresh session without Drive. |
| Drive unavailable | Check permissions and free space on Drive. If only the backup failed, the verified local copy remains usable. |
| Model missing from the workflow | Check that installation finished in `models/checkpoints/`. Click **Refresh lists** if offered. |

**What local tests cover.** The CPU check exercises server discovery with empty files. It loads no weights and runs no sidebar JavaScript. The JavaScript tests simulate the interface. Colab in a browser, GPU execution, Drive and gated access with a real Hugging Face account need separate verification.

[Quick start](README.md) · [README for AI agents](README-AGENTS.md) · [Dependencies and licenses](DEPENDENCIES.md)
