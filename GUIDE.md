# ComfyUI workshop guide

[Quick start](README.md) · [Choose what to make](#choose-what-to-make) · [Save your work](#save-your-work) · [Troubleshooting](#troubleshooting)

## Before you start

This workshop involves a few manual steps in Colab and ComfyUI. It isn’t a ready-to-use app. Open Colab directly without Git or AI, or keep your favorite AI assistant in split screen for the optional clone, setup, your first workflow, daily use and troubleshooting ([request to copy](README.md#keep-an-ai-assistant-beside-you)). Never share session links, Cloudflare codes, tokens, private data or unredacted logs.

The work runs on compute included in some paid Colab and Google AI plans. You need an eligible plan and a positive compute unit balance ([check yours](#check-your-colab-account)). No plan guarantees a GPU or a session length. Units can be used while you are still preparing.

Choose one model to begin. A fresh **SDXL Base 1.0** install transfers about **6.5 GiB**, and **Qwen-Image** about **28 GiB**. These are disk sizes. GPU memory (VRAM) is separate. Each preparation stage takes time.

| Stage | What happens | What you see | New runtime |
| --- | --- | --- | --- |
| 1. Notebook dependencies | Colab fetches ComfyUI and installs its packages | **Installing ComfyUI 0.49.3 and checking PyTorch versions…** | Repeat |
| 2. ComfyUI interface | The server and its sidebar start | **Starting on GPU and checking ComfyUI and its extension…** | Repeat |
| 3. Model files | Download from Hugging Face or transfer from Drive or your computer, then verify | Progress in **Atelier Models** | Copy and verify again, even with cached files |
| 4. First run | The model loads into memory | The first **Run** is slower | Repeat |

Already have the model files? There is no automatic import. They still have to reach the Colab machine, be verified and be loaded. See [files you already have](#use-files-you-already-have).

## Check your Colab account

Sign in to [Google Colab](https://colab.research.google.com/) with the account that holds your plan. Under **Settings → Subscription**, confirm you have an **eligible paid plan and a positive compute unit balance**. Paid Colab plans and some Google AI plans may qualify. Eligibility varies by region. Free trial benefits do not qualify.

Read the [Colab FAQ on restricted activities](https://research.google.com/colaboratory/faq.html#disallowed-activities) before starting.

- **Eligibility.** Free managed runtimes without a positive balance prohibit using a web interface like ComfyUI as the primary way to work. Sessions can end without warning. An eligible paid plan with units remaining can lift that particular restriction. Do not use a free managed runtime for this workshop.
- **Cost and availability.** Colab charges compute units for using the machine. Check your balance and the displayed usage rate. Setup and transfers can consume units too. Free-tier restrictions can return when your balance runs out. No plan guarantees access, a GPU or a session length.
- **Privacy.** General Colab rules still apply. Keep the session address private. Do not host services for others or bypass remote access, session duration or inactivity limits. This project claims no endorsement from Google.

## Open a notebook

The notebook is a standalone `.ipynb` file. It holds the nine ready choices and the two original workflows. No model downloads until you click an install button.

- **Choose as you go.** [Open the public notebook in Colab](https://colab.research.google.com/github/omnitouy/comfyui-colab-workshop/blob/main/ComfyUI.ipynb) or [download ComfyUI.ipynb](https://raw.githubusercontent.com/omnitouy/comfyui-colab-workshop/main/ComfyUI.ipynb). Its prepared list is empty.
- **Bring a prepared list.** Follow the [optional setup with a coding agent](README.md#optional-your-own-model-list). Tell the agent what you want to make, how you intend to use it and your resource limits. Keep both `ComfyUI.local.ipynb` and its recovery file `models.local.json` private. Never send either to GitHub.

For a file on your computer, choose **File → Open notebook → Upload** in Colab and select only the `.ipynb` file. To rebuild a private notebook, keep the previous pair together and follow the [recovery instructions](README-AGENTS.md#recovery).

A notebook you saved earlier doesn't update itself. To get changes, download your results, then start again from the current notebook in a new runtime.

## Start ComfyUI

1. Under **Runtime → Change runtime type**, select an available GPU (graphics processor).
2. Click ▶ beside **Show workshop controls**. Check free disk space and **VRAM**, the GPU's memory. A file can fit on disk but need more VRAM to run. Sizes are shown in GiB and MiB (1 GiB = 1,024 MiB). Without a GPU, generation may be very slow.
3. For a first try, keep **Cache** on **This session only** and leave **Use Colab secret HF_TOKEN** unchecked. The ready choices use public files. For other setups, see [model storage](#model-storage) and [files that require a token](#files-that-require-a-token).
4. Tick **I have an eligible paid plan and a positive compute unit balance**, then click **Start ComfyUI**. Wait for **ComfyUI 0.49.3 is ready here in Colab.** Keep the session private.
5. ComfyUI appears inside the notebook cell. **Enlarge ComfyUI** gives it more room. No tunnel starts by default.

To change the cache or token settings, click **Stop ComfyUI**, change them and start again.

### Optional Cloudflare tab

Use the embedded view unless Colab, your account and your environment allow tunnels. A paid plan does not guarantee permission. Follow the [Colab FAQ](https://research.google.com/colaboratory/faq.html#disallowed-activities) and [Cloudflare terms](https://www.cloudflare.com/website-terms/). Never bypass restrictions or host a service for other people.

A Quick Tunnel makes a sign-in page reachable from the public Internet. Cloudflare handles the traffic, including sign-in, prompts, pictures and results. Anyone with the link and code can access your running ComfyUI. Keep both private. Avoid sensitive data.

1. Click **Enable protected Cloudflare tab** in the notebook. Wait while the workshop downloads and verifies the tool, starts the tunnel and checks that the public address reaches this session's sign-in page. The link appears only after that check.
2. Click **Open ComfyUI in a new tab**. Paste the separate **Access code** from the cell. The gateway sets a secure session cookie. You may need to paste the code again if the browser loses it.
3. If activation fails, keep working in the embedded view. The service can be unavailable or stop unexpectedly. For a fresh link and code, click **Stop external access**, then enable it again.
4. **Stop external access** closes the gateway and tunnel while ComfyUI stays open in the cell. **Stop ComfyUI** also closes external access. Closing the browser tab alone leaves it running.

The separate **Try Colab’s deprecated tab** option depends on browser and Colab support and may show a blank page. Keep the notebook open.

### Model storage

| Cache setting | What happens |
| --- | --- |
| **This session only** (default) | Model files stay on the temporary Colab machine and disappear with it. |
| **Read from Drive** | Reuse verifiable model copies from `AtelierImages/models` on Google Drive. |
| **Read and save to Drive** | Also try to back up models in that folder. |

If you choose Drive, authorize the connection at startup. The workshop uses local storage if the connection fails. Drive holds model files only, not your pictures, clips or workflows. Even with Drive, the session needs room for ComfyUI, your results and all model files, plus **at least 4 MiB** of transfer space. Check that Drive has room too: the larger choices need tens of GiB. Backups add time after each download.

### Use files you already have

The workshop doesn't search your Drive. It looks for a model only where it would save it itself: `AtelierImages/models/<folder>/<file name>` in My Drive, for example `AtelierImages/models/checkpoints/sd_xl_base_1.0.safetensors`. The [ready choice files and folders](DEPENDENCIES.md#ready-choices) are listed with their terms.

From your computer, create the matching folders in My Drive and upload each original file there without renaming it. Choose **Read from Drive** before starting. Click **Install all files** for that choice. The workshop checks the SHA-256 hash and copies matching files into the session. A different file cannot be reused. Allow time for both transfers.

### Files that require a token

None of the ready choices needed a token when checked in December 2026. For a gated file from your own list or a direct link, accept the conditions on Hugging Face and wait for approval. Create a read token limited to the required files. Store it only in Colab **Secrets** as `HF_TOKEN`. If you trust the notebook, grant it access and check **Use Colab secret HF_TOKEN**.

With this option enabled, the notebook reads the token at startup and passes it in memory only to the ComfyUI server. It does not write the token to disk. The server sends it only to the Hugging Face Hub after an access denial. Never put a token in a model list, cell, URL, message or log.

## Choose what to make

If **Get Started with a Template** appears, close it with **×**. Click the download arrow in the left sidebar to open **Atelier Models**. Under **What would you like to do?**, choose **Create image**, **Edit image** or **Make video**, then a model. You don't need to search a catalog.

There are three choices for each use, shown here in sidebar order.

| Use | Choice | Files | Size | You provide |
| --- | --- | --- | --- | --- |
| Create image | **SDXL Base 1.0** | 1 | 6.46 GiB | A description |
| Create image | **FLUX.1 Schnell (FP8)** | 1 | 16.05 GiB | A description |
| Create image | **Qwen-Image (August 2025, FP8)** | 3 | 28 GiB | A description, with any words to show |
| Edit image | **FLUX.2 Klein 4B FP8 (distilled)** | 3 | 11.6 GiB | A picture and an instruction |
| Edit image | **Qwen Image Edit 2509 FP8** | 3 | 28 GiB | A picture, one change and what to keep |
| Edit image | **SDXL Base 1.0** | 1 | 6.46 GiB | A picture and a description of the result |
| Make video | **Wan 2.2 TI2V 5B** | 3 | 16.9 GiB | A wide picture and the motion |
| Make video | **LTX-Video 2B v0.9.5** | 2 | 10.71 GiB | A description |
| Make video | **Stable Video Diffusion XT** | 1 | 8.9 GiB | A 16:9 picture, no text |

Larger choices may need more RAM or GPU memory than your Colab machine has. Each card says what it needs. Open its **Model card, license and terms** link first ([summary of terms](DEPENDENCIES.md#ready-choices)). Some files are shared: SDXL uses one file for creating and editing, and both Qwen choices use the same text encoder and VAE. A file already in the session is verified, not downloaded again.

### Install

Click **Install all files**. The workshop downloads and verifies each file in turn, then refreshes ComfyUI's lists. Opening a choice installs nothing.

- Wait for **File verified.** For a choice with three files, wait for **3 of 3 files verified.** Reaching 100% alone does not confirm success.
- **Stop after this file** pauses a choice with several files. Closing **Atelier Models** also pauses it after the current file. Reopen it and click **Resume installation**.
- If a file fails, fix what the message says and click **Resume installation**. The sidebar checks the last transfer. After a restart or another request, it may check earlier files again. Verified local copies can be reused.
- **Resume tracking** reconnects the display without sending a new request.
- **Verify installation** checks the files again.

### Open the workflow

Click **Open workflow**. The ready graph opens in a new tab inside ComfyUI, not a new browser tab, and nothing runs. Close the sidebar, click an empty spot on the canvas and press the period key (`.`) for **Fit View**. Each box is a step called a **node**. Text and picture boxes start empty. Install the files before you click **Run**. Opening a choice again gives a fresh, empty graph.

### Create an image

1. Type in **Describe your image here, then click Run**. SDXL and Qwen-Image also have **What to avoid (optional)**.
2. **Image size** starts at 1024 × 1024. Leave **Sampling settings** unchanged at first.
3. Click **Run**. The first run also loads the model. Right-click the picture in **Right-click the image to save it** and choose **Save Image**.

### Edit a picture

In **1 · Upload an image**, click **choose file to upload** and pick a picture you have permission to use.

- **By instruction** (FLUX.2 Klein or Qwen Image Edit). Write the change in **2 · Write the change you want** (FLUX.2) or **2 · Write one change and what to keep** (Qwen). For example, "Make the jacket red. Keep the face and the background."
- **As a variation** (SDXL). Describe the whole result in **2 · Describe the result you want**. In **Lower denoise for smaller changes**, `denoise` starts at 0.55. Lower it to stay close to your picture, or raise it for a bigger change.

Your picture is resized to about 1 megapixel without cropping. Click **Run**, then right-click the result in **3 · Click Run, then right-click to save** and choose **Save Image**.

### Make a video clip

| Choice | What to do | Clip |
| --- | --- | --- |
| **Wan 2.2 TI2V 5B** | Upload a wide picture in **1 · Upload a wide still image**, then describe the motion in **2 · Describe the motion here, then click Run** | About 2 seconds, 832 × 480 |
| **LTX-Video 2B v0.9.5** | Describe the scene and actions in **Write the scene and actions here, then click Run** | About 2 seconds, 768 × 448 |
| **Stable Video Diffusion XT** | Upload a 16:9 picture in **Upload a 16:9 still image, then click Run**. There is no text box | About 4 seconds, 1024 × 576 |

Wan and Stable Video Diffusion crop your picture from the center to fit the clip. Video needs much more memory and time than a single picture. The clip appears in **Preview and save the MP4**. [Save it](#save-your-work) before you stop.

## Save your work

Nothing reaches your device on its own. Download what you want to keep before you stop.

| What | How |
| --- | --- |
| Pictures | Right-click the preview and choose **Save Image** |
| Video clips | In Colab's left bar, open **Files** (folder icon), go to `AtelierImages/ComfyUI/output/video` and download the MP4 |
| Workflows and your text | In ComfyUI, **File → Export** downloads a `.json` file. **File → Save** only keeps a copy in the temporary session |

The Drive cache stores model files only. Check each download on your device. If a proxy changes `%2F` to `/` in a workflow address, the workshop can still read the two originals and their numbered copies. It cannot save edits through that decoded route. Use **File → Export** before leaving, then **File → Open** and select the downloaded JSON in ComfyUI. Reinstall required models and upload source pictures again on a new runtime.

## Use your own checkpoint (advanced)

Skip this on a first visit. The notebook also keeps two original workflows, `text-to-image.json` and `image-to-image.json`, under **Workflows**. They work with one **all-in-one image checkpoint** that ComfyUI's built-in `CheckpointLoaderSimple` node can load.

![For the original workflows, pick a prepared or catalog file or paste a direct link. Check terms and size, install the checkpoint and select it in node 1.](assets/install.svg)

### Choose a checkpoint

| Source | How to find a file |
| --- | --- |
| Prepared list | A private notebook shows your files under **Prepared selection**. |
| Catalog | Under **Advanced · Install individual files**, open **ComfyUI-Manager catalog** and click **Show catalog**. Set **Folder** to `checkpoints` and type `base` in **Search**. This filters filenames and repository names. |
| Direct link | Under **Advanced · Install individual files**, open **Direct Hugging Face link**. Paste the [clean file address](#copy-a-direct-link) into **File link** and set **Folder (required)** to `checkpoints`. |

Open **Model card, license and terms** for the file. Even the first result in `checkpoints` could be an upscaler or a video model. The folder, the word `base` and the `.safetensors` extension cannot establish compatibility. Check that the **same file** contains all three parts.

- The **diffusion model** creates the image.
- The **text encoder** interprets your description.
- The **VAE** converts between images and the model's internal format.

Skip video models, upscalers, refiners, separate components and files that only add to another model. If the card leaves compatibility unclear, choose another file. Check access conditions, permitted uses and memory requirements before installing.

### Copy a direct link

Under **Files and versions**, copy the file page or its download link. Use `https://huggingface.co/<owner>/<repo>/blob/<revision>/<path>.safetensors` or the same path with `/resolve/`. Only **File link** converts `/blob/` to `/resolve/` and removes the optional `?download=true` suffix. Never paste credentials, tokens, fragments, other parameters or temporary signed addresses. A manifest always needs the clean `/resolve/` form.

### Install and verify

1. Compare the file size with free disk space. If the size is missing, click **Check size** to look it up without downloading the model.
2. Click **Install** for one file at a time. Watch the bytes, percentage and speed. **Transfer details** keeps recent readings even for fast transfers. Wait for verification or an error message. Reaching 100% alone does not confirm success.
3. The sidebar requests a list update automatically. If the update is unconfirmed, click **Refresh lists**. You still choose the file in the workflow yourself.

The catalog loads on request. The workshop checks a pinned version of the public ComfyUI-Manager 4.6 metadata against its SHA-256 hash and filters out unsafe or unsupported formats and destinations. The notebook bundles no catalog.

### Make and save an image

1. In **Workflows**, open `text-to-image.json` or `image-to-image.json`. The checkpoint, description and any input image start blank.
2. Close the **Workflows** sidebar to reveal node 1. Click an empty spot on the canvas and press the period key (`.`) for **Fit View**. If the node labels look tiny, zoom in.
3. In **1 · Choose an all-in-one checkpoint**, select the installed file. In **2 · Describe the image**, enter a prompt, for example "A paper boat on a quiet lake at sunrise, soft watercolor washes." The optional text box lets you describe what to avoid.
4. Set up nodes **3** and **4** for your workflow.

   | Workflow | First try |
   | --- | --- |
   | [text-to-image.json](workflows/text-to-image.json) | Set the width and height in pixels. Leave the sampling settings in node 4 unchanged. |
   | [image-to-image.json](workflows/image-to-image.json) | Upload an image you have permission to use. Lower `denoise` to stay close to the original, or raise it for a bigger change. |

5. Click **Run**. In **Preview · Right-click to save**, right-click the result and choose **Save Image**. Check the file on your device.

## Release the machine

Save your work first. Closing a tab can leave the server running and units in use. Click **Stop ComfyUI** in the notebook to stop the app. Colab still has the machine allocated, and installed files stay until it is released. Choose **Runtime → Disconnect and delete runtime** to release it. Temporary files disappear. Saved Drive copies remain.

## Troubleshooting

| Problem | What to do |
| --- | --- |
| **Start ComfyUI** fails | Read the message under the buttons. For a network or dependency error, try again. If it persists, start a new runtime. |
| Blank frame | Check your Colab connection and startup message. Stop and restart ComfyUI if necessary. |
| New tab stays blank | Close it and keep working in the notebook cell. |
| **Required files unavailable**, or no **Create image** button | Start again from the current notebook in a new runtime. |
| ComfyUI restarted, or new runtime | Click **Install all files** again. Files still in the session are verified. Missing files download, or come from your Drive cache. |
| No catalog results | Clear **Search**, broaden the folder filter or use a [direct link](#copy-a-direct-link). Check compatibility before installing. |
| Access denied (401 or 403) | Check Hugging Face permissions and [access to `HF_TOKEN`](#files-that-require-a-token). Stop and restart ComfyUI after changes. |
| Low disk space | Pick a smaller choice or file. A new runtime starts without old files. |
| Out of memory during **Run** | Reduce image dimensions or choose a less demanding model. Stopping and restarting ComfyUI frees memory and keeps installed files. |
| Tracking stopped | Reopen **Atelier Models** or click **Resume tracking**. This checks status without submitting another request. |
| Installation request unconfirmed | If another transfer appears, wait for it to finish. Check the workflow's model picker before clicking **Install** again. |
| Transfer interrupted | In the same session, click **Resume installation**, or **Install** for a single file. With a known SHA-256 hash, the transfer can continue. Without one, the workshop keeps the partial file in a `.resume-…` folder and starts over. Allow room for both copies. |
| Size or hash mismatch | Check the file source and revision before retrying. |
| Ambiguous cache after a crash | An empty file or two names pointing to one file may remain. Keep the files together and delete nothing. If only Drive is affected, use the verified local copy. Otherwise save your results and start a fresh session without Drive. |
| Drive unavailable | Check permissions and free space on Drive. If only the backup failed, the verified local copy remains usable. |
| Model missing from the workflow | Check that installation finished. Click **Refresh lists** if offered. |
| Can't open or save a workflow | Use **File → Export** to keep your graph. For the two original workflows, open **Can’t open or save a workflow? Export or recover JSON** above the ComfyUI view. |

## What was tested

Local tests run the download engine, notebook controls and embedded sidebar with simulated network and interface responses. CPU checks use ComfyUI 0.49.3 with empty model files and a local sign-in gateway. The video check writes short clips from synthetic frames. No model runs. In December 2026, all 15 distinct files returned the expected revision, size and hash without a token (headers only). These checks do not validate a browser session, live Colab or Cloudflare, GPU generation, Drive or gated access with a real account.

[Quick start](README.md) · [README for AI agents](README-AGENTS.md) · [Dependencies and licenses](DEPENDENCIES.md)
