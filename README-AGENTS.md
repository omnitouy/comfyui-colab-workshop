# README for AI agents

Read [AGENTS.md](AGENTS.md) first. **For personalization, edit only [models.json](models.json)** in a complete local copy. Maintainers developing the project may edit sources and rebuild the public notebook.

Follow **steps 1–5** to deliver `ComfyUI.local.ipynb` locally. The build downloads no models and runs no cells. In [step 6](#6-guide-the-first-session) the user chooses each installation in ComfyUI. [Developer tests](#optional-developer-tests) are optional.

## 1. Agree on the selection

Ask what the user wants to create or change, how they plan to use the result, what disk space and GPU memory they expect, and which files or constraints they have in mind. Check whether they can use gated files. Never pick personal defaults.

- Check the public Hugging Face **Model card** and **Files and versions** for each candidate. Verify the repository, revision, exact path, type, required components, license, permitted uses and access conditions. Record the exact byte count and content SHA-256 when available. Explain any uncertainty and agree on the files before proceeding.
- Both workflows use **one all-in-one image checkpoint** compatible with the native `CheckpointLoaderSimple` node. Confirm it supplies the diffusion model, text encoder and VAE. Even the catalog's `checkpoints` folder can include upscalers and video files. Exclude those, refiners and split components. If compatibility is unclear, leave the file out.
- Never ask for credentials, tokens, signed links or personal images. The user accepts any terms on Hugging Face and waits for access. Keep private references out of chat transcripts, command lines, logs, commits and public archives.

## 2. Check the working copy

The commands use Bash. Use a local filesystem that supports hard links and a checkout with LF line endings. Cloning requires Git with HTTPS support. Building needs only Python's standard library. You can build without pip, Node.js, PyTorch, keys, a Colab account or a GPU.

**Python 3.11, 3.12 and 3.13** were tested on Linux. Both `--check` and `--local` parse a parenthesized `with` statement in [colab/models.py](colab/models.py). This syntax requires at least CPython 3.9 with its default parser and is documented from Python 3.10. Check `python --version` and substitute `python3` throughout if needed.

**New copy.** From a new empty directory outside any other checkout, clone the public project and enter its root. The default branch is `main`.

```sh
git clone https://github.com/omnitouy/comfyui-colab-workshop.git &&
  cd comfyui-colab-workshop
```

**Existing copy.** Skip the clone and work from the project root. A complete unpacked copy also works. Inspect `models.json` privately. Check for `models.local.json`, `ComfyUI.local.ipynb`, numbered copies and `.atelier-*` files even if Git reports a clean checkout. Preserve all existing work. Confirm what to keep before changing a selection. Use a separate clean copy for an independent request or if work is in progress. Never clear a selection, reset a checkout or delete private files to pass a check.

**Keep the selection private.** Git tracks `models.json` even while it contains a private selection. Avoid printing file contents or diffs. Never run `git add`, commit, push or publish during personalization.

**Required before editing.** Run this offline check from the clean project root. Stop on any error. Keep using this directory for all build commands.

```sh
python -B colab/build_notebook.py --check
```

This writes nothing. It requires exactly `[]` followed by one LF in `models.json` and a byte-for-byte match between [ComfyUI.ipynb](ComfyUI.ipynb) and a neutral build. The notebook alone lacks the sources and workflows needed for this check.

## 3. Write the manifest

In a private editor, write `models.json` as a UTF-8 JSON array with one object per file. Omit comments, duplicate keys and trailing commas. Choose one form per file. Both templates below describe the same file. **Replace all placeholders in angle brackets** with verified values. Neither template works as written.

### Repository and path

```json
[
  {
    "type": "checkpoints",
    "repo": "<owner>/<repository>",
    "revision": "main",
    "file": "<path>.safetensors"
  }
]
```

Use exactly two segments separated by `/` for `repo`. Supply the path within that repository in `file`. The optional `revision` defaults to `main`. To pin a version, use a verified commit ID of 40 lowercase hexadecimal characters.

### Direct link

```json
[
  {
    "type": "checkpoints",
    "url": "https://huggingface.co/<owner>/<repository>/resolve/main/<path>.safetensors"
  }
]
```

Use the download link from **Files and versions**. It must start with `https://huggingface.co/` and include the repository, `/resolve/`, revision and file path. Remove `?download=true` before pasting. Reject signed redirects, query parameters, fragments, ports and authentication details. Omit `repo`, `revision` and `file` when using `url`.

### Rules for both forms

- **Required** — Use `"type": "checkpoints"` for the two included workflows. The engine accepts the types and aliases below, ignoring ASCII letter case. Use strings for every field except `size`.
- **Optional** — Use `size` only for an exact byte count. It must be a JSON integer from 1 through 9,007,199,254,740,991 (2⁵³ − 1) so JavaScript can represent it exactly. Omit rounded sizes.
- **Optional** — Use `sha256` for the verified content hash as a string of 64 hexadecimal digits. Omit it if unavailable. Never substitute a revision ID.
- Each segment of the repository, revision and path must contain 1–180 characters. Start with an ASCII letter, digit or `_`. Subsequent characters may also include `-` and `.`. Reject empty segments, consecutive dots and trailing dots.
- Use one segment for the revision. Separate subfolders with `/`. The full file path inside the repository must be at most 1,024 characters and end in `.safetensors`. Reject spaces, line breaks, local paths, percent encoding and other extensions.
- Only the final filename is kept. Entries with the same normalized type must have distinct filenames, ignoring case, repository and subfolders. Drop a duplicate or agree on another file with the user.
- Include no extra fields, custom destination paths, code or secrets. The engine chooses the destination under `ComfyUI/models/`.

| Type and subfolder | Aliases | Contents |
| --- | --- | --- |
| `checkpoints` | `checkpoint` | Checkpoints, including all-in-one image models |
| `diffusion_models` | `diffusion_model`, `unet` | Separate diffusion models |
| `text_encoders` | `text_encoder`, `clip` | Text encoders |
| `clip_vision` | — | Reference image encoders |
| `loras` | `lora` | Adaptations for a base model |
| `controlnet` | — | Composition guidance models |
| `vae` | — | Conversion between images and latent representations |
| `vae_approx` | `taesd` | Lightweight preview encoders and decoders, one entry per required file |
| `upscale_models` | `upscale_model`, `upscale` | Image enlargement models |
| `embeddings` | `embedding` | Learned representations of concepts |

## 4. Validate and build

Review the selection privately with the user. Check the JSON, fields and destination collisions locally. This command prints only the file count on success. It cannot verify access, licensing or compatibility.

```sh
python -B -c 'from colab.build_notebook import MANIFEST, strict_json
from colab.models import validate_models
try:
    entries = validate_models(strict_json(MANIFEST.read_bytes().decode("utf-8")))
except (OSError, ValueError, RecursionError):
    raise SystemExit("Check the manifest and the fields in each entry.") from None
if not entries:
    raise SystemExit("The selection is empty.")
print(len(entries))'
```

Proceed only if the count matches the request. The normalized selection and launch options together must fit within 1 MiB at startup. Run the private build once.

```sh
python -B colab/build_notebook.py --local
```

The builder verifies **both** private outputs in the project root before resetting `models.json` to `[]` followed by one LF. It leaves [ComfyUI.ipynb](ComfyUI.ipynb) unchanged. Running the builder without options rebuilds the public notebook and is reserved for maintenance.

| Private output | Contents |
| --- | --- |
| `models.local.json` | Exact copy of the original manifest, including formatting |
| `ComfyUI.local.ipynb` | Standalone notebook with the normalized selection, extension and both workflows |

### Recovery

- **Identical output.** The builder reuses the file without rewriting it.
- **Different output, including an annotated notebook.** The builder stops and keeps the manifest. Preserve both previous files together. Use a fresh copy or set the pair aside under unused names such as `models.local.1.json` and `ComfyUI.local.1.ipynb`. Never overwrite either file.
- **Interrupted write.** Check the manifest privately. One or both outputs may already exist. If the manifest has reset, go to step 5. Otherwise check permissions, free space and hard link support. Use regular files without symbolic links. Fix the problem, validate again and retry `--local`.
- **Restore a selection.** Leave the original pair intact. In a separate clean copy, run `--check`, then copy the exact contents of `models.local.json` into the empty `models.json`. Repeat steps 4 and 5.

## 5. Check and deliver

**Public copy.** After a successful `--local`, repeat the neutral build check. This verifies the reset and the public notebook only.

```sh
python -B colab/build_notebook.py --check
```

**Private pair.** Validate the backup and compare the private notebook byte for byte with a fresh build in memory. This runs no cells and writes nothing. Require the same positive count as in step 4.

```sh
python -B -c 'from colab.build_notebook import BACKUP, PERSONAL, assemble, extension_files, strict_json
from colab.models import validate_models
try:
    entries = validate_models(strict_json(BACKUP.read_bytes().decode("utf-8")))
    if not entries or PERSONAL.read_bytes() != assemble(entries, extension_files()):
        raise ValueError
except (OSError, ValueError, SyntaxError, RecursionError):
    raise SystemExit("Private check failed. Preserve both files.") from None
print(len(entries))'
```

Confirm privately that the backup contains the agreed files and that the notebook has no cell outputs, secrets or session data. On any failure, stop delivery and follow [Recovery](#recovery).

**Git checkout.** Check that Git ignores both outputs and the working tree is clean. Expect both names from the first command and no lines from the second in a fresh clone.

```sh
git check-ignore models.local.json ComfyUI.local.ipynb
git status --porcelain
```

Leave **`ComfyUI.local.ipynb`** in the user's local folder. Offer **`models.local.json`** for recovery. Only the notebook goes to Colab. If the user wants sources, provide a separate neutral project copy.

Archives can bypass `.gitignore`. Exclude both private files, their numbered versions, `.atelier-*`, caches, downloaded models, images and outputs.

## 6. Guide the first session

Share the [getting started guide](README.md) and [official Colab FAQ](https://research.google.com/colaboratory/faq.html). Free managed runtimes without a positive balance disallow primary use through a web UI and may terminate without warning. Eligible paid use with units remaining can lift this restriction. General rules still apply. Setup and transfers can use units. Free-tier restrictions can return when the balance runs out. GPU access and session length are never guaranteed.

Walk the user through these steps on their own account.

1. Sign in to [Google Colab](https://colab.research.google.com/) with the account that holds the plan. Under **Settings → Subscription**, confirm an **eligible paid plan and a positive compute unit balance**. Eligibility varies by region. Free trial benefits do not qualify.
2. Choose **File → Open notebook → Upload** and select **`ComfyUI.local.ipynb`**. Under **Runtime → Change runtime type**, select an available GPU. Click ▶ beside **Show workshop controls**. Check free disk space and GPU memory (VRAM).
3. Choose a **Cache**. **This session only** is temporary. **Read from Drive** reuses verified copies. **Read and save to Drive** also attempts backups. Authorize Drive at startup if selected.
4. For public files, leave the token box unchecked. For gated files, confirm Hugging Face approval and store a limited read token only in Colab **Secrets** as `HF_TOKEN`. If you trust the notebook, grant it access and check **Use Colab secret HF_TOKEN**. Never paste a token into a link, cell, manifest or message.
5. Confirm eligibility and balance, then click **Start ComfyUI**. Wait for the ready message and embedded app. Keep the access address private. Stop and restart ComfyUI to change cache or token settings.
6. Close **Get Started With A Template** with **×** if shown. Click the downward arrow in the left sidebar to open **Atelier Models**. Find the agreed checkpoint under **Prepared selection**. **Show catalog** and **Direct Hugging Face link** remain available.
7. Check **Model card, license and terms**. Use **Check size** to look up a missing size. On a 401 or 403, check repository access and secret permissions. Click **Install** for one file at a time and wait for verification, even at 100%. **Resume tracking** checks status without resending a request. If another operation appears, wait and check the model picker before retrying. Use **Refresh lists** if automatic refresh is unconfirmed.
8. In **Workflows**, open `text-to-image.json` or `image-to-image.json`. Close the **Workflows** sidebar to reveal node 1. Click the canvas and press the period key (`.`) for **Fit View**. Zoom in if needed.
9. Select the **installed checkpoint in node 1** and enter a prompt in node 2. In node 3, set the dimensions for a new image or upload an image you have permission to edit. Click **Run**.
10. Right-click the preview, choose **Save Image** and verify the saved file. Drive's model cache does not save images. Click **Stop ComfyUI**, then **Runtime → Disconnect and delete runtime**. Closing a tab alone can leave units in use.

## Technical safeguards

- Keep the network protections, workflows and embedded code intact. Leave the model choices, prompts and input image blank. The only permitted custom extension is `atelier_models`.
- The server uses `validate_models(entries)`, `inspect_model(entry, *, token_provider=None)` for size and `download_model(entry, models_dir, *, drive_dir=None, save_to_drive=False, token_provider=None, progress=None)` for installation. Installation returns a verified local path. Expected errors use `ModelError`.
- `list_catalog()` retrieves public ComfyUI-Manager 4.6 metadata on demand with a pinned revision and hash. The engine filters entries. The public notebook contains neither a catalog nor default choices.
- With explicit permission, the notebook retrieves the narrowly scoped read token at launch and passes it in memory through an anonymous pipe only to the ComfyUI process. Only the Hugging Face Hub may receive it after a 401 or 403 denial. Keep it out of the manifest, arguments, environment and logs.
- The engine checks revision, header and file size. Keep `.part`, `.part.aria2` and the `.source.json` receipt together when present. Resuming requires a trusted SHA-256 from the Hub, manifest or matching receipt to verify the final file. Otherwise the engine preserves partial data in a separate `.resume-…` folder and restarts. Allow space for both copies.
- Some volumes cannot atomically rename without replacement. A crash may leave two names linked to one file, an empty destination or an empty receipt. If the cache is ambiguous, keep files together and delete nothing. Start a fresh local session without Drive or use the verified local copy if only Drive is affected.
- Drive is optional. Only **Read and save to Drive** authorizes backups in `AtelierImages/models`. Allow local space for all files plus a 4 MiB margin. A verified local copy remains usable if backup fails. Save images separately.

| File | Purpose |
| --- | --- |
| [models.json](models.json) | Only personalization input, initially `[]` |
| [colab/build_notebook.py](colab/build_notebook.py) | Assembles source text and workflows without running cells |
| [colab/guide.md](colab/guide.md), [colab/panel.py](colab/panel.py) | Notebook instructions and controls |
| [colab/runtime.py](colab/runtime.py) | Installs ComfyUI and the extension, starts and stops the server |
| [colab/extension/__init__.py](colab/extension/__init__.py), [colab/extension/web/models.js](colab/extension/web/models.js) | Server routes and the **Atelier Models** sidebar tab |
| [colab/models.py](colab/models.py) | Shared validation, catalog, transfers and cache |
| [text-to-image.json](workflows/text-to-image.json), [image-to-image.json](workflows/image-to-image.json) | Workflows the user completes inside ComfyUI |
| [tests/](tests/) | Python, JavaScript and optional CPU checks |

## Optional developer tests

These tests can run offline once their dependencies are installed. Run them from a clean public project root. They are separate from the required checks in steps 2, 4 and 5.

Use an existing Python environment with pytest, nbformat, ipywidgets, IPython and aiohttp 3.14.5. If needed, create a temporary environment with Python 3.13, venv and pip. This setup may require internet access.

```sh
ENV_DIR=$(mktemp -d) &&
  python3.13 -B -m venv "$ENV_DIR" &&
  source "$ENV_DIR/bin/activate" &&
  python -B -m pip install pytest nbformat ipywidgets ipython aiohttp==3.14.5
```

The sidebar tests use `registerHooks` from `node:module`. Node.js 24 was tested. No browser, npm packages, GPU or Drive account are needed.

```sh
python -B -m pytest -q -p no:cacheprovider
node --test tests/test_sidebar.mjs
```

Python tests use synthetic data and some open temporary loopback connections. Tests requiring the external `aria2c` program skip when it is unavailable. The engine can still download new files sequentially. Sidebar tests simulate ComfyUI.

### Optional CPU check

Use a separate environment where ComfyUI 0.49.3 and its dependencies already work on CPU. Set `COMFYUI_DIR` to the directory containing `main.py`. From the project root, run the following with that environment's Python.

```sh
python -B tests/check_cpu.py --cpu "$COMFYUI_DIR"
```

This checks the version, allowed origin, extension JavaScript served by ComfyUI, extension status, workflows and native nodes. It checks live discovery of empty files, restart with a synthetic selection, shutdown and port release. It does not execute JavaScript, load weights or generate an image. Colab, GPU execution, browser behavior, Drive and real gated access need separate verification.

[Dependencies, sources and licenses](DEPENDENCIES.md)
