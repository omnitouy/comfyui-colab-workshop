# Preparing a private ComfyUI notebook

Read the [full README for AI agents](README-AGENTS.md) before personalizing a copy for a user. These editing limits apply only to personalization. Maintainers developing the project may edit the sources and rebuild the public notebook.

Work from the root of a **complete local project copy**. The notebook alone lacks the build inputs. Building requires only Python's standard library. The [developer tests](README-AGENTS.md#optional-developer-tests) are optional.

1. [Agree on the selection](README-AGENTS.md#1-agree-on-the-selection). Ask about goals, intended uses and resources. Check public Hugging Face model cards, access, licenses, revisions, filenames and components. Both workflows need an all-in-one image checkpoint compatible with `CheckpointLoaderSimple`. A folder name alone cannot establish compatibility. Never choose personal defaults or request credentials, tokens, signed links or personal images.
2. [Clone or check the working copy](README-AGENTS.md#2-check-the-working-copy). Preserve existing work, selections and private outputs. Use a separate copy for an independent request. Run `python -B colab/build_notebook.py --check` on a clean public copy first. Never clear a selection to pass a check.
3. **Edit only [models.json](models.json)** using the [manifest rules](README-AGENTS.md#3-write-the-manifest). Keep both workflows, blank fields, notebook code, network protections and the sole custom extension `atelier_models` intact. Review the selection with the user and [validate it locally](README-AGENTS.md#4-validate-and-build).
4. Run `python -B colab/build_notebook.py --local`. The builder verifies both private outputs before resetting the manifest. On a conflict, preserve both previous files and follow the [recovery instructions](README-AGENTS.md#recovery). After success, repeat `--check` and [verify the private pair separately](README-AGENTS.md#5-check-and-deliver).
5. Give the user **`ComfyUI.local.ipynb`** locally and offer **`models.local.json`** for recovery. Only the notebook goes to Colab. Keep private data out of logs and public archives. Never run `git add`, commit, push or publish during personalization.

The user chooses each installation in **Atelier Models**. Point them to the [getting started guide](README.md) and [Colab FAQ](https://research.google.com/colaboratory/faq.html). This workshop requires an eligible paid plan with a positive compute unit balance.
