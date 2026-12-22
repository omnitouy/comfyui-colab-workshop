"""Colab launcher controls. Manage models inside ComfyUI."""

from html import escape
from pathlib import Path
import re
import shutil
import subprocess

import ipywidgets as widgets

# The standalone cell already includes runtime.py before this panel.
if __package__ == "colab":
    from .runtime import LaunchError, copy_workflows, install, proxy_origin


def volume(size):
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.2f} {unit}"
        size /= 1024


def resources(root):
    # Leave the CUDA context to the ComfyUI server, outside the notebook kernel.
    disk = shutil.disk_usage(root if root.exists() else Path.cwd()).free
    summary = f"Free local disk space {volume(disk)} · "
    fallback = (False, summary + "CPU fallback · VRAM reading unavailable")
    tool = shutil.which("nvidia-smi")
    if not tool:
        return fallback
    try:
        result = subprocess.run(
            [tool, "--id=0", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, shell=False, timeout=3, check=True, env={"PATH": "/usr/bin:/bin"},
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return fallback
    fields = re.fullmatch(r"([0-9]{1,9})\s*,\s*([0-9]{1,9})", result.stdout.strip())
    if not fields:
        return fallback
    free, total = (int(value) * 1024**2 for value in fields.groups())
    if not total or free > total:
        return fallback
    return True, summary + f"GPU 0 · Free VRAM {volume(free)} of {volume(total)}"


def mount_cache():
    from google.colab import drive
    mount = Path("/content/drive")
    drive.mount(str(mount))
    for folder in ("MyDrive", "My Drive"):
        if (mount / folder).is_dir():
            return mount / folder / "AtelierImages/models"
    raise OSError("Drive folder missing.")


def colab_token():
    """Read the secret only at startup with explicit permission."""
    try:
        from google.colab import userdata
        return (userdata.get("HF_TOKEN") or "").strip() or None
    except Exception:
        return None


def button(label, callback, style=""):
    control = widgets.Button(description=label, button_style=style, layout=widgets.Layout(width="auto"))
    control.on_click(callback)
    return control


class Atelier:
    def __init__(self, root, server, workflows, selection, extension_files):
        self.root, self.server, self.workflows = root, server, workflows
        self.selection, self.extension_files = selection, extension_files
        self.capacity = widgets.HTML(escape(resources(root)[1]))
        self.drive = widgets.Dropdown(description="Cache", layout=widgets.Layout(width="100%"), options=[
            ("This session only", "off"), ("Read from Drive", "read"),
            ("Read and save to Drive", "save")])
        self.auth = widgets.Checkbox(value=False, indent=False, description="Use Colab secret HF_TOKEN",
                                     layout=widgets.Layout(width="100%"))
        self.notice = widgets.HTML()
        self.status, self.access = widgets.HTML(), widgets.HTML()
        self.eligible = widgets.Checkbox(
            value=False, indent=False, layout=widgets.Layout(width="100%"),
            description="I have an eligible paid plan and a positive compute unit balance")
        self.launch_button = button("Start ComfyUI", self.launch, "success")
        self.stop_button = button("Stop ComfyUI", self.stop, "danger")
        self.view = widgets.VBox([
            widgets.HTML("<b>1 · Check your resources</b>"), self.capacity,
            widgets.HTML("VRAM is GPU memory. Larger images may need more. Setup and transfers can use compute units."),
            widgets.HTML("<b>2 · Choose where to keep models</b><br>"
                         "Use this session for temporary files. Drive can reuse verified copies. "
                         "Only Read and save to Drive writes backups.<br>"
                         "Leave HF_TOKEN unchecked for public files. For gated files, grant access in Colab Secrets."),
            self.drive, self.auth,
            widgets.HTML("<b>3 · Check the Colab FAQ and your balance before starting.</b> "
                         "Stop and restart ComfyUI to apply changes to the cache or token settings."),
            self.eligible, widgets.HBox([self.launch_button, self.stop_button]),
            self.notice, self.status, self.access,
        ])
        if server.running():
            self.show_access(server.proxy, copy_workflows(root, workflows))

    def launch(self, _):
        if not self.eligible.value:
            self.status.value = "Check the FAQ, your eligibility and your compute unit balance before starting."
            return
        if self.server.running() and self.access.value:
            self.status.value = "ComfyUI is already open. Stop and restart it to change options."
            return
        self.launch_button.disabled = True
        self.access.value = self.notice.value = ""
        try:
            self.status.value = "Preparing workflows…"
            names = copy_workflows(self.root, self.workflows)
            if self.server.running():
                proxy = self.server.proxy
            else:
                from google.colab import output
                self.status.value = "Installing ComfyUI 0.49.3 and checking PyTorch versions…"
                app = install(self.root)
                gpu, summary = resources(self.root)
                self.capacity.value = escape(summary)
                cache = None
                if self.drive.value != "off":
                    self.status.value = "Opening the Drive cache…"
                    try:
                        cache = mount_cache()
                    except Exception:
                        self.notice.value = "Drive unavailable. Using local storage only.<br>"
                token = None
                if self.auth.value:
                    self.status.value = "Checking access to the Colab secret…"
                    token = colab_token()
                    if not token:
                        self.notice.value += "HF_TOKEN unavailable. Only public files are accessible."
                device = "GPU" if gpu else "CPU"
                self.status.value = f"Starting on {device} and checking ComfyUI and its extension…"
                proxy = self.server.start(
                    app, self.root, lambda code: output.eval_js(code, timeout_sec=30), cpu=not gpu,
                    extension_files=self.extension_files, selection=self.selection, drive_dir=cache,
                    save_to_drive=cache is not None and self.drive.value == "save", token=token,
                )
                self.server.launch_notice = self.notice.value
            self.show_access(proxy, names)
        except LaunchError as error:
            self.status.value = escape(str(error))
        except ValueError:
            self.status.value = "Private proxy failed. Check your connection to Colab."
        except TimeoutError:
            self.status.value = "ComfyUI is not responding. Check the session before retrying."
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            if error.cmd and error.cmd[0] == "git":
                self.status.value = "Could not fetch ComfyUI. Check Git and your connection."
            else:
                self.status.value = "Could not install dependencies. Check the network and PyTorch."
        except Exception:
            self.status.value = "Launch failed. Check Colab, disk space, PyTorch and the local port."
        finally:
            self.launch_button.disabled = False

    def show_access(self, proxy, names):
        proxy_origin(proxy)
        self.notice.value = self.server.launch_notice
        self.status.value = "ComfyUI 0.49.3 is ready. Save images separately before stopping."
        self.access.value = (
            '<b>Private access · Keep this address to yourself.</b> '
            f'<a href="{escape(proxy)}" target="_blank" rel="noopener noreferrer">Open in a new tab</a>'
            '<br>If <b>Get Started With A Template</b> appears, close it with <b>×</b>. '
            'Click the downward arrow icon in the left sidebar to open <b>Atelier Models</b>.<br>'
            'Look for an all-in-one checkpoint under <b>Prepared selection</b> or click <b>Show catalog</b>. '
            'To use a link, expand <b>Direct Hugging Face link</b>, paste it into <b>File link</b> '
            'and set <b>Folder (required)</b> to <b>checkpoints</b>. Check the size and license, then click '
            '<b>Install</b>. Wait for verification. Use <b>Refresh lists</b> if prompted.<br>'
            'In <b>Workflows</b>, open ' + ' or '.join(map(escape, names)) +
            '. Close the <b>Workflows</b> sidebar to reveal node 1. Click the canvas and press the '
            'period key (<b>.</b>) for <b>Fit View</b>. If the labels look tiny, zoom in. '
            'Select the installed file in node 1.<br>'
            'After saving your image, click <b>Stop ComfyUI</b> and disconnect and delete the Colab runtime.<br>'
            f'<iframe src="{escape(proxy)}" title="ComfyUI" width="100%" height="720" '
            'allow="clipboard-read; clipboard-write"></iframe>'
        )

    def stop(self, _):
        try:
            self.server.stop()
            self.access.value = self.notice.value = ""
            self.status.value = ("Server stopped. Files remain in this session. "
                                 "Use Runtime → Disconnect and delete runtime to release it.")
        except Exception:
            self.status.value = "Could not confirm shutdown. Check your Colab session."
