"""Colab launcher controls. Manage models inside ComfyUI."""

from base64 import b64encode
from html import escape
from pathlib import Path
import re
import shutil
import subprocess

import ipywidgets as widgets

# The standalone cell already includes runtime.py and tunnel.py before this panel.
if __package__ == "colab":
    from .runtime import LaunchError, Server, copy_workflows, install, install_extension, proxy_origin
    from .tunnel import open_external_access


EXTERNAL_WARNING = (
    "<b>Optional: a full browser tab through Cloudflare.</b> Enabling it makes ComfyUI reachable "
    "from the Internet and sends your traffic through Cloudflare, under Cloudflare’s own terms. "
    "Colab’s rules still apply: for your own use only, and only if Colab and your account allow "
    "tunnels. Never share the link or the access code. You don’t need it: the view below works "
    "without it. Wait while the tool downloads and the sign-in address is checked. "
    "If activation fails, keep working in the embedded view."
)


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


class PrivateFrame(widgets.HTML):
    def __repr__(self):
        # Keep the session address out of plain-text notebook output.
        return "PrivateFrame()"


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
        self.status = widgets.HTML()
        self.access = PrivateFrame(layout=widgets.Layout(width="100%", height="720px"))
        self.resize_button = button("Enlarge ComfyUI", self.resize)
        self.external_button = button("Enable protected Cloudflare tab", self.enable_external,
                                      "warning")
        self.revoke_button = button("Stop external access", self.disable_external)
        self.external_status = widgets.HTML()
        self.external_access = PrivateFrame()
        external = widgets.VBox([
            widgets.HTML(EXTERNAL_WARNING),
            widgets.HBox([self.external_button, self.revoke_button],
                         layout=widgets.Layout(flex_flow="row wrap")),
            self.external_status, self.external_access])
        # Colab's own window helper stays a clearly secondary attempt.
        self.tab_button = button("Try Colab’s deprecated tab", self.try_tab)
        self.tab_access = PrivateFrame()
        self.native = widgets.Accordion(
            children=[widgets.VBox([self.tab_button, self.tab_access])], selected_index=None)
        self.native.set_title(0, "Other option: Colab’s deprecated tab (may fail)")
        self.workflow = widgets.Dropdown(description="Original", options=list(workflows),
                                         layout=widgets.Layout(width="100%"))
        self.original = widgets.HTML()
        self.fallback = widgets.Accordion(children=[widgets.VBox([self.workflow, self.original])],
                                          selected_index=None)
        self.fallback.set_title(0, "Can’t open or save a workflow? Export or recover JSON")
        self.fallback.observe(self.show_original, names="selected_index")
        self.workflow.observe(self.show_original, names="value")
        self.workspace = widgets.VBox(
            [self.fallback, self.resize_button, external, self.native, self.access],
            layout=widgets.Layout(display="none"))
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
            self.notice, self.status, self.workspace,
        ])
        if server.running():
            try:
                install_extension(root, extension_files, check_only=True)
            except (LaunchError, OSError):
                self.status.value = ("The installed extension has changed. Save your work, click "
                                     "Stop ComfyUI and open the updated notebook in a fresh session.")
                self.launch_button.disabled = True
                return
            self.show_access(server.proxy, copy_workflows(root, workflows))
            self.show_external()

    def launch(self, _):
        if not self.eligible.value:
            self.status.value = "Check the FAQ, your eligibility and your compute unit balance before starting."
            return
        if self.server.running() and self.access.value:
            self.status.value = "ComfyUI is already open. Stop and restart it to change options."
            return
        self.launch_button.disabled = True
        self.hide_access()
        try:
            install_extension(self.root, self.extension_files, check_only=True)
            self.status.value = "Preparing workflows…"
            names = copy_workflows(self.root, self.workflows)
            if self.server.running():
                proxy = self.server.proxy
            else:
                self.server.stop_external()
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
            self.show_external()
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
        self.copies = dict(zip(self.workflows, names))
        self.notice.value = self.server.launch_notice
        self.status.value = (
            'ComfyUI 0.49.3 is ready here in Colab. Keep this session private.<br>'
            'Close <b>Get Started with a Template</b> if it appears. Open <b>Atelier Models</b> '
            'with the downward arrow on the left. Choose what you want to do and install all required files.<br>'
            'Save pictures, clips and workflows before clicking <b>Stop ComfyUI</b>.'
        )
        # Resizing and optional tab access must leave this live iframe intact.
        self.access.value = (
            f'<iframe src="{escape(proxy)}" title="ComfyUI" width="100%" height="100%" '
            'style="display:block;border:0;width:100%;height:100%;min-height:720px" '
            'allow="clipboard-read; clipboard-write"></iframe>'
        )
        self.workspace.layout.display = None

    def try_tab(self, _):
        if not self.access.value:
            return
        self.tab_access.value = ""
        self.tab_button.disabled = True
        fallback = 'Keep working in this cell without restarting. Use <b>Enlarge ComfyUI</b> for more space.'
        try:
            from google.colab import output
            url = escape(self.server.window_url(lambda code: output.eval_js(code, timeout_sec=30)))
        except Exception:
            self.tab_access.value = "A private tab is unavailable. " + fallback
            return
        finally:
            self.tab_button.disabled = False
        self.tab_access.value = (
            'Colab has deprecated this option. Browsers with partitioned storage may block it. '
            'Keep this notebook open and the address private.<br>'
            f'<a href="{url}" data-href="{url}" target="_blank" rel="noopener noreferrer">'
            'Open ComfyUI in a new tab</a>. If the tab fails to load or stays blank, close it. '
            + fallback
        )

    def enable_external(self, _):
        if not self.access.value:
            return
        current = self.server.external
        if current is not None and current.running():
            self.show_external()
            return
        if not self.server.running():
            self.external_status.value = "ComfyUI is not running. Click <b>Start ComfyUI</b> first."
            return
        self.external_button.disabled = True
        self.external_access.value = ""
        fallback = "Keep working in the view below; <b>Enlarge ComfyUI</b> gives it more room."
        try:
            open_external_access(self.server, self.root / "tools", progress=self.external_progress,
                                 on_exit=self.external_ended)
        except LaunchError as error:
            self.external_status.value = f"{escape(str(error))} No external access is open. {fallback}"
        except Exception:
            self.external_status.value = f"External access failed and was closed. {fallback}"
        else:
            self.show_external()
        finally:
            self.external_button.disabled = False

    def external_progress(self, message):
        self.external_status.value = escape(message)

    def show_external(self):
        access = self.server.external
        if access is None:
            return
        # A rerun creates new widgets while the same watcher keeps running.
        access.on_exit = self.external_ended
        if not access.running():
            self.external_ended(access)
            return
        url = escape(access.url)
        self.external_status.value = ("<b>External access is on</b> until you click Stop external "
                                      "access or Stop ComfyUI, or the runtime ends.")
        self.external_access.value = (
            f'<a href="{url}" data-href="{url}" target="_blank" rel="noopener noreferrer">'
            'Open ComfyUI in a new tab</a><br>Paste this access code on its sign-in page:<br>'
            f'<input type="text" readonly value="{escape(access.code)}" aria-label="Access code" '
            'style="width:100%;font-family:monospace"><br>'
            'If the tab shows an error, reload it after a few seconds. If it persists, stop '
            'external access and enable it again.'
        )
        if not access.running():
            self.external_ended(access)

    def disable_external(self, _):
        self.external_access.value = ""
        try:
            self.server.stop_external()
        except Exception:
            self.external_status.value = "Could not confirm shutdown. Click <b>Stop ComfyUI</b>."
        else:
            self.external_status.value = ("External access is off. Earlier links and codes no longer "
                                          "work.")

    def external_ended(self, access):
        # Called from the watcher thread when the tunnel or ComfyUI stopped on its own.
        if self.server.external is access:
            self.external_access.value = ""
            self.external_status.value = ("External access ended. Enable it again for a new link "
                                          "and code.")

    def show_original(self, _):
        name = self.workflow.value
        if not self.access.value or self.fallback.selected_index is None or name is None:
            self.original.value = ""
            return
        # Session files are editable. Both recovery paths use only the selected
        # notebook payload and require no request through the ComfyUI proxy.
        content = self.workflows[name]
        data = b64encode(content.encode("utf-8")).decode("ascii")
        self.original.value = (
            'Save your edits before opening an original. If <b>File → Save</b> fails, use '
            '<b>File → Export</b> in ComfyUI to download the current workflow to your device as a .json file.<br>'
            f'If <b>{escape(self.copies[name])}</b> won’t open in <b>Workflows</b>, '
            f'<a download="{escape(name)}" href="data:application/json;base64,{data}">'
            f'Download {escape(name)}</a> and use <b>File → Open</b> in ComfyUI.<br>'
            '<details><summary>Can’t download? Copy the JSON instead</summary>'
            'Select all the text below and copy it. Click a blank area of the ComfyUI canvas and paste.<br>'
            '<textarea readonly rows="4" style="width:100%" aria-label="Original workflow JSON">'
            f'{escape(content)}</textarea></details>'
            'Click the canvas and press the period key (<b>.</b>) for <b>Fit View</b>, then zoom in if needed.'
        )

    def resize(self, _):
        if not self.access.value:
            return
        enlarge = self.access.layout.height == "720px"
        self.access.layout.height = "1080px" if enlarge else "720px"
        self.resize_button.description = "Restore size" if enlarge else "Enlarge ComfyUI"
        if enlarge:
            try:
                from google.colab import output
                output.no_vertical_scroll()
            except Exception:
                # The taller frame remains usable inside a scrolling cell.
                pass

    def hide_access(self):
        self.workspace.layout.display = "none"
        self.fallback.selected_index = None
        self.access.value = self.tab_access.value = self.notice.value = ""
        self.external_access.value = self.external_status.value = ""
        self.native.selected_index = None
        self.access.layout.height = "720px"
        self.resize_button.description = "Enlarge ComfyUI"

    def stop(self, _):
        try:
            self.server.stop()
            self.hide_access()
            self.status.value = ("Server stopped. Files remain in this session. "
                                 "Use Runtime → Disconnect and delete runtime to release it.")
        except Exception:
            self.status.value = "Could not confirm shutdown. Check your Colab session."


def show_workshop(root, build, workflows, selection, files):
    """Reconnect only to this kernel's workshop and this exact build."""
    import atexit
    from IPython.display import display

    global _atelier_server, atelier
    previous = globals().get("atelier")
    server = globals().get("_atelier_server")
    if server is not None:
        # Cell execution redefines both classes. Recognize older cells by their
        # paired objects and method namespaces before calling any prior code.
        if (type(server).__name__ != "Server" or type(previous).__name__ != "Atelier"
                or getattr(getattr(type(server), "running", None), "__globals__", None) is not globals()
                or getattr(type(previous).__init__, "__globals__", None) is not globals()
                or getattr(previous, "server", None) is not server):
            display(widgets.HTML("Unknown session. Save your work and open the updated notebook "
                                 "in a fresh runtime. No process was stopped."))
            return
        if getattr(server, "workshop_build", None) != build:
            if server.running() or (previous.selection and previous.selection != selection):
                previous.launch_button.disabled = True
                previous.status.value = (
                    "These controls belong to a different notebook version or selection. "
                    "Save your results and keep your private files. Click Stop ComfyUI, then "
                    "open the updated notebook in a fresh runtime.")
                display(previous.view)
                return
            atexit.unregister(server.stop)
            server = None
    if server is None:
        server = Server()
        server.workshop_build = build
        atexit.register(server.stop)
    panel = Atelier(root, server, workflows, selection, files)
    if globals().get("_atelier_server") is not None:
        panel.drive.value = previous.drive.value
        panel.auth.value = previous.auth.value
    _atelier_server, atelier = server, panel
    display(panel.view)
