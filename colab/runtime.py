"""Session setup and private notebook server."""

import http.client
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import re
import select
import socket
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit


COMFY_REF = "a75193d3fb7218b5bc53d8be6f2542a6cbcc5def"
COMFY_URL = "https://github.com/Comfy-Org/ComfyUI.git"
CONFIG_LIMIT = 1024 * 1024
EXTENSION_NAMES = {"__init__.py", "models.py", "web/models.js"}


class LaunchError(RuntimeError):
    """A user-facing diagnostic without logs or private parameters."""


def child_environment():
    # Do not pass the kernel environment or its configuration directories to the server.
    return {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": ".", "TMPDIR": ".",
            "XDG_CACHE_HOME": ".cache", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"}


def install_extension(root, files, *, check_only=False):
    """Install only the three embedded source files without replacing existing code."""
    conflict = ("Unexpected or modified extension directory. Save your results and open the "
                "updated notebook in a fresh session.")
    if (set(files) != EXTENSION_NAMES or any(not isinstance(s, str) or not s for s in files.values())
            or root.resolve() != root.absolute()):
        raise LaunchError(conflict)
    nodes = root / "custom_nodes"
    if nodes.is_symlink() or (nodes.exists() and not nodes.is_dir()):
        raise LaunchError(conflict)
    if check_only and (not nodes.exists() or not any(nodes.iterdir())):
        return
    if not check_only:
        nodes.mkdir(parents=True, exist_ok=True)
    target = nodes / "atelier_models"
    if not check_only and not any(nodes.iterdir()):
        # Keep the staging directory outside ComfyUI's search paths.
        with tempfile.TemporaryDirectory(dir=root) as temp:
            source = Path(temp) / "atelier_models"
            (source / "web").mkdir(parents=True)
            for name, text in files.items():
                with (source / name).open("xb") as out:
                    out.write(text.encode("utf-8"))
            source.rename(target)

    # A startup script or Python cache could load before the extension.
    for folder, expected in (
        (nodes, {"atelier_models"}), (target, {"__init__.py", "models.py", "web"}),
        (target / "web", {"models.js"}),
    ):
        if (folder.is_symlink() or not folder.is_dir()
                or {path.name for path in folder.iterdir()} != expected):
            raise LaunchError(conflict)
    for name, text in files.items():
        path = target / name
        data = text.encode("utf-8")
        if (path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1
                or path.stat().st_size != len(data) or path.read_bytes() != data):
            raise LaunchError(conflict)


def copy_workflows(root, workflows):
    directory = root / "user/default/workflows"
    directory.mkdir(parents=True, exist_ok=True)
    names = []
    for name, content in workflows.items():
        dest = directory / name
        number = 1
        while dest.exists() and dest.read_bytes() != content.encode("utf-8"):
            suffix = "" if number == 1 else f".{number}"
            dest = directory / f"{Path(name).stem}.new{suffix}.json"
            number += 1
        if not dest.exists():
            with dest.open("x", encoding="utf-8") as file:
                file.write(content)
        names.append(dest.name)
    return names


def torch_versions():
    pins = {}
    for package in ("torch", "torchvision", "torchaudio"):
        try:
            pins[package] = version(package)
        except PackageNotFoundError:
            continue
    if "torch" not in pins:
        raise LaunchError("PyTorch is missing. Use a Colab runtime with PyTorch.")
    return pins


def _git(directory, *args):
    return subprocess.run(
        ["git", *args], cwd=directory, check=True, timeout=180,
        capture_output=True, text=True, env=child_environment(), stdin=subprocess.DEVNULL,
    ).stdout.strip()


def verify_checkout(app):
    # Without a repository here, Git might report a parent repository instead.
    if (app.is_symlink() or not (app / ".git").exists()
            or not (app / "main.py").is_file() or not (app / "requirements.txt").is_file()
            or _git(app, "--no-optional-locks", "rev-parse", "HEAD") != COMFY_REF
            or _git(app, "--no-optional-locks", "status", "--porcelain")):
        raise LaunchError("ComfyUI source differs from the expected version. Save your results "
                          "and open the updated notebook in a fresh session.")


def checkout(root):
    app = root / "application"
    if app.exists():
        verify_checkout(app)
        return app
    # Keep the installation directory only after verifying the source.
    with tempfile.TemporaryDirectory(dir=root) as staging:
        source = Path(staging) / "source"
        source.mkdir()
        _git(source, "init", "-q")
        _git(source, "fetch", "--depth=1", COMFY_URL, COMFY_REF)
        _git(source, "checkout", "--detach", COMFY_REF)
        verify_checkout(source)
        source.rename(app)
    return app


def install(root):
    root.mkdir(exist_ok=True, parents=True)
    before = torch_versions()
    app = checkout(root)
    constraints = root / "versions-torch.txt"
    constraints.write_text("".join(f"{key}=={value}\n" for key, value in before.items()))
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints),
             "-r", str(app / "requirements.txt")],
            cwd=root, env=child_environment(), stdin=subprocess.DEVNULL,
            check=True, timeout=600, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    finally:
        after = torch_versions()
        if any(after.get(k) != v for k, v in before.items()):
            raise LaunchError("PyTorch versions changed. Start a fresh session.") from None
    return app


def proxy_origin(url):
    # Use the same proxyPort result for the iframe and the exact CORS origin.
    if not isinstance(url, str) or not re.fullmatch(
        r"https://[a-z0-9.-]+(?::[0-9]{1,5})?/?", url, re.ASCII | re.IGNORECASE
    ):
        raise ValueError("Invalid Colab proxy address.")
    parsed = urlsplit(url)
    if not parsed.hostname or parsed.port == 0 or any(
        not label or label.startswith("-") or label.endswith("-")
        for label in parsed.hostname.split(".")
    ):
        raise ValueError("Invalid Colab proxy address.")
    # Browsers serialize HTTPS origins in lowercase without the default port.
    port = "" if parsed.port in (None, 443) else f":{parsed.port}"
    return f"https://{parsed.hostname}{port}"


class Server:
    """Track the child process in the kernel without a PID file."""

    def __init__(self, port=8188):
        self.port = port
        self.process = None
        self.proxy = None
        self.launch_notice = ""
        self.external = None  # Optional external tab opened for this server.

    def running(self):
        return self.process is not None and self.process.poll() is None

    def stop_external(self):
        access, self.external = self.external, None
        if access is not None:
            access.stop()

    def window_url(self, resolve_proxy):
        """Resolve an optional tab only for the running iframe's private origin."""
        if not self.running():
            raise LaunchError("ComfyUI is not running.")
        process = self.process
        expected = proxy_origin(self.proxy)
        # Colab's deprecated serve_kernel_port_as_window omits the iframe's
        # cache option. Resolve separately without changing the server's CORS.
        url = resolve_proxy(
            "google.colab.kernel.accessAllowed ? "
            f"google.colab.kernel.proxyPort({self.port}) : null"
        )
        if proxy_origin(url) != expected or self.process is not process or not self.running():
            raise LaunchError("Private tab unavailable.")
        return url.rstrip("/") + "/"

    def _check_port(self):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", self.port))
            except OSError:
                raise LaunchError("Local port unavailable. No process was stopped.") from None

    def _get_json(self, path, deadline):
        timeout = min(2, max(0.01, deadline - time.monotonic()))
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        conn.debuglevel = 0
        try:
            headers = {"Origin": proxy_origin(self.proxy)} if self.proxy else {}
            conn.request("GET", path, headers=headers)
            with conn.getresponse() as response:
                if response.status == 200:
                    return json.load(response)
        finally:
            conn.close()

    def _wait(self, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self.running():
                raise LaunchError("ComfyUI exited during startup.")
            try:
                stats = self._get_json("/system_stats", deadline)
                if isinstance(stats, dict):
                    # Another process may have taken the port since the initial check.
                    if stats["system"]["argv"] != self.process.args[2:]:
                        raise LaunchError("Found an unexpected server on the local port.")
                    if stats["system"]["comfyui_version"] == "0.49.3" and stats["devices"]:
                        state = self._get_json("/atelier/models/state", deadline)
                        if (not isinstance(state, dict)
                                or state.get("status") not in ("idle", "running", "done", "error")):
                            raise LaunchError("Model extension unavailable. Check your session.")
                        if self.running():
                            return
            except (OSError, http.client.HTTPException, KeyError, ValueError, TypeError):
                pass
            time.sleep(min(0.5, max(0, deadline - time.monotonic())))
        raise TimeoutError("ComfyUI did not respond in time.")

    def _send_config(self, fd, data, deadline):
        # The selection may exceed pipe capacity before the extension loads.
        os.set_blocking(fd, False)
        remaining = memoryview(data)
        while remaining:
            if not self.running():
                raise LaunchError("ComfyUI exited during startup.")
            delay = deadline - time.monotonic()
            if delay <= 0:
                raise TimeoutError("Configuration delivery timed out.")
            try:
                remaining = remaining[os.write(fd, remaining):]
            except BlockingIOError:
                select.select([], [fd], [], min(delay, 0.1))
            except BrokenPipeError:
                raise LaunchError("ComfyUI exited before reading its configuration.") from None

    def start(self, app, root, resolve_proxy, *, cpu, extension_files, selection,
              drive_dir=None, save_to_drive=False, token=None, timeout=180):
        if self.running():
            return self.proxy
        self.stop_external()  # An old tunnel must never outlive its server.
        self.proxy = None
        self._check_port()
        if os.path.lexists(app / "extra_model_paths.yaml"):
            raise LaunchError("Extra model paths are not allowed. Start a fresh session.")
        install_extension(root, extension_files)
        models = root / "models"
        models.mkdir(parents=True, exist_ok=True)
        args = [
            sys.executable, "-B", str(app / "main.py"), "--listen", "127.0.0.1",
            "--port", str(self.port), "--base-directory", str(root),
            "--models-directory", str(models), "--disable-all-custom-nodes",
            "--whitelist-custom-nodes", "atelier_models",
            "--disable-auto-launch", "--offline", "--disable-assets",
        ]
        if cpu:
            args.append("--cpu")
        origin = url = None
        if resolve_proxy is not None:
            # Match Colab's uncached serve_kernel_port_as_iframe. Calling the
            # display helper afterwards would resolve the proxy a second time.
            url = resolve_proxy(
                "google.colab.kernel.accessAllowed ? "
                f"google.colab.kernel.proxyPort({self.port}, {{cache: false}}) : null"
            )
            origin = proxy_origin(url)
            args.extend(["--enable-cors-header", origin])
        elif not cpu:
            raise LaunchError("The private Colab proxy is required.")
        if (not isinstance(selection, list) or type(save_to_drive) is not bool
                or (drive_dir is None and save_to_drive)
                or (drive_dir is not None and not Path(drive_dir).is_absolute())
                or (token is not None and not isinstance(token, str))):
            raise LaunchError("Invalid launch configuration.")
        data = json.dumps({
            "selection": selection, "drive_dir": str(drive_dir) if drive_dir is not None else None,
            "save_to_drive": save_to_drive, "token": token, "origin": origin,
        }, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(data) > CONFIG_LIMIT:
            raise LaunchError("Configuration exceeds 1 MiB. Reduce the selection.")
        deadline = time.monotonic() + timeout
        read_fd, write_fd = os.pipe()
        try:
            try:
                try:
                    self.process = subprocess.Popen(
                        args, cwd=root, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL, pass_fds=(read_fd,),
                        env={**child_environment(), "ATELIER_CONFIG_FD": str(read_fd)},
                    )
                finally:
                    os.close(read_fd)
                self._send_config(write_fd, data, deadline)
            finally:
                # Closing signals the end of the JSON, even after a partial write.
                os.close(write_fd)
            self.proxy = url
            self._wait(deadline - time.monotonic())
        except BaseException:
            self.stop()
            raise
        return self.proxy

    def stop(self):
        try:
            self.stop_external()  # Revoke outside access before ComfyUI goes away.
        finally:
            if self.running():
                self.process.terminate()
                try:
                    self.process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
            self.process = None
            self.proxy = None
            self.launch_notice = ""
