"""Click real widgets with external services mocked."""

from pathlib import Path
import secrets
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


ROOT = Path(__file__).resolve().parents[1]
ITEM = dict(type="checkpoints", file="batch/test.safetensors", repo="example/sample", revision="main")


FILES = {"__init__.py": "# data", "models.py": "# engine", "web/models.js": "// interface"}


def panel(monkeypatch, tmp_path, entries=()):
    scope = {}
    for filename in ("runtime.py", "panel.py"):
        path = ROOT / "colab" / filename
        exec(compile(path.read_text(encoding="utf-8"), filename, "exec"), scope)
    scope["resources"] = lambda root: (False, "Disk · VRAM unavailable")
    scope["mount_cache"] = Mock(return_value=tmp_path / "cache")
    scope["install"] = Mock(return_value=tmp_path / "app")
    server = Mock()
    server.running.return_value = False
    server.start.return_value = "https://proxy.invalid/"
    colab = SimpleNamespace(output=Mock(), userdata=Mock())
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    ui = scope["Atelier"](tmp_path, server, {"graph.json": "{}"}, list(entries), FILES)
    return ui, scope


def test_imported_panel_uses_runtime_without_cell(monkeypatch, tmp_path):
    from colab import panel as module, runtime

    for name in ("copy_workflows", "install", "LaunchError", "proxy_origin"):
        assert getattr(module, name, None) is getattr(runtime, name), name
    monkeypatch.setattr(module, "resources", lambda _: (False, "CPU"))
    monkeypatch.setattr(module, "install", Mock(return_value=tmp_path / "app"))
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(output=Mock()))
    server = Mock()
    server.running.return_value = False
    server.start.return_value = "https://proxy.invalid/"
    ui = module.Atelier(tmp_path, server, {"graph.json": "{}"}, [], FILES)
    ui.eligible.value = True
    ui.launch_button.click()
    assert (tmp_path / "user/default/workflows/graph.json").read_text() == "{}"
    module.install.assert_called_once_with(tmp_path)
    assert server.start.return_value in ui.access.value
    server.start.side_effect = runtime.LaunchError("Access <denied>.")
    ui.launch_button.click()
    assert not ui.access.value and ui.status.value == "Access &lt;denied&gt;."


@pytest.mark.parametrize("entries", [[], [ITEM]])
def test_choices_are_only_in_comfyui(monkeypatch, tmp_path, entries):
    ui, ns = panel(monkeypatch, tmp_path, entries)
    assert ui.drive.value == "off" and not ui.auth.value and not ui.eligible.value
    assert "test.safetensors" not in repr(ui.view)
    for name in ("catalog_button", "selection_button", "manual_button", "transfer", "progress"):
        assert not hasattr(ui, name)
    ui.eligible.value = True
    ui.launch_button.click()
    ns["mount_cache"].assert_not_called()
    sys.modules["google.colab"].userdata.get.assert_not_called()
    assert ui.server.start.call_args.kwargs == {
        "extension_files": FILES, "selection": entries, "cpu": True,
        "drive_dir": None, "save_to_drive": False, "token": None,
    }
    assert "test.safetensors" not in repr(ui.view)
    assert "Atelier Models" in ui.access.value


@pytest.mark.parametrize("mode", ["read", "save"])
def test_options_applied_once_per_start(monkeypatch, tmp_path, mode):
    ui, ns = panel(monkeypatch, tmp_path, [ITEM])
    get = sys.modules["google.colab"].userdata.get
    sentinel = secrets.token_hex(10)
    get.return_value = f"  {sentinel}  "
    ui.auth.value = True
    ui.drive.value = mode
    ui.launch_button.click()
    get.assert_not_called()
    ns["mount_cache"].assert_not_called()
    ui.eligible.value = True
    ui.launch_button.click()
    settings = ui.server.start.call_args.kwargs
    assert settings["drive_dir"] == tmp_path / "cache"
    assert settings["save_to_drive"] == (mode == "save")
    assert settings["token"] == sentinel
    assert sentinel not in repr(ui.view)
    ui.server.running.return_value = True
    ui.server.proxy = ui.server.start.return_value
    ui.drive.value = "off"
    ui.auth.value = False
    ui.launch_button.click()
    ui.server.start.assert_called_once()
    ns["mount_cache"].assert_called_once_with()
    get.assert_called_once_with("HF_TOKEN")
    assert "stop" in repr(ui.view).lower() and "restart" in repr(ui.view).lower()
    ui.stop_button.click()
    ui.server.running.return_value = False
    ui.launch_button.click()
    assert ui.server.start.call_args.kwargs["token"] is None
    assert ui.server.start.call_args.kwargs["drive_dir"] is None
    get.assert_called_once()
    ns["mount_cache"].assert_called_once()


@pytest.mark.parametrize("missing", [None, " ", RuntimeError("confidential detail")])
def test_drive_and_missing_token_warnings_survive_launch(monkeypatch, tmp_path, missing):
    ui, ns = panel(monkeypatch, tmp_path)
    get = sys.modules["google.colab"].userdata.get
    if isinstance(missing, Exception):
        get.side_effect = missing
    else:
        get.return_value = missing
    ns["mount_cache"].side_effect = OSError("confidential detail")
    ui.auth.value = ui.eligible.value = True
    ui.drive.value = "save"
    ui.launch_button.click()
    ui.server.start.assert_called_once()
    settings = ui.server.start.call_args.kwargs
    assert settings["token"] is None and settings["drive_dir"] is None
    assert not settings["save_to_drive"]
    assert ui.access.value and "unavailable" in ui.notice.value
    assert "Drive" in ui.notice.value and "HF_TOKEN" in ui.notice.value
    assert "confidential detail" not in repr(ui.view)
    ui.stop_button.click()
    assert not ui.notice.value


def test_consent_launch_stop_and_errors(monkeypatch, tmp_path):
    ui, ns = panel(monkeypatch, tmp_path)
    output = SimpleNamespace(eval_js=Mock())
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(output=output))
    ui.launch_button.click()
    ns["install"].assert_not_called()
    ui.server.start.assert_not_called()
    ui.server.stop.assert_not_called()
    ui.eligible.value = True
    ui.launch_button.click()
    ui.server.start.assert_called_once()
    assert ui.server.start.call_args.kwargs["cpu"]
    assert "https://proxy.invalid/" in ui.access.value
    assert "<iframe" in ui.access.value and "graph.json" in ui.access.value
    for cue in ("Get Started With A Template", "downward arrow", "Workflows", "Fit View", "period key", "zoom in"):
        assert cue in ui.access.value
    ui.stop_button.click()
    ui.server.stop.assert_called_once()
    assert not ui.access.value
    ns["install"].side_effect = OSError("forbidden")
    ui.launch_button.click()
    assert "forbidden" not in ui.status.value and "failed" in ui.status.value
    ns["install"].side_effect = None
    ui.server.start.side_effect = ValueError("forbidden")
    ui.launch_button.click()
    assert "forbidden" not in ui.status.value and "proxy" in ui.status.value


def test_failed_restart_hides_stale_access_and_identifies_step(monkeypatch, tmp_path):
    ui, ns = panel(monkeypatch, tmp_path)
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(output=Mock()))
    ui.eligible.value = True
    ui.launch_button.click()
    assert "0.49.3" in ui.status.value and ui.access.value
    ns["install"].side_effect = subprocess.CalledProcessError(1, ["git", "fetch", "forbidden"])
    ui.launch_button.click()
    assert not ui.access.value
    assert "Git" in ui.status.value and "forbidden" not in ui.status.value
    ns["install"].side_effect = subprocess.TimeoutExpired(["python", "-m", "pip", "forbidden"], 5)
    ui.launch_button.click()
    assert "dependencies" in ui.status.value and "forbidden" not in ui.status.value


def test_launch_twice_keeps_the_open_frame(monkeypatch, tmp_path):
    ui, ns = panel(monkeypatch, tmp_path)
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(output=Mock()))
    ui.eligible.value = True
    ui.launch_button.click()
    ui.server.running.return_value = True
    ui.server.proxy = ui.server.start.return_value
    changes = []
    ui.access.observe(changes.append, names="value")
    ui.launch_button.click()
    ui.server.start.assert_called_once()
    ns["install"].assert_called_once()
    assert not changes


def test_running_server_survives_panel_recreation_without_install(monkeypatch, tmp_path):
    ui, ns = panel(monkeypatch, tmp_path)
    server = ui.server = ns["Server"]()
    proxy = "https://Private.invalid:443/"
    output = SimpleNamespace(eval_js=Mock(return_value=proxy))
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(output=output))
    monkeypatch.setattr(server, "_check_port", Mock())
    monkeypatch.setattr(server, "_wait", Mock())
    monkeypatch.setattr(server, "_send_config", Mock())
    process = Mock()
    process.poll.return_value = None
    spawn = Mock(return_value=process)
    monkeypatch.setattr(subprocess, "Popen", spawn)
    try:
        ui.eligible.value = True
        ui.launch_button.click()
        assert server.running() and proxy in ui.access.value
        # The same kernel may redraw the panel or lose the cell output.
        reopened = ns["Atelier"](tmp_path, server, ui.workflows, [], FILES)
        assert proxy in reopened.access.value
        reopened.eligible.value = True
        reopened.launch_button.click()
        reopened.access.value = ""
        reopened.launch_button.click()
        assert proxy in reopened.access.value
        ns["install"].assert_called_once_with(tmp_path)
        output.eval_js.assert_called_once_with("google.colab.kernel.proxyPort(8188)", timeout_sec=30)
        spawn.assert_called_once()
        cmd = spawn.call_args.args[0]
        assert cmd[cmd.index("--enable-cors-header") + 1] == "https://private.invalid"
    finally:
        server.stop()
    process.terminate.assert_called_once()


def test_disk_and_gpu_are_distinct(monkeypatch, tmp_path):
    scope = {}
    exec((ROOT / "colab/panel.py").read_text(encoding="utf-8"), scope)
    monkeypatch.setattr(shutil, "disk_usage", Mock(return_value=SimpleNamespace(free=20 * 2**30)))
    cuda = Mock()
    cuda.mem_get_info.return_value = (3 * 2**30, 8 * 2**30)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(shutil, "which", lambda name: name)
    run = Mock(return_value=SimpleNamespace(stdout="3072, 8192\n", returncode=0))
    monkeypatch.setattr(subprocess, "run", run)
    available, message = scope["resources"](tmp_path)
    assert not cuda.method_calls
    run.assert_called_once()
    args, options = run.call_args.args[0], run.call_args.kwargs
    assert isinstance(args, list) and args[0] == "nvidia-smi"
    assert "--query-gpu=memory.free,memory.total" in args
    assert "--id=0" in args and "--format=csv,noheader,nounits" in args
    assert not options.get("shell") and 0 < options["timeout"] <= 5
    assert options["check"] and options["stderr"] == subprocess.DEVNULL
    assert available and "Free local disk space 20.00 GiB" in message
    assert "Free VRAM 3.00 GiB of 8.00 GiB" in message


@pytest.mark.parametrize("failure", [
    None, FileNotFoundError(), subprocess.TimeoutExpired("nvidia-smi", 3),
    subprocess.CalledProcessError(1, ["nvidia-smi"], stderr="forbidden"),
    "", "N/A, N/A", "8193, 8192", "0, 0", "-1, 8192", "forbidden", "0, 8192, 3",
])
def test_cpu_fallback_when_vram_cannot_be_measured(monkeypatch, tmp_path, failure):
    scope = {}
    exec((ROOT / "colab/panel.py").read_text(encoding="utf-8"), scope)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(shutil, "which", lambda name: None if failure is None else name)
    run = Mock()
    if isinstance(failure, BaseException):
        run.side_effect = failure
    else:
        run.return_value = SimpleNamespace(stdout=failure, returncode=0)
    monkeypatch.setattr(subprocess, "run", run)
    gpu, message = scope["resources"](tmp_path)
    assert run.call_count == int(failure is not None)
    assert not gpu and "CPU" in message and "VRAM reading unavailable" in message
    assert "Free local disk space" in message and "forbidden" not in message
