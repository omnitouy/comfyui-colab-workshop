"""Click real widgets with external services mocked."""

from base64 import b64decode
from html import escape, unescape
from pathlib import Path
import re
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


def panel(monkeypatch, tmp_path, entries=(), workflows=None):
    scope = {}
    for filename in ("runtime.py", "tunnel.py", "panel.py"):
        path = ROOT / "colab" / filename
        exec(compile(path.read_text(encoding="utf-8"), filename, "exec"), scope)
    scope["resources"] = lambda root: (False, "Disk · VRAM unavailable")
    scope["mount_cache"] = Mock(return_value=tmp_path / "cache")
    scope["install"] = Mock(return_value=tmp_path / "app")
    # No panel test may open a real tunnel.
    scope["open_external_access"] = Mock(side_effect=AssertionError("unexpected external access"))
    server = Mock()
    server.running.return_value = False
    server.start.return_value = "https://proxy.invalid/"
    server.external = None
    colab = SimpleNamespace(output=Mock(), userdata=Mock())
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    if workflows is None:
        workflows = {"graph.json": "{}"}
    ui = scope["Atelier"](tmp_path, server, workflows, list(entries), FILES)
    return ui, scope


def test_imported_panel_uses_runtime_without_cell(monkeypatch, tmp_path):
    from colab import panel as module, runtime, tunnel

    assert module.open_external_access is tunnel.open_external_access
    for name in ("copy_workflows", "install", "LaunchError", "proxy_origin"):
        assert getattr(module, name, None) is getattr(runtime, name), name
    monkeypatch.setattr(module, "resources", lambda _: (False, "CPU"))
    monkeypatch.setattr(module, "install", Mock(return_value=tmp_path / "app"))
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(output=Mock()))
    server = Mock()
    server.running.return_value = False
    server.start.return_value = "https://proxy.invalid/"
    server.external = None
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
    assert "Atelier Models" in ui.status.value
    assert "choose" in ui.status.value.lower() and "install" in ui.status.value.lower()
    for cue in ("Prepared selection", "Show catalog", "checkpoint", "node 1", "graph.json"):
        assert cue not in ui.status.value + ui.access.value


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
    assert ui.access.value.count("<iframe") == 1
    for cue in ("Get Started with a Template", "downward arrow", "Atelier Models", "Stop ComfyUI"):
        assert cue in ui.status.value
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


def test_only_private_frame_and_resize_without_reload(monkeypatch, tmp_path):
    ui, ns = panel(monkeypatch, tmp_path)
    ui.resize_button.click()
    assert ui.access.layout.height == "720px"
    ui.eligible.value = True
    ui.launch_button.click()
    proxy = ui.server.start.return_value
    frame = ui.access.value
    assert frame.count(proxy) == 1 and f'src="{proxy}"' in frame
    assert "_blank" not in frame and "new tab" not in frame.lower()
    assert proxy not in repr(ui.view) and proxy not in ui.status.value
    assert 'width="100%"' in frame and 'height="100%"' in frame
    assert 'width:100%;height:100%' in frame
    assert 'allow="clipboard-read; clipboard-write"' in frame
    assert ui.workspace.layout.display != "none"
    assert ui.access.layout.height == "720px"
    changes = []
    ui.access.observe(changes.append, names="value")
    ui.resize_button.click()
    assert int(ui.access.layout.height.removesuffix("px")) > 720
    assert "Restore" in ui.resize_button.description
    ui.resize_button.click()
    sys.modules["google.colab"].output.no_vertical_scroll.assert_called_once_with()
    assert ui.access.layout.height == "720px"
    assert "Enlarge" in ui.resize_button.description
    assert not changes and ui.access.value == frame
    ui.server.start.assert_called_once()
    ns["install"].assert_called_once()
    ui.resize_button.click()
    ui.stop_button.click()
    assert not ui.access.value and ui.workspace.layout.display == "none"
    ui.launch_button.click()
    assert ui.access.layout.height == "720px"


def test_resize_still_works_when_colab_refuses_to_expand_output(monkeypatch, tmp_path):
    ui, _ = panel(monkeypatch, tmp_path)
    ui.eligible.value = True
    ui.launch_button.click()
    expand = sys.modules["google.colab"].output.no_vertical_scroll
    expand.side_effect = RuntimeError("private detail")
    ui.resize_button.click()
    expand.assert_called_once_with()
    assert ui.access.layout.height == "1080px" and "private detail" not in repr(ui.view)
    ui.resize_button.click()
    assert ui.access.layout.height == "720px"


def test_originals_available_without_workflow_requests_or_session_files(monkeypatch, tmp_path):
    workflows = {name: (ROOT / "workflows" / name).read_text(encoding="utf-8")
                 for name in ("text-to-image.json", "image-to-image.json")}
    workflows["another.json"] = '{"title":"Été & </textarea><script>alert(1)</script>"}'
    folder = tmp_path / "user/default/workflows"
    folder.mkdir(parents=True)
    edited = folder / "text-to-image.json"
    edited.write_text("private edits")
    ui, _ = panel(monkeypatch, tmp_path, [ITEM], workflows)
    ui.eligible.value = True
    ui.launch_button.click()
    assert edited.read_text() == "private edits"
    assert ui.workspace in ui.view.children and ui.fallback in ui.workspace.children
    assert ui.fallback.selected_index is None and not ui.original.value
    assert all(name not in ui.status.value + ui.access.value for name in workflows)
    title = ui.fallback.get_title(0)
    assert "JSON" in title and "save" in title.lower()
    assert len(ui.workflow.options) == len(workflows)
    changes = []
    ui.access.observe(changes.append, names="value")

    # Even the newly installed copies can have changed since startup.
    for path in folder.glob("*.json"):
        path.write_text("private edits")
    ui.fallback.selected_index = 0
    assert "text-to-image.new.json" in ui.original.value
    for name, content in workflows.items():
        ui.workflow.value = name
        markup = ui.original.value
        assert "File → Open" in markup and f'download="{name}"' in markup
        assert markup.index("File → Save") < markup.index("File → Export") < markup.index("File → Open")
        assert "current workflow" in markup and ".json" in markup and "device" in markup
        assert "copy" in markup.lower() and "paste" in markup.lower()
        assert "canvas" in markup and "Workflows" in markup
        for cue in ("Fit View", "period key", "zoom in"):
            assert cue in markup
        assert markup.count("href=") == 1
        data = re.search(r'href="data:application/json;base64,([^"]+)"', markup)
        assert data and b64decode(data[1], validate=True) == content.encode("utf-8")
        text = re.search(r"<textarea [^>]*readonly[^>]*>(.*?)</textarea>", markup, re.S)
        assert text and unescape(text[1]) == content
        for forbidden in ("<script", "private edits", "test.safetensors", "https:", "http:", "/userdata"):
            assert forbidden not in markup
    ui.fallback.selected_index = None
    assert not ui.original.value and not changes
    assert not sys.modules["google.colab"].output.mock_calls
    ui.fallback.selected_index = 0
    ui.stop_button.click()
    assert ui.fallback.selected_index is None and not ui.original.value


def test_failed_restart_hides_stale_access_and_identifies_step(monkeypatch, tmp_path):
    ui, ns = panel(monkeypatch, tmp_path)
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(output=Mock()))
    ui.eligible.value = True
    ui.launch_button.click()
    assert "0.49.3" in ui.status.value and ui.access.value
    ns["install"].side_effect = subprocess.CalledProcessError(1, ["git", "fetch", "forbidden"])
    ui.launch_button.click()
    assert not ui.access.value
    assert ui.workspace.layout.display == "none"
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


@pytest.fixture
def launched_panel(monkeypatch, tmp_path):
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
        yield ui, ns, output, spawn
    finally:
        server.stop()


def test_stale_extension_detected_before_install(monkeypatch, tmp_path):
    ui, ns = panel(monkeypatch, tmp_path)
    ns["install_extension"](tmp_path, FILES)
    old = tmp_path / "custom_nodes/atelier_models/web/models.js"
    old.write_text("old version")
    ui.eligible.value = True
    ui.launch_button.click()
    assert "updated notebook" in ui.status.value and "fresh" in ui.status.value
    assert old.read_text() == "old version"
    ns["install"].assert_not_called()
    ui.server.start.assert_not_called()


def test_running_server_survives_panel_recreation_without_install(launched_panel, tmp_path):
    ui, ns, output, spawn = launched_panel
    server, proxy = ui.server, ui.server.proxy
    # The same kernel may redraw the panel or lose the cell output.
    reopened = ns["Atelier"](tmp_path, server, ui.workflows, [], FILES)
    assert proxy in reopened.access.value
    reopened.eligible.value = True
    reopened.launch_button.click()
    reopened.access.value = ""
    reopened.launch_button.click()
    assert proxy in reopened.access.value
    ns["install"].assert_called_once_with(tmp_path)
    output.eval_js.assert_called_once_with(
        "google.colab.kernel.accessAllowed ? google.colab.kernel.proxyPort(8188, {cache: false}) : null",
        timeout_sec=30)
    spawn.assert_called_once()
    cmd = spawn.call_args.args[0]
    assert cmd[cmd.index("--enable-cors-header") + 1] == "https://private.invalid"
    server.stop()
    spawn.return_value.terminate.assert_called_once()


def test_private_tab_requires_a_gesture_and_keeps_the_frame(launched_panel):
    ui, ns, output, spawn = launched_panel
    # Colab's helper is a secondary, collapsed attempt.
    assert ui.native in ui.workspace.children and ui.native.selected_index is None
    assert ui.native.children[0].children == (ui.tab_button, ui.tab_access)
    assert ui.tab_button.description == "Try Colab’s deprecated tab"
    assert "may fail" in ui.native.get_title(0)
    assert not ui.tab_access.value and "_blank" not in repr(ui.view) + ui.access.value
    output.eval_js.assert_called_once()
    frame = ui.access.value
    changes = []
    ui.access.observe(changes.append, names="value")
    target = "https://private.invalid/"
    output.eval_js.return_value = target
    ui.tab_button.click()
    output.eval_js.assert_called_with(
        "google.colab.kernel.accessAllowed ? google.colab.kernel.proxyPort(8188) : null",
        timeout_sec=30)
    assert output.eval_js.call_count == 2
    link = ui.tab_access.value
    for cue in (f' href="{target}"', f'data-href="{target}"', 'target="_blank"', 'rel="noopener noreferrer"',
                "deprecated", "partitioned storage", "address private", "stays blank", "close", "Enlarge ComfyUI",
                "this cell", "without restarting"):
        assert cue in link
    assert "private.invalid" not in (repr(ui.view) + ui.status.value + ui.notice.value).lower()
    assert "window.open" not in link and "<script" not in link
    ui.resize_button.click()
    assert not changes and ui.access.value == frame and ui.access.layout.height == "1080px"
    spawn.assert_called_once()
    ns["install"].assert_called_once()
    ui.stop_button.click()
    assert not ui.tab_access.value and not ui.access.value and ui.workspace.layout.display == "none"
    spawn.return_value.terminate.assert_called_once()


@pytest.mark.parametrize("reply", [
    None, RuntimeError("confidential detail"), "http://private.invalid/",
    "https://private.invalid/?confidential", "https://confidential.invalid/", "https://private.invalid:8443/"
])
def test_refused_tab_clears_previous_link_without_leaking_or_reloading(launched_panel, reply):
    ui, _, output, spawn = launched_panel
    frame = ui.access.value
    ui.tab_button.click()
    assert 'target="_blank"' in ui.tab_access.value
    output.eval_js.side_effect = [reply]
    ui.tab_button.click()
    message = ui.tab_access.value
    assert "Enlarge ComfyUI" in message and "this cell" in message
    assert not any(s in message for s in ("href", "<a ", "_blank"))
    assert not any(s in (repr(ui.view) + message).lower() for s in ("confidential", ".invalid"))
    assert not ui.tab_button.disabled
    ui.resize_button.click()
    assert ui.access.layout.height == "1080px" and ui.access.value == frame
    spawn.assert_called_once()
    spawn.return_value.terminate.assert_not_called()


@pytest.mark.parametrize("running", [True, False])
def test_tab_never_queries_colab_without_a_live_proxy(launched_panel, running):
    ui, _, output, _ = launched_panel
    if running:
        ui.server.proxy = None  # Local CPU mode
    else:
        ui.server.process.poll.return_value = 1
    ui.tab_button.click()
    output.eval_js.assert_called_once()  # Iframe at launch only
    assert "Enlarge ComfyUI" in ui.tab_access.value
    assert "href" not in ui.tab_access.value and ".invalid" not in ui.tab_access.value


def test_failed_relaunch_removes_private_tab(launched_panel):
    ui, ns, _, _ = launched_panel
    ui.tab_button.click()
    assert 'target="_blank"' in ui.tab_access.value
    ui.server.process.poll.return_value = 1
    ns["install"].side_effect = OSError("confidential detail")
    ui.launch_button.click()
    assert not ui.tab_access.value and not ui.access.value
    assert ui.workspace.layout.display == "none" and "confidential" not in repr(ui.view)


def fake_access(ns, error=None):
    """Stand in for the tunnel and publish a running access on the server."""
    access = SimpleNamespace(url="https://quiet-paper-boat.trycloudflare.com/",
                             code="private-code-<>&", running=Mock(return_value=True), stop=Mock())

    def open_access(server, directory, progress=None, on_exit=None):
        progress("Starting…")
        if error:
            raise error
        server.external = access
        return access

    ns["open_external_access"] = Mock(side_effect=open_access)
    return access


def test_cloudflare_tab_stays_off_behind_a_warning(launched_panel, tmp_path):
    ui, ns, _, spawn = launched_panel
    section = next(child for child in ui.workspace.children
                   if ui.external_access in getattr(child, "children", ()))
    warning, buttons = section.children[:2]
    assert buttons.children == (ui.external_button, ui.revoke_button)
    assert ui.external_button.description == "Enable protected Cloudflare tab"
    for cue in ("from the Internet", "through Cloudflare", "Colab’s rules still apply",
                "your own use", "allow tunnels", "Never share the link or the access code",
                "don’t need it"):
        assert cue in warning.value
    reopened = ns["Atelier"](tmp_path, ui.server, ui.workflows, [], FILES)
    for current in (ui, reopened):
        assert not current.external_access.value and not current.external_status.value
    ns["open_external_access"].assert_not_called()
    spawn.assert_called_once()  # ComfyUI only.


def test_enabling_shows_a_link_and_the_code_apart(launched_panel, tmp_path):
    ui, ns, _, _ = launched_panel
    access = fake_access(ns)
    frame, changes = ui.access.value, []
    ui.access.observe(changes.append, names="value")
    ui.external_button.click()
    assert ns["open_external_access"].call_args.args == (ui.server, tmp_path / "tools")
    markup = ui.external_access.value
    for cue in (f'href="{access.url}"', 'target="_blank"', 'rel="noopener noreferrer"',
                f'readonly value="{escape(access.code)}"'):
        assert cue in markup
    assert markup.count("private-code") == 1
    visible = repr(ui.view) + ui.status.value + ui.external_status.value
    assert "private-code" not in visible and "trycloudflare" not in visible
    assert "External access is on" in ui.external_status.value
    assert not ui.external_button.disabled and not changes and ui.access.value == frame
    # Another click or a redrawn panel shows the same access without opening a new one.
    ui.external_button.click()
    reopened = ns["Atelier"](tmp_path, ui.server, ui.workflows, [], FILES)
    assert ui.external_access.value == reopened.external_access.value == markup
    ns["open_external_access"].assert_called_once()


def test_spontaneous_exit_after_redraw_clears_the_current_panel(launched_panel, tmp_path):
    ui, ns, _, _ = launched_panel
    access = fake_access(ns)
    ui.external_button.click()
    access.on_exit = ns["open_external_access"].call_args.kwargs["on_exit"]
    reopened = ns["Atelier"](tmp_path, ui.server, ui.workflows, [], FILES)
    assert reopened.external_access.value
    access.running.return_value = False
    access.on_exit(access)
    assert not reopened.external_access.value and "ended" in reopened.external_status.value
    assert reopened.access.value and reopened.server.running()
    ns["open_external_access"].assert_called_once()


@pytest.mark.parametrize("control", ["revoke_button", "stop_button"])
def test_stop_buttons_revoke_external_access(launched_panel, control):
    ui, ns, _, spawn = launched_panel
    access = fake_access(ns)
    ui.external_button.click()
    getattr(ui, control).click()
    access.stop.assert_called_once()
    assert not ui.external_access.value and ui.server.external is None
    if control == "revoke_button":
        assert "no longer work" in ui.external_status.value and ui.access.value
        spawn.return_value.terminate.assert_not_called()
    else:
        assert not ui.external_status.value and not ui.access.value
        spawn.return_value.terminate.assert_called_once()


@pytest.mark.parametrize("error", [None, RuntimeError("confidential detail")])
def test_failed_external_access_keeps_the_embedded_view(launched_panel, error):
    ui, ns, _, _ = launched_panel
    fake_access(ns, error or ns["LaunchError"]("Cloudflare <did> not connect."))
    frame = ui.access.value
    ui.external_button.click()
    message = ui.external_status.value
    assert "Enlarge ComfyUI" in message and not ui.external_access.value
    assert ui.access.value == frame and not ui.external_button.disabled
    assert "confidential" not in repr(ui.view) + message
    if error is None:
        assert "&lt;did&gt;" in message and "No external access is open" in message
    ui.resize_button.click()
    assert ui.access.layout.height == "1080px"


def test_access_ending_on_its_own_or_with_a_relaunch_clears_the_link(launched_panel):
    ui, ns, _, _ = launched_panel
    access = fake_access(ns)
    ui.external_button.click()
    on_exit = ns["open_external_access"].call_args.kwargs["on_exit"]
    on_exit(SimpleNamespace())  # A late notice from an earlier opening changes nothing.
    assert ui.external_access.value
    on_exit(access)
    assert not ui.external_access.value and "ended" in ui.external_status.value
    ui.external_button.click()
    ui.server.process.poll.return_value = 1  # ComfyUI died, then the relaunch fails.
    ns["install"].side_effect = OSError("confidential detail")
    ui.launch_button.click()
    access.stop.assert_called_once()
    assert not ui.external_access.value and ui.server.external is None


def test_external_access_needs_the_running_view(monkeypatch, tmp_path):
    ui, ns = panel(monkeypatch, tmp_path)
    ui.external_button.click()
    ns["open_external_access"].assert_not_called()
    assert not ui.external_status.value


def test_stopped_server_asks_for_a_restart_instead_of_opening(launched_panel):
    ui, ns, _, _ = launched_panel
    ui.server.process.poll.return_value = 1
    ui.external_button.click()
    ns["open_external_access"].assert_not_called()
    assert "Start ComfyUI" in ui.external_status.value and not ui.external_access.value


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
