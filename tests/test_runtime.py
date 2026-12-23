"""Server lifecycle, installation and non-destructive copying."""

import json
import os
from pathlib import Path
import secrets
import time
import socket
import subprocess
from unittest.mock import Mock

import pytest


FILES = {"__init__.py": "# data", "models.py": "# engine", "web/models.js": "// interface"}
PARAMS = {"extension_files": FILES, "selection": []}


@pytest.fixture
def rt():
    path = Path(__file__).parents[1] / "colab/runtime.py"
    assert path.is_file(), "The launcher must be available to embed."
    from colab import runtime
    return runtime


def test_runtime_source():
    assert (Path(__file__).parents[1] / "colab/runtime.py").is_file()


def test_preserve_workflows(rt, tmp_path):
    base = tmp_path / "user/default/workflows"
    base.mkdir(parents=True)
    (base / "test.json").write_text("edited")
    (base / "test.new.json").write_text("also edited")
    for _ in range(2):
        rt.copy_workflows(tmp_path, {"test.json": "{}"})
    assert {file.name: file.read_text() for file in base.iterdir()} == {
        "test.json": "edited", "test.new.json": "also edited",
        "test.new.2.json": "{}"}


@pytest.mark.parametrize("value", [
    "http://proxy.invalid/", "https://*", "https://user@proxy.invalid",
    "https://proxy.invalid?x=1", "https://proxy.invalid#x", "https://proxy.invalid:abc",
    "https://proxy.invalid/\n", "https://proxy.invalid\\other", "javascript:void(0)", None,
    "https://.", "https://proxy..invalid", "https://-proxy.invalid",
    "https://proxy.invalid:0", "https://proxy.invalid:65536", "https://proxy.invalid:443/path",
    "HTTPS://user@proxy.invalid:443/", "https://proxy.invalid:443/?s=1", "https://pröxy.invalid"
])
def test_bad_proxy(rt, value):
    with pytest.raises(ValueError):
        rt.proxy_origin(value)


@pytest.mark.parametrize(("proxy", "origin"), [
    ("https://Private.INVALID:443/", "https://private.invalid"),
    ("https://PRIVATE.invalid/", "https://private.invalid"),
    ("HTTPS://PrIvAtE.invalid:8443/", "https://private.invalid:8443"),
    ("https://private.invalid:80", "https://private.invalid:80"),
    ("https://private.invalid:65535/", "https://private.invalid:65535"),
])
def test_one_proxy_exact_origin_and_reuse(rt, monkeypatch, tmp_path, proxy, origin):
    resolve = Mock(return_value=proxy)
    server = rt.Server()
    proc = Mock()
    proc.poll.return_value = None
    spawn = Mock(return_value=proc)
    monkeypatch.setattr(rt.subprocess, "Popen", spawn)
    monkeypatch.setattr(server, "_wait", Mock())
    monkeypatch.setattr(server, "_check_port", Mock())
    send = Mock()
    monkeypatch.setattr(server, "_send_config", send)
    for _ in range(2):
        assert server.start(tmp_path, tmp_path, resolve, cpu=False, **PARAMS) == proxy
    resolve.assert_called_once_with(
        "google.colab.kernel.accessAllowed ? google.colab.kernel.proxyPort(8188, {cache: false}) : null")
    spawn.assert_called_once()
    cmd = spawn.call_args.args[0]
    assert cmd[cmd.index("--listen") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--enable-cors-header") + 1] == origin
    assert cmd[cmd.index("--models-directory") + 1] == str(tmp_path / "models")
    assert "--disable-all-custom-nodes" in cmd and "--offline" in cmd
    assert "--disable-assets" in cmd
    assert cmd[cmd.index("--whitelist-custom-nodes") + 1:][:2] == ["atelier_models", "--disable-auto-launch"]
    assert cmd.count("--whitelist-custom-nodes") == 1
    assert json.loads(send.call_args.args[1]) == dict(
        selection=[], drive_dir=None, save_to_drive=False, token=None, origin=origin)
    assert "--enable-manager" not in cmd and "--cpu" not in cmd
    server.stop()
    server.stop()
    proc.terminate.assert_called_once()
    proc.kill.assert_not_called()


@pytest.mark.parametrize("reply", [None, "https://*", "https://proxy.invalid/?private=1"])
def test_refused_or_invalid_proxy_never_launches(rt, monkeypatch, tmp_path, reply):
    server = rt.Server(port=9001)
    monkeypatch.setattr(server, "_check_port", Mock())
    spawn = Mock()
    monkeypatch.setattr(rt.subprocess, "Popen", spawn)
    resolve = Mock(return_value=reply)
    with pytest.raises(ValueError, match="^Invalid Colab proxy address[.]$"):
        server.start(tmp_path, tmp_path, resolve, cpu=True, **PARAMS)
    resolve.assert_called_once_with(
        "google.colab.kernel.accessAllowed ? google.colab.kernel.proxyPort(9001, {cache: false}) : null")
    assert server.proxy is None and not server.running()
    spawn.assert_not_called()


def test_window_resolves_separately_and_preserves_exact_origin(rt):
    server = rt.Server(port=9001)
    server.process = Mock()
    server.process.poll.return_value = None
    server.proxy = "https://Private.invalid:8443/"
    resolve = Mock(return_value="https://private.invalid:8443")
    assert server.window_url(resolve) == "https://private.invalid:8443/"
    resolve.assert_called_once_with(
        "google.colab.kernel.accessAllowed ? google.colab.kernel.proxyPort(9001) : null")
    for reply in (None, "https://private.invalid", "https://private.invalid:8443/path",
                  "https://other.invalid:8443/"):
        with pytest.raises((ValueError, rt.LaunchError)):
            server.window_url(lambda _: reply)
    assert server.proxy == "https://Private.invalid:8443/"


@pytest.mark.parametrize(("proxy", "exit_code"), [
    (None, None), ("http://private.invalid/", None), ("https://private.invalid/", 1)
])
def test_window_needs_a_live_server_with_a_valid_proxy(rt, proxy, exit_code):
    server = rt.Server()
    server.proxy = proxy
    server.process = Mock()
    server.process.poll.return_value = exit_code
    resolve = Mock()
    with pytest.raises((ValueError, rt.LaunchError)):
        server.window_url(resolve)
    resolve.assert_not_called()


def test_window_refuses_if_server_exits_during_resolution(rt):
    server = rt.Server()
    server.proxy = "https://private.invalid/"
    server.process = Mock()
    server.process.poll.side_effect = [None, 1]
    with pytest.raises(rt.LaunchError):
        server.window_url(lambda _: server.proxy)


def test_occupied_port_is_not_ours(rt, tmp_path):
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        server = rt.Server(other.getsockname()[1])
        with pytest.raises(RuntimeError, match="port"):
            server.start(tmp_path, tmp_path, None, cpu=True, **PARAMS)
        server.stop()
        assert other.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)


def test_timeout_stops_only_started_process(rt, monkeypatch, tmp_path):
    proc = Mock()
    proc.poll.return_value = None
    proc.wait.side_effect = [subprocess.TimeoutExpired("server", 5), 0]
    spawn = Mock(return_value=proc)
    monkeypatch.setattr(rt.subprocess, "Popen", spawn)
    server = rt.Server()
    monkeypatch.setattr(server, "_check_port", Mock())
    with pytest.raises(TimeoutError):
        server.start(tmp_path, tmp_path, None, cpu=True, **PARAMS, timeout=0)
    args = spawn.call_args.args[0]
    assert "--cpu" in args and "--enable-cors-header" not in args
    proc.terminate.assert_called_once()
    proc.kill.assert_called_once()
    assert not server.running()


def test_torch_guard_and_pin(rt, tmp_path, monkeypatch):
    assert rt.COMFY_REF == "a75193d3fb7218b5bc53d8be6f2542a6cbcc5def"
    initial = {"torch": "1.1", "torchvision": "1.2", "torchaudio": "1.3"}
    monkeypatch.setattr(rt, "torch_versions", Mock(side_effect=[initial, dict(initial, torch="2")]))
    app = tmp_path / "application"
    app.mkdir()
    monkeypatch.setattr(rt, "checkout", Mock(return_value=app))
    run = Mock()
    monkeypatch.setattr(rt.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="PyTorch"):
        rt.install(tmp_path)
    cmd = run.call_args.args[0]
    assert cmd[1:4] == ["-m", "pip", "install"]
    constraints = Path(cmd[cmd.index("-c") + 1]).read_text().splitlines()
    assert constraints == [f"{k}=={v}" for k, v in initial.items()]
    assert Path(cmd[cmd.index("-r") + 1]) == app / "requirements.txt"


def test_checkout_once_and_refuse_changed_source(rt, tmp_path, monkeypatch):
    head = rt.COMFY_REF
    status = ""

    def command(args, **kw):
        assert kw["check"] and kw["timeout"] > 0
        if "checkout" in args:
            target = kw["cwd"]
            (target / ".git").mkdir()
            (target / "main.py").touch()
            (target / "requirements.txt").touch()
        return Mock(stdout=head if "rev-parse" in args else status)

    run = Mock(side_effect=command)
    monkeypatch.setattr(rt.subprocess, "run", run)
    for _ in range(2):
        assert rt.checkout(tmp_path) == tmp_path / "application"
    commands = [call.args[0] for call in run.call_args_list]
    assert commands.count(["git", "fetch", "--depth=1", rt.COMFY_URL, head]) == 1
    assert commands.count(["git", "checkout", "--detach", head]) == 1
    assert sum("rev-parse" in cmd for cmd in commands) == 2
    assert sum("status" in cmd for cmd in commands) == 2
    status = " M main.py"
    with pytest.raises(rt.LaunchError, match="ComfyUI source"):
        rt.checkout(tmp_path)
    status = ""
    head = "b" * 40
    with pytest.raises(RuntimeError, match="ComfyUI source"):
        rt.checkout(tmp_path)


@pytest.mark.parametrize("missing", [".git", "main.py", "requirements.txt"])
def test_checkout_rejects_incomplete_source_even_with_matching_head(rt, tmp_path, monkeypatch, missing):
    app = tmp_path / "application"
    app.mkdir()
    for name in (".git", "main.py", "requirements.txt"):
        if name == missing:
            continue
        if name == ".git":
            (app / name).mkdir()
        else:
            (app / name).touch()

    # Git may report a parent repository for an incomplete directory.
    def command(args, **kw):
        return Mock(stdout=rt.COMFY_REF if "rev-parse" in args else "")

    monkeypatch.setattr(rt.subprocess, "run", command)
    with pytest.raises(rt.LaunchError, match="ComfyUI source"):
        rt.checkout(tmp_path)


def test_failed_checkout_does_not_publish_a_broken_directory(rt, tmp_path, monkeypatch):
    def command(args, **kw):
        if "checkout" in args:
            raise subprocess.CalledProcessError(1, args)
        return Mock(stdout="")

    monkeypatch.setattr(rt.subprocess, "run", command)
    with pytest.raises(subprocess.CalledProcessError):
        rt.checkout(tmp_path)
    assert not list(tmp_path.iterdir())


def test_wrong_server_cannot_satisfy_readiness(rt, monkeypatch, tmp_path):
    from unittest.mock import MagicMock

    process = Mock()
    process.poll.return_value = None
    process.args = ["python", "-B", "main.py", "--cpu"]
    response = MagicMock()
    response.__enter__.return_value = response
    response.status = 200
    response.read.return_value = b'{"system":{"comfyui_version":"0.49.3","argv":["other"]},"devices":[{}]}'
    connection = Mock()
    connection.getresponse.return_value = response
    monkeypatch.setattr(rt.http.client, "HTTPConnection", Mock(return_value=connection))
    monkeypatch.setattr(rt.subprocess, "Popen", Mock(return_value=process))
    server = rt.Server()
    monkeypatch.setattr(server, "_check_port", Mock())
    monkeypatch.setattr(server, "_send_config", Mock())
    with pytest.raises(RuntimeError, match="unexpected"):
        server.start(tmp_path, tmp_path, None, cpu=True, **PARAMS, timeout=1)
    process.terminate.assert_called_once()


def test_early_exit(rt, tmp_path, monkeypatch):
    process = Mock()
    process.poll.return_value = 1
    monkeypatch.setattr(rt.subprocess, "Popen", Mock(return_value=process))
    server = rt.Server()
    monkeypatch.setattr(server, "_check_port", Mock())
    with pytest.raises(RuntimeError, match="exited"):
        server.start(tmp_path, tmp_path, None, cpu=True, **PARAMS)
    process.terminate.assert_not_called()
    assert server.process is None


def test_extension_deployment_is_exact_and_reusable(rt, tmp_path):
    rt.install_extension(tmp_path, FILES)
    folder = tmp_path / "custom_nodes/atelier_models"
    before = {name: (folder / name).stat().st_ino for name in FILES}
    rt.install_extension(tmp_path, FILES)
    assert {name: (folder / name).stat().st_ino for name in FILES} == before
    assert {p.relative_to(folder).as_posix(): p.read_text()
            for p in folder.rglob("*") if p.is_file()} == FILES


@pytest.mark.parametrize("target", [
    "custom_nodes", "custom_nodes/atelier_models", "custom_nodes/atelier_models/web",
    "custom_nodes/atelier_models/web/models.js", "custom_nodes/atelier_models/models.py",
    "custom_nodes/atelier_models/__init__.py",
])
def test_extension_refuses_links_including_parents(rt, tmp_path, target):
    root = tmp_path / "root"
    root.mkdir()
    rt.install_extension(root, FILES)
    path = root / target
    safe = tmp_path / "intact"
    path.rename(safe)
    path.symlink_to(safe)
    with pytest.raises(rt.LaunchError):
        rt.install_extension(root, FILES)
    assert path.is_symlink() and safe.exists()


@pytest.mark.parametrize("name", [
    "prestartup_script.py", "__init__.py", "web/other.js", "__pycache__", "models.py", "web/models.js",
])
def test_extension_preserves_foreign_content_and_never_starts(rt, tmp_path, name, monkeypatch):
    rt.install_extension(tmp_path, FILES)
    foreign = tmp_path / "custom_nodes/atelier_models" / name
    foreign.write_text("existing content")
    server = rt.Server()
    monkeypatch.setattr(server, "_check_port", Mock())
    spawn = Mock()
    monkeypatch.setattr(rt.subprocess, "Popen", spawn)
    with pytest.raises(rt.LaunchError):
        server.start(tmp_path, tmp_path, None, cpu=True, **PARAMS)
    spawn.assert_not_called()
    assert foreign.read_text() == "existing content"


def test_extension_rejects_unexpected_paths_and_hardlinks(rt, tmp_path):
    with pytest.raises(rt.LaunchError):
        rt.install_extension(tmp_path, {**FILES, "../other": "unexpected"})
    assert not list(tmp_path.iterdir())
    rt.install_extension(tmp_path, FILES)
    os.link(tmp_path / "custom_nodes/atelier_models/models.py", tmp_path / "other")
    with pytest.raises(rt.LaunchError):
        rt.install_extension(tmp_path, FILES)


def test_no_extra_custom_paths_from_checkout(rt, tmp_path, monkeypatch):
    (tmp_path / "extra_model_paths.yaml").touch()
    spawn = Mock()
    monkeypatch.setattr(rt.subprocess, "Popen", spawn)
    server = rt.Server()
    monkeypatch.setattr(server, "_check_port", Mock())
    with pytest.raises(rt.LaunchError):
        server.start(tmp_path, tmp_path, None, cpu=True, **PARAMS)
    spawn.assert_not_called()


@pytest.fixture
def sentinel(caplog):
    caplog.set_level("DEBUG")
    return secrets.token_hex(10)


def assert_no_leak(sentinel, tmp_path, capsys, caplog):
    assert sentinel not in str(capsys.readouterr())
    assert sentinel not in caplog.text
    assert not any(sentinel.encode() in p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())


def test_large_anonymous_config_reaches_child_only_by_pipe(
    rt, tmp_path, monkeypatch, capsys, caplog, sentinel
):
    import threading

    server = rt.Server()
    monkeypatch.setattr(server, "_wait", Mock())
    monkeypatch.setattr(server, "_check_port", Mock())
    monkeypatch.setenv("UNEXPECTED", sentinel)
    monkeypatch.setenv("HF_TOKEN", sentinel)
    proc = Mock()
    proc.poll.return_value = None
    data = []
    readers = []

    def read_config(fd):
        with os.fdopen(fd, "rb") as stream:
            data.append(stream.read())

    def spawn(args, **kw):
        (fd,) = kw["pass_fds"]
        assert kw["env"]["ATELIER_CONFIG_FD"] == str(fd)
        assert not {"HF_TOKEN", "UNEXPECTED", "PYTHONPATH"} & kw["env"].keys()
        assert sentinel not in repr((args, kw))
        assert "optional-cache" not in repr((args, kw))
        assert kw["stdout"] == kw["stderr"] == kw["stdin"] == subprocess.DEVNULL
        reader = threading.Thread(target=read_config, args=(os.dup(fd),))
        reader.start()
        readers.append(reader)
        return proc

    monkeypatch.setattr(rt.subprocess, "Popen", spawn)
    selection = [dict(type="checkpoints", file=f"{i}.safetensors", repo="test/example",
                      revision="main") for i in range(3000)]
    drive = tmp_path / "optional-cache"
    try:
        server.start(tmp_path, tmp_path, None, cpu=True, extension_files=FILES, selection=selection,
                     drive_dir=drive, save_to_drive=True, token=sentinel, timeout=5)
        readers[0].join(timeout=2)
        assert len(data[0]) > 65536
        assert json.loads(data[0]) == dict(selection=selection, token=sentinel,
                                           drive_dir=str(drive), save_to_drive=True, origin=None)
        assert sentinel not in repr(vars(server))
    finally:
        server.stop()
    assert_no_leak(sentinel, tmp_path, capsys, caplog)


def test_oversized_config_never_spawns(rt, tmp_path, monkeypatch, capsys, caplog, sentinel):
    server = rt.Server()
    monkeypatch.setattr(server, "_check_port", Mock())
    spawn = Mock()
    monkeypatch.setattr(rt.subprocess, "Popen", spawn)
    # The limit counts UTF-8 bytes, including multibyte characters.
    payload = sentinel + "é" * 524288
    assert len(payload) < 1024**2 < len(payload.encode())
    with pytest.raises(rt.LaunchError, match="1 MiB") as error:
        server.start(tmp_path, tmp_path, None, cpu=True, token=payload, **PARAMS)
    spawn.assert_not_called()
    assert sentinel not in str(error.value) and "éé" not in str(error.value)
    assert_no_leak(sentinel, tmp_path, capsys, caplog)


@pytest.mark.parametrize("mode", ["refused", "closed", "blocked"])
def test_failed_spawn_or_unread_pipe_is_bounded_and_closed(
    rt, tmp_path, monkeypatch, mode, capsys, caplog, sentinel
):
    server = rt.Server()
    monkeypatch.setattr(server, "_check_port", Mock())
    proc = Mock()
    proc.poll.return_value = None
    pipe = os.pipe()
    monkeypatch.setattr(rt.os, "pipe", lambda: pipe)
    held = os.dup(pipe[0]) if mode == "blocked" else None
    spawn = Mock(return_value=proc, side_effect=OSError() if mode == "refused" else None)
    monkeypatch.setattr(rt.subprocess, "Popen", spawn)
    start = time.monotonic()
    try:
        with pytest.raises((rt.LaunchError, TimeoutError, OSError)) as error:
            server.start(tmp_path, tmp_path, None, cpu=True, timeout=0.1,
                         token=sentinel * 20000, **PARAMS)
        assert sentinel not in str(error.value)
        assert sentinel not in repr(spawn.call_args)
        assert sentinel not in repr(vars(server))
        assert_no_leak(sentinel, tmp_path, capsys, caplog)
        assert time.monotonic() - start < 3
        assert not server.running()
        assert proc.terminate.call_count == int(mode != "refused")
        for fd in pipe:
            with pytest.raises(OSError):
                os.fstat(fd)
    finally:
        if held is not None:
            os.close(held)


@pytest.mark.parametrize("status", ["idle", "running", "done", "error", "unknown", None, 404])
def test_readiness_requires_extension_state(rt, monkeypatch, status):
    from unittest.mock import MagicMock

    server = rt.Server()
    server.process = Mock(args=["python", "-B", "main.py"])
    server.process.poll.return_value = None
    paths = []

    def request(method, path, **kwargs):
        assert method == "GET"
        paths.append(path)

    def answer():
        response = MagicMock()
        response.__enter__.return_value = response
        response.status = 200
        if paths[-1] == "/system_stats":
            value = {"system": {"comfyui_version": "0.49.3", "argv": ["main.py"]}, "devices": [{}]}
        else:
            assert paths[-1] == "/atelier/models/state"
            response.status = 404 if status == 404 else 200
            value = {"status": status} if status is not None else []
        response.read.return_value = json.dumps(value).encode()
        return response

    connection = Mock()
    connection.request.side_effect = request
    connection.getresponse.side_effect = answer
    monkeypatch.setattr(rt.http.client, "HTTPConnection", Mock(return_value=connection))
    if status in ("idle", "running", "done", "error"):
        server._wait(1)
    else:
        with pytest.raises((rt.LaunchError, TimeoutError)):
            server._wait(0.1)
    assert paths[:2] == ["/system_stats", "/atelier/models/state"]
