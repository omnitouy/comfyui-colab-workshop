"""The builder assembles text. Only startup tests execute the cell."""

import ast
import json
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
from unittest.mock import Mock

import nbformat
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = "colab/build_notebook.py"
PUBLIC = "ComfyUI.ipynb"
PERSONAL = "ComfyUI.local.ipynb"
BACKUP = "models.local.json"
SELECTION = (b'[\r\n  {"type":"checkpoint", "repo":"test/example",'
             b' "file":"choice.safetensors"}\r\n]\r\n')


def build(root, *args, success=True):
    assert (root / SCRIPT).is_file(), "Missing builder"
    result = subprocess.run([sys.executable, "-B", SCRIPT, *args], cwd=root,
                            capture_output=True, text=True, timeout=15)
    assert (result.returncode == 0) == success, result.stderr
    return result


@pytest.fixture
def project(tmp_path):
    for directory in ("colab", "workflows"):
        shutil.copytree(ROOT / directory, tmp_path / directory)
    (tmp_path / "models.json").write_bytes(b"[]\n")
    return tmp_path


@pytest.mark.skipif(not shutil.which("git"), reason="Git is required to exercise checkout")
@pytest.mark.parametrize("autocrlf", ["true", "false"])
def test_checkout_preserves_notebook_and_inputs(project, autocrlf):
    import os

    # Create an isolated repository even when running from a source archive.
    build(project)
    attributes = ROOT / ".gitattributes"
    if attributes.exists():
        shutil.copy(attributes, project)
    env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT") if key in os.environ}
    env.update(HOME=str(project), GIT_CONFIG_NOSYSTEM="1", GIT_ATTR_NOSYSTEM="1")

    def git(*args):
        subprocess.run(["git", "-c", f"core.autocrlf={autocrlf}", *args], cwd=project,
                       env=env, check=True, capture_output=True, timeout=15)

    git("init", "-q")
    git("add", ".")
    git("checkout-index", "--all", "--prefix=checkout/")
    checkout = project / "checkout"
    build(checkout, "--check")
    for folder in ("colab", "workflows"):
        for path in (checkout / folder).rglob("*"):
            if path.suffix in {".py", ".js", ".md", ".json"}:
                assert b"\r" not in path.read_bytes(), path


def test_reproducible_public_notebook(project):
    build(project)
    data = (project / PUBLIC).read_bytes()
    build(project)
    assert (project / PUBLIC).read_bytes() == data == (ROOT / PUBLIC).read_bytes()
    build(project, "--check")
    document = nbformat.reads(data.decode(), as_version=4)
    nbformat.validate(document)
    assert "widgets" not in document.metadata
    code = [cell for cell in document.cells if cell.cell_type == "code"]
    assert len(code) == 1
    assert code[0].outputs == [] and code[0].execution_count is None
    # Measuring memory must not create a CUDA context in the kernel.
    for node in ast.walk(ast.parse(code[0].source)):
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "torch" for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "torch"
    for name in ("runtime.py", "panel.py"):
        assert (project / "colab" / name).read_text().strip() in code[0].source
    assignments = {node.targets[0].id: node.value for node in ast.parse(code[0].source).body
                   if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    assert ast.literal_eval(assignments["EXTENSION_FILES"]) == {
        "__init__.py": (project / "colab/extension/__init__.py").read_text(),
        "web/models.js": (project / "colab/extension/web/models.js").read_text(),
        "models.py": (project / "colab/models.py").read_text(),
    }
    assert "SELECTION = []" in code[0].source
    guide = document.cells[0].source
    for term in ("Settings → Subscription", "compute units", "Start ComfyUI",
                 "Get Started With A Template", "downward arrow", "Atelier Models", "Direct Hugging Face link",
                 "checkpoints", "all-in-one checkpoint", "Resume tracking", "Refresh lists",
                 "Workflows", "Fit View", "period key (`.`)", "zoom in",
                 "Stop ComfyUI", "Disconnect and delete runtime"):
        assert term in guide
    assert set(ast.literal_eval(assignments["WORKFLOWS"])) == {"text-to-image.json", "image-to-image.json"}
    assert "https://research.google.com/colaboratory/faq.html#disallowed-activities" in data.decode()
    assert all(term not in data.lower() for term in [
        b"cloudflared", b"ngrok", b"0.0.0.0", b"share=true", b"--enable-manager", b"/home/"])
    (project / PUBLIC).write_bytes(data + b"\n")
    build(project, "--check", success=False)


def test_build_does_not_run_cell(project):
    with (project / "colab/panel.py").open("a") as out:
        out.write("\nraise AssertionError('do not run')\n")
    build(project)
    assert "do not run" in (project / PUBLIC).read_text()


def test_extension_is_only_text_in_the_kernel(project, monkeypatch):
    import IPython.display

    for filename in ("extension/__init__.py", "extension/web/models.js", "models.py"):
        with (project / "colab" / filename).open("a") as out:
            out.write("\nraise AssertionError('do not import')\n")
    build(project)
    build(project, "--check")
    monkeypatch.setattr(shutil, "which", lambda _: None)
    monkeypatch.setattr(IPython.display, "display", Mock())
    ns = {}
    exec(nbformat.read(project / PUBLIC, as_version=4).cells[-1].source, ns)
    assert all("do not import" in text for text in ns["EXTENSION_FILES"].values())
    assert {"list_catalog", "download_model", "validate_models"}.isdisjoint(ns)


@pytest.mark.parametrize("filename", ["models.py", "extension/__init__.py", "extension/web/models.js"])
def test_builder_rejects_linked_payload(project, filename):
    source = project / "colab" / filename
    other = project / "copy"
    source.rename(other)
    source.symlink_to(other)
    build(project, success=False)
    assert not (project / PUBLIC).exists()


@pytest.mark.parametrize("bad", [
    "{}", "[null]", "[NaN]", "[Infinity]", "[-Infinity]", "[1,]", "[] []",
    '[{"type":"vae","type":"vae","file":"a.safetensors","repo":"a/b"}]',
    '[{"type":"vae","file":"../a.safetensors","repo":"a/b"}]',
])
def test_reject_manifest_without_touching_files(project, bad):
    manifest = project / "models.json"
    manifest.write_text(bad)
    build(project, "--local", success=False)
    assert manifest.read_text() == bad
    assert not (project / BACKUP).exists()
    assert not (project / PERSONAL).exists()
    assert not (project / PUBLIC).exists()


def test_personalization_and_restore(project):
    build(project)
    original = (project / PUBLIC).read_bytes()
    manifest = project / "models.json"
    manifest.write_bytes(SELECTION)
    build(project, success=False)
    build(project, "--check", success=False)
    result = build(project, "--local")
    assert (project / BACKUP).is_file()
    assert (project / BACKUP).read_bytes() == SELECTION
    assert BACKUP in result.stdout and PERSONAL in result.stdout
    assert manifest.read_bytes() == b"[]\n"
    assert (project / PUBLIC).read_bytes() == original
    assert b"choice.safetensors" not in original
    private = nbformat.read(project / PERSONAL, as_version=4)
    nbformat.validate(private)
    assert "choice.safetensors" in private.cells[-1].source
    assert "checkpoints" in private.cells[-1].source
    tree = ast.parse(private.cells[-1].source)
    assigned = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                    and getattr(n.targets[0], "id", None) == "SELECTION")
    assert ast.literal_eval(assigned) == [
        {"type": "checkpoints", "file": "choice.safetensors", "repo": "test/example", "revision": "main"}]
    assert PERSONAL in (ROOT / ".gitignore").read_text()
    assert BACKUP in (ROOT / ".gitignore").read_text()
    build(project, "--check")


def test_local_cell_passes_prepared_files_only_on_explicit_launch(project, monkeypatch):
    import IPython.display
    from types import SimpleNamespace

    (project / "models.json").write_bytes(SELECTION)
    build(project, "--local")
    cell = nbformat.read(project / PERSONAL, as_version=4).cells[-1]
    monkeypatch.setattr(shutil, "which", lambda _: None)
    monkeypatch.setattr(IPython.display, "display", Mock())
    sentinel = secrets.token_hex(10)
    get = Mock(return_value=sentinel)
    colab = SimpleNamespace(output=Mock(), userdata=SimpleNamespace(get=get))
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    scope = {}
    exec(cell.source, scope)
    ui = scope["atelier"]
    ui.root = project / "session"
    scope["install"] = Mock(return_value=project / "app")
    start = ui.server.start = Mock(side_effect=RuntimeError(sentinel))
    assert "choice.safetensors" not in repr(ui.view)
    ui.auth.value = True
    ui.launch_button.click()
    start.assert_not_called()
    get.assert_not_called()
    ui.eligible.value = True
    ui.launch_button.click()
    get.assert_called_once_with("HF_TOKEN")
    start.assert_called_once()
    config = start.call_args.kwargs
    assert config["token"] == sentinel
    assert config["extension_files"] == scope["EXTENSION_FILES"]
    assert config["selection"] == [{"type": "checkpoints", "file": "choice.safetensors",
                                     "repo": "test/example", "revision": "main"}]
    assert "Launch failed" in ui.status.value
    assert sentinel not in repr(ui.view) and sentinel not in cell.source
    assert "choice.safetensors" not in repr(ui.view)


@pytest.mark.parametrize("existing", [BACKUP, PERSONAL])
def test_different_private_file_blocks_both_outputs(project, existing):
    manifest = project / "models.json"
    manifest.write_bytes(SELECTION)
    # Same selection, with formatting or notes to preserve.
    content = (json.dumps(json.loads(SELECTION)).encode() if existing == BACKUP
               else b'{"cells":[{"cell_type":"markdown","source":["annotation"]}]}')
    (project / existing).write_bytes(content)
    result = build(project, "--local", success=False)
    assert "rename" in result.stderr.lower() and existing in result.stderr
    assert "choice.safetensors" not in result.stderr
    assert (project / existing).read_bytes() == content
    assert not (project / (PERSONAL if existing == BACKUP else BACKUP)).exists()
    assert manifest.read_bytes() == SELECTION


def test_identical_private_files_are_reusable_without_rewriting(project):
    manifest = project / "models.json"
    manifest.write_bytes(SELECTION)
    build(project, "--local")
    files = [project / BACKUP, project / PERSONAL]
    assert all(f.is_file() for f in files)
    before = [(f.stat().st_ino, f.stat().st_mtime_ns, f.read_bytes()) for f in files]
    manifest.write_bytes(SELECTION)
    build(project, "--local")
    assert before == [(f.stat().st_ino, f.stat().st_mtime_ns, f.read_bytes()) for f in files]
    assert manifest.read_bytes() == b"[]\n"
    build(project, "--local", success=False)
    assert manifest.read_bytes() == b"[]\n"


@pytest.fixture
def local_builder(project, monkeypatch):
    from colab import build_notebook as builder

    manifest = project / "models.json"
    manifest.write_bytes(SELECTION)
    for key, filename in (("ROOT", "."), ("MANIFEST", manifest.name), ("BACKUP", BACKUP),
                          ("PERSONAL", PERSONAL), ("PUBLIC", PUBLIC)):
        monkeypatch.setattr(builder, key, project / filename)
    monkeypatch.setattr(sys, "argv", [SCRIPT, "--local"])
    return builder


@pytest.mark.parametrize("target", [BACKUP, PERSONAL, "models.json"])
def test_failed_write_preserves_selection_and_allows_retry(project, local_builder, target, monkeypatch):
    import os

    manifest = project / "models.json"

    # Simulate a disk refusing to publish one of the three files.
    def fail_at(operation):
        def guarded(src, dest, *args, **kwargs):
            if Path(dest) == project / target:
                raise OSError("write failed")
            return operation(src, dest, *args, **kwargs)
        return guarded

    monkeypatch.setattr(os, "link", fail_at(os.link))
    monkeypatch.setattr(os, "replace", fail_at(os.replace))
    with pytest.raises(SystemExit) as error:
        local_builder.main()
    assert error.value.code != 0
    assert manifest.read_bytes() == SELECTION
    assert not list(project.glob(".atelier-*"))
    build(project, "--local")
    assert manifest.read_bytes() == b"[]\n"
    assert (project / BACKUP).read_bytes() == SELECTION
    nbformat.validate(nbformat.read(project / PERSONAL, as_version=4))


@pytest.mark.parametrize("target", [PUBLIC, BACKUP, PERSONAL, "models.json"])
@pytest.mark.parametrize("failure", ["creation", "write", "short_write", "sync"])
def test_staging_failure_preserves_inputs_and_cleans_temp(
    project, local_builder, target, failure, monkeypatch, capsys
):
    builder = local_builder
    builder.PUBLIC.write_bytes(b"existing public version")
    if target == PUBLIC:
        builder.MANIFEST.write_bytes(b"[]\n")
        monkeypatch.setattr(sys, "argv", [SCRIPT])
    initial = builder.MANIFEST.read_bytes()
    steps = [PUBLIC] if target == PUBLIC else [BACKUP, PERSONAL, "models.json"]
    create = builder.tempfile.NamedTemporaryFile
    sync = builder.os.fsync
    attempted = []

    def temporary(*args, **kwargs):
        attempted.append(steps[len(attempted)])
        if attempted[-1] != target:
            return create(*args, **kwargs)
        if failure == "creation":
            raise PermissionError("internal detail")
        out = create(*args, **kwargs)
        write = out.write

        def partial(data):
            written = write(data[:1])
            if failure == "write":
                raise OSError("internal detail")
            return written

        if failure in ("write", "short_write"):
            out.write = partial
        return out

    def sync_file(fd):
        if attempted[-1] == target and failure == "sync":
            raise OSError("internal detail")
        sync(fd)

    monkeypatch.setattr(builder.tempfile, "NamedTemporaryFile", temporary)
    monkeypatch.setattr(builder.os, "fsync", sync_file)
    with pytest.raises(SystemExit) as error:
        builder.main()
    assert error.value.code != 0 and attempted[-1] == target
    message = capsys.readouterr().err
    assert "internal detail" not in message and "choice.safetensors" not in message
    assert "models.json was preserved" in message
    assert builder.MANIFEST.read_bytes() == initial
    assert builder.PUBLIC.read_bytes() == b"existing public version"
    assert not list(project.glob(".atelier-*"))
    if target in (PUBLIC, BACKUP):
        assert not builder.BACKUP.exists()
    else:
        assert builder.BACKUP.read_bytes() == SELECTION
    if target != "models.json":
        assert not builder.PERSONAL.exists()
    else:
        nbformat.validate(nbformat.read(builder.PERSONAL, as_version=4))


@pytest.mark.parametrize("name", [BACKUP, PERSONAL, "models.json"])
def test_edit_during_assembly_is_preserved(project, local_builder, name, monkeypatch, capsys):
    import os
    link = os.link
    changed = SELECTION.replace(b"choice", b"modification")

    def concurrent_edit(src, dest):
        if dest == project / PERSONAL:
            (project / name).write_bytes(changed)
        return link(src, dest)

    monkeypatch.setattr(os, "link", concurrent_edit)
    with pytest.raises(SystemExit) as error:
        local_builder.main()
    assert error.value.code != 0
    assert (project / name).read_bytes() == changed
    message = capsys.readouterr().err
    if name == "models.json":
        assert "changed" in message
    else:
        assert "Rename" in message
        assert (project / "models.json").read_bytes() == SELECTION
    assert not list(project.glob(".atelier-*"))


@pytest.mark.parametrize("name", [BACKUP, PERSONAL])
def test_private_output_is_never_a_symlink(project, name):
    manifest = project / "models.json"
    manifest.write_bytes(SELECTION)
    (project / name).symlink_to(manifest.name)
    build(project, "--local", success=False)
    assert (project / name).is_symlink()
    assert manifest.read_bytes() == SELECTION


@pytest.mark.parametrize("package", [None, "google.colab"])
def test_run_all_neither_launches_nor_stops(monkeypatch, tmp_path, package):
    import atexit
    import IPython.display
    import http.client

    assert (ROOT / PUBLIC).is_file()
    render = Mock()
    monkeypatch.setattr(IPython.display, "display", render)
    network = Mock(side_effect=AssertionError("unexpected network access"))
    spawn = Mock(side_effect=AssertionError("unexpected process"))
    monkeypatch.setattr(http.client, "HTTPSConnection", network)
    monkeypatch.setattr(subprocess, "Popen", spawn)
    monkeypatch.setattr(shutil, "which", lambda _: None)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "torch", None)
    # The cell must work even when the kernel cannot import the project.
    monkeypatch.setitem(sys.modules, "colab", None)
    monkeypatch.setitem(sys.modules, "colab.runtime", None)
    register = Mock()
    monkeypatch.setattr(atexit, "register", register)
    ns = {} if package is None else {"__name__": "__main__", "__package__": package}
    code = nbformat.read(ROOT / PUBLIC, as_version=4).cells[-1].source
    exec(code, ns)
    server = ns["atelier"].server
    cleanup = server.stop
    server.stop = Mock()
    exec(code, ns)
    assert ns["atelier"].server is server
    assert [call.args[0] for call in register.call_args_list].count(cleanup) == 1
    assert ns["atelier"].selection == []
    assert "download_model" not in ns and "list_catalog" not in ns
    assert not server.running()
    server.stop.assert_not_called()
    network.assert_not_called()
    spawn.assert_not_called()
    assert render.call_count == 2 and not list(tmp_path.iterdir())
