"""The builder assembles text. Only startup tests execute the cell."""

import ast
import json
import os
from pathlib import Path
import re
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
    for directory in ("colab", "workflows", "presets"):
        shutil.copytree(ROOT / directory, tmp_path / directory)
    (tmp_path / "models.json").write_bytes(b"[]\n")
    return tmp_path


@pytest.mark.skipif(not shutil.which("git"), reason="Git is required to exercise checkout")
@pytest.mark.parametrize("autocrlf", ["true", "false"])
def test_checkout_preserves_notebook_and_inputs(project, autocrlf):
    # Create an isolated repository even when running from a source archive.
    build(project)
    assert (project / PUBLIC).read_bytes() == (ROOT / PUBLIC).read_bytes()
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
    for folder in ("colab", "workflows", "presets"):
        for path in (checkout / folder).rglob("*"):
            if path.suffix in {".py", ".js", ".md", ".json"}:
                assert b"\r" not in path.read_bytes(), path


def test_tracked_copy_and_existing_personalization(tmp_path):
    # Reproduce a distribution from tracked worktree files, excluding any private pair.
    if (ROOT / ".git").exists():
        names = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT, timeout=15)
        paths = [ROOT / os.fsdecode(name) for name in names.split(b"\0") if name]
    else:
        paths = [ROOT / PUBLIC, ROOT / "models.json", *(ROOT / "colab").rglob("*"),
                 *(ROOT / "workflows").rglob("*"), *(ROOT / "presets").rglob("*")]
    for path in paths:
        if path.is_file():
            dest = tmp_path / path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
    build(tmp_path, "--check")
    manifest = tmp_path / "models.json"
    manifest.write_bytes(SELECTION)
    build(tmp_path, "--local")
    build(tmp_path, "--check")
    previous = [(tmp_path / name).read_bytes() for name in (BACKUP, PERSONAL)]
    assert previous[0] == SELECTION
    for data in (previous[1], (tmp_path / PUBLIC).read_bytes()):
        check_payload(tmp_path, nbformat.reads(data.decode(), as_version=4).cells[-1].source)
    other = SELECTION.replace(b"choice", b"second")
    manifest.write_bytes(other)
    for args in (["--check"], ["--local"]):
        build(tmp_path, *args, success=False)
        assert manifest.read_bytes() == other
        assert [(tmp_path / name).read_bytes() for name in (BACKUP, PERSONAL)] == previous


def check_payload(project, source):
    assignments = {node.targets[0].id: node.value for node in ast.parse(source).body
                   if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    files = ast.literal_eval(assignments["EXTENSION_FILES"])
    script = files["web/models.js"]
    encoded, = re.findall(r"^const presets = JSON.parse\((.*)\);$", script, re.M)
    choices = json.loads(json.loads(encoded))
    expected = {p.stem: json.loads(p.read_bytes()) for p in (project / "presets").glob("*/*.json")}
    assert len(choices) == len(expected) == 9
    assert {p["id"]: p for p in choices} == expected
    for index, first in enumerate(("create-sdxl", "edit-flux2-klein-4b", "video-wan-2-2-5b")):
        assert choices[index * 3]["id"] == first
    data = json.dumps(choices, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    original = (project / "colab/extension/web/models.js").read_text()
    assert files == {
        "__init__.py": (project / "colab/extension/__init__.py").read_text(),
        "web/models.js": original.replace('const presets = JSON.parse("[]");',
                                          f"const presets = JSON.parse({json.dumps(data)});"),
        "models.py": (project / "colab/models.py").read_text(),
    }
    assert (project / "colab/tunnel.py").read_text().strip() in source
    assert set(ast.literal_eval(assignments["WORKFLOWS"])) == {"text-to-image.json", "image-to-image.json"}


def test_guides_and_public_links():
    base = "https://github.com/omnitouy/comfyui-colab-workshop"
    colab = "https://colab.research.google.com/github/omnitouy/comfyui-colab-workshop/blob/main/ComfyUI.ipynb"
    readme = (ROOT / "README.md").read_text()
    assert readme.index("Before you start") < readme.index(colab) < readme.index("## Keep an AI assistant")
    assert "git clone " + base + ".git" in readme
    assert "https://raw.githubusercontent.com/omnitouy/comfyui-colab-workshop/main/ComfyUI.ipynb" in readme
    before = readme.split("## Keep an AI assistant")[0]
    assert "**Settings → Subscription**" in before and "Free trials don’t qualify" in before
    steps = readme.split("## Your first image")[1]
    assert "close the sidebar" in steps and "`.` for **Fit View**" in steps
    for path in ("README.md", "README-AGENTS.md", "GUIDE.md", "colab/guide.md"):
        source = (ROOT / path).read_text()
        start = source[:1550]
        for cue in ("Before you start", "Google AI", "positive compute unit balance", "GPU",
                    "6.5 GiB", "VRAM", "computer", "Drive", "split screen"):
            assert cue in start, (path, cue)
        assert "Try opening in a new tab" not in source
        if path != "README.md":
            for cue in ("Enable protected Cloudflare tab", "Stop external access", "File → Export",
                        "File → Open", "/blob/", "/resolve/", "?download=true"):
                assert cue in source, (path, cue)
    for path in ("AGENTS.md", "README.md", "README-AGENTS.md", "GUIDE.md", "DEPENDENCIES.md"):
        for link in re.findall(r"\]\(([^)]+)\)", (ROOT / path).read_text()):
            if link.startswith("https://"):
                continue
            name, _, anchor = link.partition("#")
            target = ROOT / (name or path)
            assert target.exists(), (path, link)
            if anchor:
                headings = re.findall(r"^#+ (.+)$", target.read_text(), re.M)
                assert anchor in {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}, link


def test_first_cell_leads_with_the_run_button():
    # The notebook copy alone must be enough to find the button and start.
    guide = (ROOT / "colab/guide.md").read_text()
    intro = guide.split("\n## ", 1)[0]
    assert "scroll to the code cell below and click ▶ beside **Show workshop controls**" in intro
    assert len(guide.split()) < 600  # Keep the cell short and send details to the guide.
    assert "https://github.com/omnitouy/comfyui-colab-workshop/blob/main/GUIDE.md)" in guide
    for cue in ("Free trials don’t qualify", "split screen", "Never share", "Cloudflare codes",
                "private data", "unredacted logs", "Resume installation", "Save Image",
                "## Troubleshooting"):
        assert cue in guide, cue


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
    for name in ("runtime.py", "tunnel.py", "panel.py"):
        assert (project / "colab" / name).read_text().strip() in code[0].source
    check_payload(project, code[0].source)
    assert "SELECTION = []" in code[0].source
    guide = document.cells[0].source
    assert guide == (project / "colab/guide.md").read_text()
    for term in ("Settings → Subscription", "compute units", "Start ComfyUI",
                 "Get Started with a Template", "downward arrow", "Atelier Models", "Direct Hugging Face link",
                 "Install all files", "Open workflow", "Create image", "Edit image", "Make video",
                 "checkpoints", "all-in-one checkpoint", "Resume tracking", "Refresh lists",
                 "Workflows", "Fit View", "period key (`.`)", "zoom in",
                 "Stop ComfyUI", "Disconnect and delete runtime"):
        assert term in guide
    assert "https://research.google.com/colaboratory/faq.html#disallowed-activities" in data.decode()
    assert all(term not in data.lower() for term in [
        b"ngrok", b"0.0.0.0", b"share=true", b"--enable-manager", b"/home/"])
    (project / PUBLIC).write_bytes(data + b"\n")
    build(project, "--check", success=False)


def test_external_tab_is_opt_in_pinned_and_inert_at_startup(monkeypatch, tmp_path):
    import atexit
    import http.client
    import IPython.display
    import socket
    import urllib.request
    from colab import build_notebook as builder

    data = builder.assemble([], builder.extension_files())
    code = "".join(json.loads(data)["cells"][-1]["source"])
    module = (ROOT / "colab/tunnel.py").read_text(encoding="utf-8").strip()
    # Only the gated module names the binary, pinned to the verified release.
    assert module in code and "cloudflared" not in code.replace(module, "").lower()
    assert '"758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2"' in module
    assert all(term not in data.lower() for term in [
        b"ngrok", b"0.0.0.0", b"share=true", b"--enable-manager", b"/home/"])
    # One way in: the handler of its own button.
    tree = ast.parse(code)
    callers = [function.name for function in ast.walk(tree) if isinstance(function, ast.FunctionDef)
               for node in ast.walk(function) if isinstance(node, ast.Call)
               and getattr(node.func, "id", None) == "open_external_access"]
    assert callers == ["enable_external"]
    assert [ast.unparse(node) for node in ast.walk(tree) if isinstance(node, ast.Call)
            and "self.enable_external" in map(ast.unparse, node.args)] == [
        "button('Enable protected Cloudflare tab', self.enable_external, 'warning')"]

    # Running the cell starts no process, download, connection or listening socket.
    forbidden = Mock(side_effect=AssertionError("nothing may start"))
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    monkeypatch.setattr(http.client, "HTTPSConnection", forbidden)
    monkeypatch.setattr(socket.socket, "listen", forbidden)
    monkeypatch.setattr(shutil, "which", lambda _: None)
    monkeypatch.setattr(IPython.display, "display", Mock())
    monkeypatch.setattr(atexit, "register", Mock())
    monkeypatch.chdir(tmp_path)
    ns = {}
    exec(code, ns)
    assert ns["atelier"].server.external is None and not list(tmp_path.iterdir())
    forbidden.assert_not_called()


def test_build_does_not_run_cell(project):
    with (project / "colab/panel.py").open("a") as out:
        out.write("\nraise AssertionError('do not run')\n")
    build(project)
    assert "do not run" in (project / PUBLIC).read_text()


def test_extension_is_only_text_in_the_kernel(project, monkeypatch):
    import IPython.display

    for filename in ("extension/__init__.py", "extension/web/models.js", "models.py"):
        with (project / "colab" / filename).open("a") as out:
            if filename == "models.py":
                # The local builder imports this module to validate the nine presets.
                out.write("\nimport os\nif os.getenv('ATELIER_TEST_KERNEL'):\n"
                          "    raise AssertionError('do not import')\n")
                continue
            out.write("\nraise AssertionError('do not import')\n")
    build(project)
    build(project, "--check")
    monkeypatch.setenv("ATELIER_TEST_KERNEL", "1")
    monkeypatch.syspath_prepend(str(project / "colab"))
    monkeypatch.setattr(shutil, "which", lambda _: None)
    monkeypatch.setattr(IPython.display, "display", Mock())
    ns = {"__name__": "__main__"}
    exec(nbformat.read(project / PUBLIC, as_version=4).cells[-1].source, ns)
    assert all("do not import" in text for text in ns["EXTENSION_FILES"].values())
    assert {"list_catalog", "download_model", "validate_models"}.isdisjoint(ns)


@pytest.mark.parametrize("filename", ["models.py", "extension/__init__.py", "extension/web/models.js",
                                      "runtime.py", "tunnel.py", "panel.py", "guide.md",
                                      "../presets/video/video-wan-2-2-5b.json",
                                      "../workflows/image-to-image.json"])
def test_builder_rejects_linked_payload(project, filename):
    source = project / "colab" / filename
    other = project / "copy"
    source.rename(other)
    source.symlink_to(other)
    with (project / "colab/models.py").open("a") as out:
        out.write("\nfrom pathlib import Path\nPath('imported').touch()\n")
    build(project, success=False)
    assert not (project / "imported").exists()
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


def test_linked_package_cannot_replace_the_validated_engine(project):
    package = project / "other"
    package.mkdir()
    (package / "__init__.py").write_text("from pathlib import Path\nPath('imported').touch()\n")
    (project / "colab/models").symlink_to(package, target_is_directory=True)
    build(project, success=False)
    assert not (project / "imported").exists()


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


@pytest.mark.parametrize("active", [False, True])
def test_cell_after_an_older_workshop(monkeypatch, tmp_path, active):
    import atexit
    import IPython.display
    from colab import build_notebook as builder

    monkeypatch.setattr(atexit, "register", Mock())
    monkeypatch.setattr(IPython.display, "display", Mock())
    monkeypatch.setattr(shutil, "which", lambda _: None)
    monkeypatch.setattr(subprocess, "Popen", Mock(side_effect=AssertionError("unexpected process")))
    scope = {}
    source = "".join(json.loads(builder.assemble([], builder.extension_files()))["cells"][-1]["source"])
    source = source.replace("/content/AtelierImages/ComfyUI", str(tmp_path))
    exec(source, scope)
    old = scope["atelier"]
    old.drive.value = "read"
    server = old.server
    # Earlier cells had neither a build identifier nor the external tab API.
    server.__dict__.pop("workshop_build", None)
    del server.external
    del type(server).stop_external
    if active:
        server.process = Mock()
        server.process.poll.return_value = None
        server.proxy = "https://previous.invalid/"
    exec(source, scope)
    ui = scope["atelier"]
    if active:
        assert ui is old and ui.launch_button.disabled
        assert "Save" in ui.status.value and "Stop ComfyUI" in ui.status.value
        assert "ready" not in ui.status.value
        server.process.terminate.assert_not_called()
        server.process.kill.assert_not_called()
    else:
        assert ui.server is not server and ui.server.external is None
        assert ui.drive.value == "read"
        scope["install"] = Mock(side_effect=RuntimeError())
        monkeypatch.setitem(sys.modules, "google.colab", Mock())
        ui.eligible.value = True
        ui.launch_button.click()
        scope["install"].assert_called_once()
    subprocess.Popen.assert_not_called()


def test_cell_leaves_an_unrelated_object_alone(monkeypatch):
    import IPython.display
    from colab import build_notebook as builder

    monkeypatch.setattr(IPython.display, "display", Mock())
    monkeypatch.setattr(shutil, "which", lambda _: None)
    foreign = Mock()
    foreign.running.return_value = False
    scope = {"_atelier_server": foreign}
    exec("".join(json.loads(builder.assemble([], builder.extension_files()))["cells"][-1]["source"]), scope)
    assert scope["_atelier_server"] is foreign and not foreign.method_calls
    assert "fresh" in IPython.display.display.call_args.args[0].value


def test_same_build_reconnects_but_a_different_selection_never_relabels_it(monkeypatch, tmp_path):
    import atexit
    import IPython.display
    from colab import build_notebook as builder
    from colab.models import validate_models

    monkeypatch.setattr(atexit, "register", Mock())
    monkeypatch.setattr(IPython.display, "display", Mock())
    monkeypatch.setattr(shutil, "which", lambda _: None)
    monkeypatch.setattr(subprocess, "Popen", Mock(side_effect=AssertionError("unexpected process")))
    scope = {}
    files = builder.extension_files()
    selection = validate_models(json.loads(SELECTION))

    def run(entries):
        code = "".join(json.loads(builder.assemble(entries, files))["cells"][-1]["source"])
        exec(code.replace("/content/AtelierImages/ComfyUI", str(tmp_path)), scope)
        return scope["atelier"]

    ui = run(selection)
    server = ui.server
    server.proxy = "https://local.invalid/"
    server.process = Mock()
    server.process.poll.return_value = None
    server.external = Mock(url="https://tab.invalid/", code="synthetic")
    panel = run(selection)
    assert panel is not ui and panel.server is server and panel.access.value
    assert "synthetic" in panel.external_access.value
    server.external.on_exit(server.external)
    assert not panel.external_access.value
    assert run([]) is panel and panel.selection == selection and "Save" in panel.status.value
    server.process.terminate.assert_not_called()
    server.external.stop.assert_not_called()
    subprocess.Popen.assert_not_called()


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
