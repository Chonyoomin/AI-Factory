import json
import shutil
import subprocess
from pathlib import Path

import pytest

from factory.cli import main
from factory.persistence import Store


def init_repo(path):
    path.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(path)], check=True, capture_output=True)


@pytest.fixture
def layout(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[2]
    development = tmp_path / "Development"
    factory = development / "ai-software-factory"
    factory.mkdir(parents=True)
    config_files = ("AGENTS.md", "MODELS.md", "ROUTER.md", "SKILLS.md", "EVALUATION.md")
    for name in config_files:
        shutil.copyfile(source / name, factory / name)
    (factory / "configs").mkdir()
    shutil.copyfile(source / "configs" / "security.yaml", factory / "configs" / "security.yaml")
    (factory / "src").mkdir()
    (factory / "src" / "factory-owned.txt").write_text("factory", encoding="utf-8")
    state = tmp_path / "operator-state"
    repositories = development / "Projects"
    repositories.mkdir()
    outside = tmp_path / "outside"
    init_repo(outside)
    monkeypatch.chdir(outside)
    return factory, state, repositories, outside


def invoke(factory, state, *args):
    try:
        return main(["--config-root", str(factory), "--state", str(state), *args])
    except SystemExit as exc:
        return exc.code


def test_named_projects_use_their_own_repositories(layout, capsys):
    factory, state, repositories, _ = layout
    original = {path: path.read_bytes() for path in factory.rglob("*") if path.is_file()}
    selections = (('alpha', 'Project-A'), ('bravo', 'Project-B'), ('charlie', 'Project-C'))
    for identifier, folder in selections:
        project = repositories / folder
        init_repo(project)
        action = "create" if identifier == "bravo" else "register"
        extra = ["--prompt", "Create a local greeting"] if action == "create" else []
        assert invoke(factory, state, "project", action, identifier, "--project-folder", folder, *extra) == 0
        output = json.loads(capsys.readouterr().out)
        assert Path(output["workspace"]) == project.resolve()
        assert Store(state).get(identifier).workspace == str(project.resolve())
        assert {path.name for path in project.iterdir()} == {".git"}
    assert {path: path.read_bytes() for path in factory.rglob("*") if path.is_file()} == original


def test_named_projects_reject_invalid_and_escaping_paths(layout):
    factory, state, repositories, outside = layout
    for index, name in enumerate(("..", "../outside", str(outside), "nested/child", "nested\\child", "Missing", "NUL")):
        assert invoke(factory, state, "project", "register", f"invalid-{index}", "--project-folder", name) == 1
    assert list(repositories.iterdir()) == []
    assert {path.name for path in outside.iterdir()} == {".git"}


def test_named_projects_reject_linked_projects_and_roots(layout):
    factory, state, repositories, outside = layout
    try:
        (repositories / "Linked").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks unavailable on this host")
    assert invoke(factory, state, "project", "register", "linked", "--project-folder", "Linked") == 1
    (repositories / "Linked").unlink()
    repositories.rmdir()
    init_repo(outside / "Project-A")
    repositories.symlink_to(outside, target_is_directory=True)
    assert invoke(factory, state, "project", "register", "linked-root", "--project-folder", "Project-A") == 1
    assert {path.name for path in (outside / "Project-A").iterdir()} == {".git"}


def test_explicit_workspace_registration_and_startup_still_work(layout):
    factory, state, _, outside = layout
    assert invoke(factory, state, "init") == 0
    assert invoke(factory, state, "project", "register", "explicit", "--workspace", str(outside)) == 0
    assert Store(state).get("explicit").workspace == str(outside.resolve())
