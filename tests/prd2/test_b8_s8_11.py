import json
import shutil
from pathlib import Path

import pytest

from factory import config
from factory.cli import main


SOURCE = Path(__file__).resolve().parents[2]


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "factory"
    root.mkdir()
    for name in ("AGENTS.md", "MODELS.md", "ROUTER.md", "SKILLS.md", "EVALUATION.md"):
        shutil.copyfile(SOURCE / name, root / name)
    shutil.copytree(SOURCE / "configs", root / "configs")
    return root, tmp_path / "state"


def test_versioned_reload_and_last_valid_agents(checkout, capsys):
    root, state = checkout
    assert hasattr(config, "ConfigurationRegistry"), "Versioned configuration is missing"
    args = ["--config-root", str(root), "--state", str(state)]
    def invoke(*command):
        code = main([*args, *command])
        output = capsys.readouterr()
        return code, json.loads(output.out) if output.out else output.err

    assert invoke("config", "reload")[0] == 0
    first = invoke("config", "status")[1]
    assert invoke("config", "reload")[0] == 0
    assert invoke("config", "status")[1]["revision"] == first["revision"]
    agents = root / "AGENTS.md"
    original = agents.read_text(encoding="utf8")
    lines = original.splitlines(keepends=True)
    coder = next(index for index, line in enumerate(lines) if line == "  coder:\n")
    description = next(index for index in range(coder + 1, len(lines)) if "responsibility:" in lines[index])
    lines[description] = '    responsibility: "Updated fixture responsibility."\n'
    agents.write_text("".join(lines), encoding="utf8")
    assert invoke("config", "reload")[0] == 0
    second = invoke("config", "status")[1]
    assert second["revision"] != first["revision"]
    assert invoke("agents", "list")[1]["coder"]["responsibility"] == "Updated fixture responsibility."
    agents.write_text("invalid markdown", encoding="utf8")
    assert invoke("config", "reload")[0] == 1
    current = invoke("config", "status")[1]
    assert current["revision"] == second["revision"]
    assert current["audit"][-1]["status"] == "rejected"
    assert invoke("agents", "list")[1]["coder"]["responsibility"] == "Updated fixture responsibility."
    status, diagnostic = invoke("doctor")
    assert status == 1 and diagnostic["configuration"]["active_revision"] == second["revision"]


def test_reloads_cannot_change_mandatory_policy(checkout):
    root, state = checkout
    assert hasattr(config, "ConfigurationRegistry"), "Versioned configuration is missing"
    registry = config.ConfigurationRegistry(root, state)
    initial = registry.reload()
    path = root / "configs/security.yaml"
    data = path.read_text(encoding="utf8")
    new_data = data.replace("timeout_seconds: 45", "timeout_seconds: 46", 1)
    assert new_data != data
    path.write_text(new_data, encoding="utf8")
    assert registry.reload()["status"] == "rejected"
    assert registry.status()["revision"] == initial["revision"]


def test_authorized_resolution_precedence(checkout):
    root, _ = checkout
    settings = config.Settings(root)
    assert hasattr(settings, "resolve_settings"), "Authorized resolution is missing"
    defaults = {"timeout_seconds": 20, "budget_microusd": 20, "external_models": False}
    project = {"timeout_seconds": 15, "budget_microusd": 15, "external_models": True}
    task = {"timeout_seconds": 100, "budget_microusd": 100, "external_models": True}
    common = {"budget_ceiling": 25, "allow_external_models": False}
    assert settings.resolve_settings(defaults=defaults, project=project, task=task, **common) == defaults
    assert settings.resolve_settings(defaults=defaults, project=project, task=task,
                                    project_authorized=True, **common)["timeout_seconds"] == 15
    assert settings.resolve_settings(defaults=defaults, project=project, task=task, project_authorized=True,
                                    task_authorized=True, **common) == {
        "timeout_seconds": settings.security.timeout_seconds, "budget_microusd": 25, "external_models": False,
    }
    assert settings.resolve_settings(defaults={"budget_microusd": 3}, fallback={"budget_microusd": 1},
                                    **common)["budget_microusd"] == 3
    assert settings.resolve_settings(defaults={}, fallback={"budget_microusd": 1},
                                    **common)["budget_microusd"] == 1


def test_document_roles_and_specifications():
    for name in ("AGENTS.md", "MODELS.md", "ROUTER.md", "SKILLS.md", "EVALUATION.md"):
        assert name in (SOURCE / "README.md").read_text(encoding="utf8")
    private_folder = SOURCE / "PRD"
    if private_folder.is_dir():
        assert (SOURCE / "docs/PRD.md").is_file(), "Factory requirements document is missing"
        for name in ("PRD-01-BOOTSTRAP.pdf", "PRD-02-FACTORY.pdf"):
            assert (private_folder / name).read_bytes().startswith(b"%PDF")
