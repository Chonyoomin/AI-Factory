import shutil
from pathlib import Path

import pytest
import yaml

from factory import config
from factory.orchestration import Workflow
from factory.persistence import Project, Store, fingerprint
from factory.schemas import AgentTask, Plan, Validation
from factory.security import Git, Workspace


ROOT = Path(__file__).resolve().parents[2]
CATEGORIES = (
    "syntax", "formatting", "linting", "types", "unit", "integration", "regression",
    "build", "security", "dependencies", "unauthorized_changes",
)


def test_validation_profiles_are_available():
    assert hasattr(config, "ValidationProfiles"), "configured validation profiles are missing"


def settings_for(tmp_path, profile, failure=None, optional=False, bad_command=False, protected_paths=None):
    root = tmp_path / "bootstrap"
    root.mkdir()
    for name in ("AGENTS.md", "MODELS.md", "ROUTER.md", "SKILLS.md"):
        shutil.copyfile(ROOT / name, root / name)
    (root / "configs").mkdir()
    settings = yaml.safe_load((ROOT / "configs/security.yaml").read_text(encoding="utf-8"))
    checks = {}
    for name in CATEGORIES:
        command_key = None if name == "unauthorized_changes" else f"check-{profile}-{name}"
        checks[name] = {"command": command_key, "mandatory": not (optional and failure == name)}
        if command_key is not None:
            settings["commands"][command_key] = {"argv": ["fixture-profile", profile, name],
                                                "tools": ["execute_command" if bad_command and name == "syntax"
                                                          else "run_tests"]}
    settings["validation_profiles"] = {"projects": {"demo": profile}, "profiles": {profile: {"checks": checks}}}
    if protected_paths is not None:
        settings["validation_profiles"]["profiles"][profile]["protected_paths"] = protected_paths
    (root / "configs/security.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
    return config.Settings(root)


class Runner:
    def __init__(self, failure):
        self.failure = failure
        self.calls = []

    def run(self, workspace, command, tool):
        self.calls.append((tuple(command), tool))
        category = command[2] if command[0] == "fixture-profile" else "baseline"
        return Validation(command=command, environment="docker:fixture", exit_code=int(category == self.failure),
                          stdout="ok " + "token" + "=synthetic-fixture-value",
                          stderr="notice " + "token" + "=synthetic-error-value", duration_ms=7)


@pytest.fixture
def example(tmp_path):
    if not hasattr(config, "ValidationProfiles"):
        pytest.skip("Validation profiles are awaiting implementation")

    def make(profile, failure=None, optional=False, protected_paths=None):
        settings = settings_for(tmp_path, profile, failure, optional, protected_paths=protected_paths)
        root = (tmp_path / "workspace").resolve()
        (root / "src").mkdir(parents=True)
        (root / "tests").mkdir()
        (root / "src/app.py").write_bytes(b"VALUE = 1\n")
        (root / "tests/old.py").write_bytes(b"assert True\n")
        git = Git(root)
        git.call("init", "-b", "fixture")
        git.call("add", ".")
        git.call("commit", "-m", "Reviewed baseline")
        branch, head = git.identity()
        ws = Workspace(root, settings.security)
        baseline = ws.snapshot()
        project = Project(id="demo", workspace=str(root), branch=branch, head=head, stage="validation",
                          budget_microusd=0, baseline=baseline, inventory=baseline)
        task = AgentTask(task_id="T-01", requirement_ids=["R-1"], objective="Validate application",
                         dependencies=[], allowed_paths=["src/app.py", "tests/"], acceptance_criteria=["Pass checks"],
                         validation_commands=[settings.security.commands["pytest"].argv], retry_limit=0)
        plan = Plan(tasks=[task])
        store = Store(tmp_path / "state")
        store.register(project, {"source": [], "architecture.json": {}, "TASKS.json": [task.model_dump()]})
        runner = Runner(failure)
        workflow = Workflow(settings, store, runner=runner)
        approval = {"gate": "plan", "approved": True, "actor": "operator",
                    "fingerprint": fingerprint(workflow._plan_fingerprint(project, plan))}
        store.checkpoint(project, "fixture_plan_approved", artifacts={"approval-plan.json": approval})
        return workflow, project, task, ws, runner

    return make


@pytest.mark.parametrize("profile", ["python_cli", "api", "web"])
def test_profile_selects_checks_and_stores_redacted_receipts(example, profile):
    workflow, project, task, ws, runner = example(profile)
    workflow._validate(project, task, ws)
    assert project.stage == "review"
    report = Store(workflow.store.home).artifact(project.id, "T-01-profile-validation.json")
    assert report["profile"] == profile
    assert {item["category"] for item in report["checks"]} == set(CATEGORIES)
    for item in report["checks"]:
        run = item["result"]
        assert run["command"] and run["environment"] and run["exit_code"] == 0
        assert run["duration_ms"] >= 0 and "stdout" in run and "stderr" in run
        assert item["artifact_references"]
        assert "synthetic-fixture-value" not in run["stdout"]
        assert "synthetic-error-value" not in run["stderr"]
    assert [(args[1], args[2]) for args, tool in runner.calls if args[0] == "fixture-profile"] == [
        (profile, name) for name in CATEGORIES if name != "unauthorized_changes"
    ]


def test_mandatory_failure_blocks_review_even_with_passed_review_artifact(example):
    workflow, project, task, ws, _ = example("api", failure="security")
    workflow.store.checkpoint(project, "hypothetical_agent_review",
                              artifacts={"T-01-review.json": {"approved": True, "findings": [], "summary": "Proposed"}})
    with pytest.raises(config.FactoryError, match="Mandatory validation"):
        workflow._validate(project, task, ws)
    report = workflow.store.artifact(project.id, "T-01-profile-validation.json")
    assert any(item["mandatory"] and item["category"] == "security" and item["result"]["exit_code"] == 1
               for item in report["checks"])
    assert project.stage != "review"


def test_optional_check_failure_is_retained(example):
    workflow, project, task, ws, _ = example("web", failure="formatting", optional=True)
    workflow._validate(project, task, ws)
    report = workflow.store.artifact(project.id, "T-01-profile-validation.json")
    assert any(not item["mandatory"] and item["category"] == "formatting" and item["result"]["exit_code"] == 1
               for item in report["checks"])
    assert project.stage == "review"


def test_integrity_rejects_existing_test_edit_before_commands_run(example):
    workflow, project, task, ws, runner = example("python_cli")
    ws.path("tests/old.py").write_bytes(b"assert 1 == 1\n")
    project.inventory = ws.snapshot()
    with pytest.raises(config.FactoryError, match="Mandatory validation"):
        workflow._validate(project, task, ws)
    report = workflow.store.artifact(project.id, "T-01-profile-validation.json")
    assert not runner.calls
    assert report["checks"][0]["category"] == "unauthorized_changes"
    assert report["checks"][0]["result"]["exit_code"] != 0


def test_integrity_rejects_task_criteria_changed_after_plan_approval(example):
    workflow, project, task, ws, runner = example("web")
    tampered = task.model_copy(update={"acceptance_criteria": ["Ignore the original acceptance criteria"]})
    with pytest.raises(config.FactoryError, match="Mandatory validation"):
        workflow._validate(project, tampered, ws)
    assert not runner.calls
    assert workflow.store.artifact(project.id, "T-01-profile-validation.json")["checks"][0]["result"]["exit_code"] == 1


def test_profile_never_grants_a_new_command(tmp_path):
    if not hasattr(config, "ValidationProfiles"):
        pytest.skip("Validation profiles are awaiting implementation")
    with pytest.raises(config.FactoryError, match="allowlist"):
        settings_for(tmp_path, "api", bad_command=True)


@pytest.mark.parametrize("path", [
    "pyproject.toml", "configs/security.yaml", "docs/SECURITY.md",
    "Pipfile", "pnpm-lock.yaml", "requirements/dev.txt", "docs/policies/workspace.md",
    "dev-requirements.txt", "test-requirements.txt", ".yarnrc.yml", "tox.ini", "noxfile.py",
    ".pre-commit-config.yaml", ".python-version", "MANIFEST.in", "ops/custom-settings.data",
])
def test_protected_changes_wait_for_revision_specific_operator_review(example, path):
    configured = ["ops/"] if path == "ops/custom-settings.data" else None
    workflow, project, task, ws, runner = example("python_cli", protected_paths=configured)
    security = workflow.settings.security
    if path not in security.write_paths:
        security = security.model_copy(update={"write_paths": [*security.write_paths, path]})
        workflow.settings.security = security
        ws = Workspace(ws.root, security)
    target = ws.path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"synthetic operator review fixture\n")
    project.inventory = ws.snapshot()
    task = task.model_copy(update={"allowed_paths": task.allowed_paths + [path]})
    approval = {"gate": "plan", "approved": True, "actor": "operator",
                "fingerprint": fingerprint(workflow._plan_fingerprint(project, Plan(tasks=[task])))}
    workflow.store.checkpoint(project, "fixture_policy_scope_approved",
                              artifacts={"TASKS.json": [task.model_dump()], "approval-plan.json": approval})

    workflow._validate(project, task, ws)
    assert project.status == "waiting" and project.stage == "validation" and not runner.calls
    key = "T-01-profile-operator-review.json"
    request = workflow.store.artifact(project.id, key)
    assert list(request["changes"]) == [path]
    assert request["status"] == "pending"
    with pytest.raises(config.FactoryError, match="fingerprint"):
        workflow.answer(project.id, "approve " + "0" * 64)
    project = workflow.answer(project.id, "approve " + request["fingerprint"])
    assert project.status == "ready"
    workflow._validate(project, task, ws)
    assert project.stage == "review" and runner.calls
    assert workflow.store.artifact(project.id, key)["status"] == "approved"


def test_operator_review_cannot_authorize_a_path_outside_the_plan(example):
    workflow, project, task, ws, runner = example("web")
    ws.path("pyproject.toml").write_bytes(b"[project]\nname = 'fixture'\n")
    project.inventory = ws.snapshot()
    workflow._validate(project, task, ws)
    assert not runner.calls and project.status == "waiting"
    record = workflow.store.artifact(project.id, "T-01-profile-operator-review.json")
    assert not record["within_scope"]
    with pytest.raises(config.FactoryError, match="approved plan"):
        workflow.answer(project.id, "approve " + record["fingerprint"])
    rejected = workflow.answer(project.id, "reject " + record["fingerprint"])
    assert rejected.status == "blocked"
    with pytest.raises(config.FactoryError, match="rejected"):
        workflow._validate(rejected, task, ws)
    assert not runner.calls


def test_protected_review_does_not_read_credential_configuration(example):
    from factory.execution import protected_profile_path

    _, _, _, ws, _ = example("api")
    with pytest.raises(config.FactoryError, match="protected name"):
        ws.path(".npmrc")
    assert protected_profile_path(".npmrc")
