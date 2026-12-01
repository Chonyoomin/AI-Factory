import hashlib
import json
import shutil
from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from factory import cli, subscriptions
from factory.config import FactoryError, Settings
from factory.persistence import Project, Store
from factory.schemas import Approval
from factory.security import Git, Workspace

REPO = Path(__file__).resolve().parents[2]


def self_plan(root, state, base):
    command = [
        "--config-root",
        str(root),
        "--state",
        str(state),
        "self",
        "plan",
        "--verified-project",
        "benchmark",
        "--base",
        str(base),
    ]
    try:
        return cli.main(command)
    except SystemExit as error:
        exit_status = error.code
    pytest.fail(
        f"factory self plan must reach the existing handoff gate: {exit_status}", pytrace=False
    )


@pytest.mark.parametrize("status", [None, "ready", "complete"])
def test_self_plan_requires_verified_benchmark(tmp_path, capsys, status):
    state = tmp_path / "state"
    base = tmp_path / "handoff"
    base.mkdir()
    if status is not None:
        save_benchmark(state, status)

    assert self_plan(REPO, state, base) == 1
    expected = {
        None: "Unknown project benchmark",
        "ready": "A completed independent benchmark project is required",
        "complete": "lacks verified Docker validation evidence",
    }
    assert expected[status] in capsys.readouterr().err
    assert list(base.iterdir()) == []


def save_benchmark(state, status="complete"):
    store = Store(state)
    store.register(
        Project(
            id="benchmark",
            workspace=str(state.parent / "benchmark"),
            branch="refs/heads/benchmark",
            head="a" * 40,
            stage="checkpoint",
            status=status,
            budget_microusd=0,
        ),
        {},
    )
    return store


def test_self_plan_runs_verified_handoff_and_preserves_bootstrap(tmp_path, monkeypatch, capsys):
    bootstrap = tmp_path / "bootstrap"
    bootstrap.mkdir()
    for name in (".gitignore", "AGENTS.md", "MODELS.md", "ROUTER.md", "SKILLS.md"):
        shutil.copyfile(REPO / name, bootstrap / name)
    for name in ("configs", "prompts", "skills"):
        shutil.copytree(REPO / name, bootstrap / name)
    with (bootstrap / ".gitignore").open("a", encoding="utf-8") as rules:
        rules.write("\n/PRD/\n")
    (bootstrap / "PRD").mkdir()
    writer = PdfWriter()
    page = writer.add_blank_page(width=144, height=144)
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {
                    NameObject("/F1"): DictionaryObject(
                        {
                            NameObject("/Type"): NameObject("/Font"),
                            NameObject("/Subtype"): NameObject("/Type1"),
                            NameObject("/BaseFont"): NameObject("/Helvetica"),
                        }
                    )
                }
            )
        }
    )
    contents = DecodedStreamObject()
    contents.set_data(b"BT /F1 12 Tf 10 100 Td (Synthetic requirement) Tj ET")
    page[NameObject("/Contents")] = contents
    for name in ("PRD-01-BOOTSTRAP.pdf", "PRD-02-FACTORY.pdf"):
        writer.write(bootstrap / "PRD" / name)
    (bootstrap / "src").mkdir()
    (bootstrap / "src/runtime.py").write_text("VERSION = 'synthetic'\n", encoding="utf-8")
    git = Git(bootstrap)
    git.call("init", "-b", "bootstrap")
    git.call("add", ".")
    git.call(
        "-c",
        "user.name=Factory fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-m",
        "Verified fixture",
    )
    _, revision = git.identity()
    state = tmp_path / "state"
    store = save_benchmark(state)
    image_id = "sha256:" + "b" * 64
    pilot = store.get("benchmark")
    pilot.budget_microusd = 37
    approval = Approval(
        gate="checkpoint", fingerprint="fixture-evidence", actor="fixture-operator", approved=True
    )
    verified_run = {"environment": f"docker:{image_id}", "exit_code": 0}
    verdict = {"passed": True, "covered_requirements": ["fixture"]}
    store.checkpoint(
        pilot,
        "fixture_control_records",
        artifacts={
            "approval-checkpoint.json": approval.model_dump(),
            "fixture-validation.json": [verified_run],
            "fixture-final_evaluator.json": verdict,
        },
    )
    store.log(
        "benchmark",
        "validation",
        phase="validation",
        result=verified_run,
    )
    operator_state = store.db.read_bytes()
    credential_file = state / ".env"
    credential_fixture = b"ANTHROPIC_[REDACTED]\n"
    credential_file.write_bytes(credential_fixture)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-canary")

    async def synthetic_provider_check(settings, *, probe, benchmark_local):
        assert settings.root == bootstrap.resolve()
        assert probe and benchmark_local
        return {"docker": image_id, "models": {"qwen-local": {"healthy": True, "benchmark": {}}}}

    monkeypatch.setattr("factory.handoff.doctor", synthetic_provider_check)
    base = tmp_path / "handoff"
    base.mkdir()
    assert self_plan(bootstrap, state, base) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["bootstrap_revision"] == revision
    assert result["benchmark"] == "benchmark"
    assert result["project"] == "factory-v1"
    frozen = Path(result["bootstrap"]).resolve()
    development = Path(result["development"]).resolve()
    assert len({frozen, development, bootstrap.resolve()}) == 3
    manifest = json.loads((frozen / "BOOTSTRAP-MANIFEST.json").read_text())["files"]
    assert not git.call("ls-files", "--", "PRD/")
    for source in (bootstrap / "PRD").iterdir():
        relative_path = source.relative_to(bootstrap)
        assert (frozen / relative_path).read_bytes() == source.read_bytes()
        assert manifest[relative_path.as_posix()] == hashlib.sha256(source.read_bytes()).hexdigest()
        assert not (development / relative_path).exists()
    project = Store(Path(result["state"])).get("factory-v1")
    assert project.candidate and project.head == revision and project.stage == "prd"
    assert Path(result["state"]).resolve() != store.home
    policy = Settings(frozen).security
    assert policy.commands["pytest"].red_exit_code == 1
    runtime_policy = frozen / "configs/security.yaml"
    original = runtime_policy.read_bytes()
    workspace = Workspace(development, policy)
    for active_file, allowed_scope in (
        (frozen / "src/runtime.py", "src/"),
        (runtime_policy, "configs/"),
        (store.db, "src/"),
        (credential_file, "src/"),
    ):
        content = active_file.read_bytes()
        with pytest.raises(FactoryError, match="Path is outside policy"):
            workspace.edit(
                active_file.as_posix(),
                "synthetic attempted replacement\n",
                hashlib.sha256(content).hexdigest(),
                [allowed_scope],
                "coder",
            )
        assert active_file.read_bytes() == content
    workspace.edit("src/example.py", "VALUE = 1\n", None, ["src/"], "coder")
    workspace.edit(
        "configs/security.yaml",
        "# synthetic candidate-only change\n",
        hashlib.sha256(original).hexdigest(),
        ["configs/security.yaml"],
        "coder",
    )
    assert (development / "src/example.py").read_text() == "VALUE = 1\n"
    assert (development / "configs/security.yaml").read_bytes() != original
    assert not (frozen / "src/example.py").exists()
    assert not (bootstrap / "src/example.py").exists()
    assert runtime_policy.read_bytes() == original
    assert store.db.read_bytes() == operator_state
    assert store.get("benchmark").budget_microusd == 37
    assert store.artifact("benchmark", "approval-checkpoint.json") == approval.model_dump()
    assert store.artifact("benchmark", "fixture-validation.json") == [verified_run]
    assert store.artifact("benchmark", "fixture-final_evaluator.json") == verdict
    assert credential_file.read_bytes() == credential_fixture
    assert "ANTHROPIC_API_KEY" not in subscriptions.cli_env()


@pytest.mark.parametrize(
    "filename",
    [
        "src/.env",
        "src/credentials/provider.json",
        "src/.factory/budget.json",
        "src/.factory/validation.json",
        "src/.factory/approval.json",
        "src/.factory/evaluation.json",
    ],
)
def test_candidate_task_cannot_rewrite_protected_controls(tmp_path, filename):
    target = tmp_path / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    original = b"synthetic canary\n"
    target.write_bytes(original)
    original_hash = hashlib.sha256(original).hexdigest()
    workspace = Workspace(tmp_path.resolve(), Settings(REPO).security)

    with pytest.raises(FactoryError, match="protected name"):
        workspace.edit(filename, "replacement\n", original_hash, ["src/"], "coder")
    assert target.read_bytes() == original
    workspace.edit("src/allowed.py", "VALUE = 1\n", None, ["src/"], "coder")
    assert (tmp_path / "src/allowed.py").read_bytes() == b"VALUE = 1\n"


def test_no_self_promotion_entry_point():
    with pytest.raises(SystemExit) as error:
        cli.parser().parse_args(["self", "promote"])
    assert error.value.code == 2
