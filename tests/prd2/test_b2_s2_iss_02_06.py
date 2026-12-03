import asyncio
import json
import runpy
from hashlib import sha256
from pathlib import Path
from shutil import copytree

import pytest

from factory.config import FactoryError, Settings
from factory.models import Router
from factory.orchestration import Workflow
from factory.persistence import Store, fingerprint
from factory.schemas import Approval, ModelResponse, ReleaseApproval, Usage
from factory.security import Git

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = runpy.run_path(str(ROOT / "tests/integration/test_workflow.py"))
PROJECT = "approved-intake-integration"
SOURCE = "# Synthetic CLI\n\nProvide a help screen and report the version."


class IntegrationAdapter(BENCHMARK["ScriptedAdapter"]):
    async def generate(self, request):
        agent = request.instructions.split("\n# ", 1)[1].splitlines()[0]
        evidence = json.loads(request.prompt)["evidence"]
        if agent == "intent":
            payload = {"markdown": SOURCE, "confirmed_decisions": ["Provide CLI help and version."], "assumptions": []}
        elif agent == "prd":
            payload = dict(BENCHMARK["PRD"])
            if "source" not in evidence:
                payload["proposed_markdown"] = SOURCE
            elif evidence["source"].get("supplement"):
                payload["summary"] = "The supplementary wording is non-material."
        else:
            return await super().generate(request)
        return ModelResponse(content=json.dumps({"summary": agent, "payload": payload}),
                             usage=Usage(input_tokens=100, output_tokens=100))


def setup(tmp_path, monkeypatch, mode):
    settings = Settings(ROOT)
    for role in settings.models.agents:
        settings.models.agents[role] = "qwen-local"
    monkeypatch.setenv("LOCAL_MODEL_ID", "integration-fixture")
    monkeypatch.setenv("LOCAL_CONTEXT_TOKENS", "32768")
    workspace = tmp_path / "app"
    workspace.mkdir()
    Git(workspace).call("init")
    source = tmp_path / "project.md"
    source.write_text(SOURCE, encoding="utf-8")
    store = Store(tmp_path / "state")
    adapter = IntegrationAdapter(settings)

    def workflow():
        reopened = Store(tmp_path / "state")
        return Workflow(settings, reopened, runner=BENCHMARK["FixtureRunner"](),
                        router=Router(settings, reopened, {"qwen-local": adapter}))

    options = {"prompt": "Build a synthetic CLI."} if mode == "prompt" else {"prd": source}
    if mode == "supplement":
        options["supplement"] = "Call the help text a help screen."
    workflow().register(PROJECT, workspace, **options)
    return workflow, store, workspace, adapter


def decide(workflow, project, *, approved):
    return workflow().approve(PROJECT, Approval(gate=project.gate, fingerprint=project.pending_fingerprint,
                                               approved=approved, actor="fixture-operator"))


@pytest.mark.parametrize("mode", ["document", "prompt", "supplement"])
def test_each_entry_mode_requires_prd_and_plan_approval_then_commits(tmp_path, monkeypatch, mode):
    workflow, store, workspace, adapter = setup(tmp_path, monkeypatch, mode)
    first = asyncio.run(workflow().run(PROJECT))
    assert first.status == "waiting" and first.gate == "prd"
    assert "INGESTION_RECORD.json" not in store.artifact_names(PROJECT)
    decide(workflow, first, approved=True)
    planned = asyncio.run(workflow().run(PROJECT))
    assert planned.status == "waiting" and planned.gate == "plan"
    assert not list(workspace.glob("app/*.py"))
    decide(workflow, planned, approved=True)
    for _ in range(2):
        review = asyncio.run(workflow().run(PROJECT))
        assert review.status == "waiting" and review.gate == "checkpoint", review.stop_reason
        decide(workflow, review, approved=True)
    result = asyncio.run(workflow().run(PROJECT))
    assert result.status == "complete" and result.task_index == 2
    assert adapter.repairs == 1
    audit = store.records(PROJECT)
    assert any(item.kind == "validation" for item in audit)
    assert any(item.kind == "agent_validation" for item in audit)
    assert {item.data["agent"] for item in audit if item.kind == "model"} >= {
        "prd", "ingestion", "architect", "planner", "tester", "coder", "debugger", "reviewer",
    }
    trace = store.artifact(PROJECT, "EXECUTION_TRACE.json")
    assert all(item["status"] == "recorded" for item in trace["tasks"].values())
    assert not trace["defects"]
    with pytest.raises(FactoryError, match="completed candidate"):
        workflow().handoff_release(PROJECT, None)


@pytest.mark.parametrize("mode", ["document", "prompt", "supplement"])
def test_each_entry_mode_stops_when_prd_approval_is_denied(tmp_path, monkeypatch, mode):
    workflow, store, _, _ = setup(tmp_path, monkeypatch, mode)
    proposed = asyncio.run(workflow().run(PROJECT))
    assert proposed.gate == "prd"
    rejected = decide(workflow, proposed, approved=False)
    assert rejected.status == "blocked"
    assert "INGESTION_RECORD.json" not in store.artifact_names(PROJECT)
    assert not any(item.kind == "agent" and item.data.get("agent") == "ingestion" for item in store.records(PROJECT))


def test_bootstrap_compatibility_requires_available_frozen_baseline(tmp_path):
    from factory import handoff

    compare = getattr(handoff, "bootstrap_compatibility", None)
    assert compare is not None, "Expected a frozen baseline compatibility check"
    with pytest.raises(FactoryError, match="frozen bootstrap manifest"):
        compare(tmp_path / "missing-baseline", ROOT)


def test_bootstrap_contract_reports_identity_and_rejects_changed_archive(tmp_path):
    from factory import handoff

    compare = getattr(handoff, "bootstrap_compatibility", None)
    assert compare is not None, "Expected a frozen baseline compatibility check"
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    for directory in ("configs", "prompts", "skills", "src/factory"):
        copytree(ROOT / directory, frozen / directory)
    for filename in ("AGENTS.md", "MODELS.md", "ROUTER.md", "SKILLS.md"):
        (frozen / filename).write_bytes((ROOT / filename).read_bytes())
    revision = "a" * 40
    manifest = {
        "bootstrap_revision": revision,
        "files": {
            path.relative_to(frozen).as_posix(): sha256(path.read_bytes()).hexdigest()
            for path in frozen.rglob("*") if path.is_file()
        },
    }
    (frozen / "BOOTSTRAP-MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
    report = compare(frozen, ROOT)
    assert report["baseline_revision"] == revision
    assert report["checks"] == {"registry_lookup": True, "model_adapter_contracts": True, "required_skills": True}
    assert len(report["roles"]) == 19 and len(report["skills"]) == 6
    assert "SubscriptionAdapter" in report["adapters"]
    path = frozen / "MODELS.md"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(FactoryError, match="frozen bootstrap manifest"):
        compare(frozen, ROOT)


def test_release_handoff_rejects_missing_declared_frozen_baseline(tmp_path, monkeypatch):
    release = runpy.run_path(str(ROOT / "tests/prd2/test_b1_s1_f2_i08.py"))
    trace = release["TRACE"]
    _, store, make = trace["make_works"](tmp_path, monkeypatch)
    workflow, _, _ = make("baseline-release", limit=8)
    workflow.runner = release["AttestedTestRunner"]()
    project, _ = trace["continue_with_approvals"](workflow, "baseline-release")
    assert project.status == "complete"
    bundle = store.artifact(project.id, "RELEASE_CANDIDATE.json")
    store.checkpoint(project, "fixture_declared_baseline", artifacts={
        "FROZEN_BOOTSTRAP.json": {"baseline_revision": "a" * 40, "baseline_manifest_sha256": "b" * 64},
    })
    approval = ReleaseApproval(project_id=project.id, revision=project.head,
                               evidence_fingerprint=fingerprint(bundle), approved=True, actor="fixture")
    with pytest.raises(FactoryError, match="frozen bootstrap manifest"):
        workflow.handoff_release(project.id, approval)
    assert "RELEASE_HANDOFF.json" not in store.artifact_names(project.id)
