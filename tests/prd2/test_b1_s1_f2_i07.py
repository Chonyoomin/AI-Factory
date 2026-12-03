import asyncio
import json
import runpy
from pathlib import Path

from factory.config import Settings
from factory.models import Router
from factory.orchestration import Workflow
from factory.persistence import Store
from factory.schemas import Approval, ModelResponse, Usage
from factory.security import Git, digest

ROOT = Path(__file__).resolve().parents[2]
INTEGRATION = runpy.run_path(str(ROOT / "tests/integration/test_workflow.py"))
FixtureRunner = INTEGRATION["FixtureRunner"]
ScriptedAdapter = INTEGRATION["ScriptedAdapter"]


class TraceAdapter(ScriptedAdapter):
    break_repairs = False
    block_integrator = False

    async def generate(self, request):
        role = request.instructions.split("\n# ", 1)[1].splitlines()[0].replace(" ", "_")
        objective = json.loads(request.prompt)["objective"]
        if role == "intent":
            payload = {
                "markdown": "# Intent\n\nCreate a synthetic CLI.",
                "confirmed_decisions": ["Use a Python CLI."],
                "assumptions": [],
            }
        elif role == "prd":
            payload = {
                **INTEGRATION["PRD"],
                "proposed_markdown": "# CLI\n\nProvide help and version commands.",
            }
        elif role == "architect":
            payload = dict(INTEGRATION["ARCH"])
            if "completed Git checkpoint" in objective:
                payload["decisions"] = []
        elif role in {"reviewer", "integrator", "overseer"}:
            payload = {**INTEGRATION["REVIEW"], "summary": f"{role} checked project evidence"}
            if role == "integrator" and self.block_integrator:
                payload["approved"] = False
        elif role == "documentation":
            payload = {"markdown": "# CLI\n\nThe help and version flags are verified."}
        else:
            response = await super().generate(request)
            result = json.loads(response.content)
            if result.get("payload") and "summary" in result["payload"]:
                result["payload"]["summary"] = f"{role} verified the project"
            if self.break_repairs and role == "debugger" and result.get("changes"):
                result["changes"][0]["content"] = INTEGRATION["APP"]
            if self.block_integrator and role == "debugger" and result.get("changes"):
                result["changes"][0]["before_sha256"] = digest(INTEGRATION["APP"].encode("utf-8"))
            return response.model_copy(update={"content": json.dumps(result)})
        return ModelResponse(
            content=json.dumps({"summary": f"{role} produced a decision", "payload": payload}),
            usage=Usage(input_tokens=100, output_tokens=100),
        )


def make_works(tmp_path, monkeypatch):
    settings = Settings(ROOT, subscriptions=True)
    for role in settings.models.agents:
        settings.models.agents[role] = "qwen-local"
    settings.models.agents["intent"] = "claude-subscription"
    settings.models.agents["planner"] = "claude-subscription"
    monkeypatch.setenv("LOCAL_MODEL_ID", "trace-fixture")
    monkeypatch.setenv("LOCAL_CONTEXT_TOKENS", "32768")
    store = Store(tmp_path / "state")

    def make(project_id, limit):
        root = tmp_path / project_id
        root.mkdir()
        Git(root).call("init")
        adapter = TraceAdapter(settings)
        router = Router(settings, store, {"qwen-local": adapter, "claude-subscription": adapter})
        workflow = Workflow(settings, store, runner=FixtureRunner(), router=router)
        workflow.register(
            project_id,
            root,
            candidate=True,
            external_models=True,
            subscription_call_limit=limit,
            prompt=f"Create the synthetic CLI for {project_id}.",
        )
        return workflow, adapter, root

    return settings, store, make


def continue_with_approvals(workflow, project_id):
    approvals = []
    for _ in range(6):
        project = asyncio.run(workflow.run(project_id))
        if project.gate is None:
            return project, approvals
        approvals.append(project.gate)
        workflow.approve(
            project_id,
            Approval(
                gate=project.gate,
                fingerprint=project.pending_fingerprint,
                approved=True,
                actor="fixture-operator",
            ),
        )
    raise AssertionError("The synthetic workflow did not stop within its expected gates")


def test_all_registry_roles_contribute_on_two_isolated_projects(tmp_path, monkeypatch):
    settings, store, make = make_works(tmp_path, monkeypatch)
    expected_roles = set(settings.agents.agents)
    projects = ("synthetic-cedar", "synthetic-spruce")
    for name in projects:
        workflow, adapter, root = make(name, limit=8)
        project, approvals = continue_with_approvals(workflow, name)
        assert project.status == "complete", (project.stage, project.stop_reason)
        assert approvals == ["prd", "plan", "checkpoint", "checkpoint"]
        assert adapter.repairs == 1
        assert (root / "app/__main__.py").is_file()
    reports = []
    for name in projects:
        assert "RUN_READINESS.json" in store.artifact_names(name)
        report = store.artifact(name, "RUN_READINESS.json")
        assert report["project_id"] == name
        assert set(report["roles"]) == expected_roles
        assert all(report["roles"][role] for role in expected_roles)
        records = {
            record.sequence: record.data
            for record in store.records(name)
            if record.kind == "agent_contribution"
        }
        for role, contributions in report["roles"].items():
            for contribution in contributions:
                observed = records[contribution["audit_sequence"]]
                assert observed["role"] == role
                assert contribution["outcome"] == observed["outcome"]
                assert observed["outcome"]["payload_sha256"]
        assert set(report["deterministic_validation"]) == {
            "B1-T1-validation.json", "B1-T2-validation.json"
        }
        assert "B1-T2-final_evaluator.json" in report["independent_evaluations"]
        assert set(report["deterministic_validation"]).isdisjoint(report["independent_evaluations"])
        records_by_sequence = {record.sequence: record for record in store.records(name)}
        for contributions in report["roles"].values():
            for contribution in contributions:
                receipt = records_by_sequence[contribution["outcome_sequence"]]
                assert contribution["artifacts"]
                assert set(contribution["artifacts"]) <= set(receipt.data["recorded_artifacts"])
                assert contribution["outcome_sequence"] > contribution["audit_sequence"]
        digests = {
            contributions[0]["outcome"]["payload_sha256"]
            for contributions in report["roles"].values()
        }
        assert len(digests) == len(expected_roles)
        assert report["inference"]["by_role"]["intent"]["models"] == {"claude-subscription": 1}
        assert report["inference"]["by_role"]["overseer"]["purpose"]
        assert report["inference"]["subscription_calls"] == {"claude-subscription": 2}
        assert report["inference"]["commercial_accounted_microusd"] == 0
        assert store.artifact(name, "B1-T2-validation.json")[0]["exit_code"] == 0
        assert store.artifact(name, "B1-T2-final_evaluator.json")["passed"]
        reports.append(report)
    assert reports[0]["project_id"] != reports[1]["project_id"]


def test_subscription_reservations_stop_one_project_without_charging_another(tmp_path, monkeypatch):
    _, store, make = make_works(tmp_path, monkeypatch)
    workflow, _, _ = make("synthetic-limited", limit=1)
    make("synthetic-unused", limit=8)
    project, approvals = continue_with_approvals(workflow, "synthetic-limited")
    assert approvals == ["prd"]
    assert project.status == "blocked"
    assert project.stage == "planning"
    assert "subscription" in project.stop_reason.lower()
    assert store.subscription_calls("synthetic-limited") == {"claude-subscription": 1}
    assert store.subscription_calls("synthetic-unused") == {}



def test_failed_repairs_stop_at_the_approved_limit(tmp_path, monkeypatch):
    _, store, make = make_works(tmp_path, monkeypatch)
    workflow, adapter, _ = make("synthetic-repair-limit", limit=8)
    adapter.break_repairs = True
    project, approvals = continue_with_approvals(workflow, "synthetic-repair-limit")
    assert approvals == ["prd", "plan", "checkpoint"]
    assert project.status == "blocked"
    assert "bounded repairs" in project.stop_reason
    assert adapter.repairs == 1
    assert "B1-T2-checkpoint.json" not in store.artifact_names(project.id)


def test_blocking_integration_is_routed_to_the_bounded_repair(tmp_path, monkeypatch):
    _, store, make = make_works(tmp_path, monkeypatch)
    workflow, adapter, _ = make("synthetic-integrator-block", limit=8)
    adapter.block_integrator = True
    project, approvals = continue_with_approvals(workflow, "synthetic-integrator-block")
    assert approvals == ["prd", "plan"]
    assert project.status == "blocked"
    assert "bounded repairs" in project.stop_reason
    assert adapter.repairs == 1
    assert "B1-T1-checkpoint.json" not in store.artifact_names(project.id)
