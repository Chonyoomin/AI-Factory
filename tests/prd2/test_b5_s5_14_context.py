import asyncio
from pathlib import Path

import pytest

from factory.config import FactoryError, Settings
from factory.orchestration import Workflow
from factory.persistence import Project, Store, fingerprint
from factory.schemas import AgentTask, Plan, Validation
from factory.security import Git


ROOT = Path(__file__).resolve().parents[2]
BASELINE = [{"id": "R-1", "statement": "Preserve verified output."}]


def test_project_context_is_available():
    assert hasattr(Workflow, "write_project_context"), "guarded project context is missing"


@pytest.fixture
def contracts():
    if not hasattr(Workflow, "write_project_context"):
        pytest.skip("Guarded project context is awaiting implementation")
    from factory.schemas import ContextApproval, ContextEntry

    return ContextApproval, ContextEntry


@pytest.fixture(scope="module")
def factory_settings():
    return Settings(ROOT)


@pytest.fixture
def workflow(tmp_path, contracts, factory_settings):
    store = Store(tmp_path / "state")
    for name in ("alpha", "beta"):
        store.register(Project(id=name, workspace=str(tmp_path / name),
                               branch="refs/heads/fixture", head="a" * 40, stage="prd",
                               budget_microusd=0), {
            "REQUIREMENTS.json": BASELINE, "verified.json": {"receipt": "deterministic local test"},
            "approval-plan.json": {"gate": "plan", "approved": True,
                                  "actor": "operator", "fingerprint": "approved-baseline"},
        })
    return Workflow(factory_settings, store)


def decision(entry_cls, entry_id, text, supersedes=None):
    return entry_cls(id=entry_id, key="storage", kind="decision", text=text,
                     source="design review", supersedes=supersedes)


def approve(workflow, approval_cls, project, entry):
    return approval_cls(actor="operator", approved=True,
                        fingerprint=workflow.project_context_fingerprint(project, entry))


def test_context_is_project_scoped_and_retains_superseded_decisions(workflow, contracts):
    approval, entry = contracts
    first = decision(entry, "choice-1", "SQLite")
    second = decision(entry, "choice-2", "Postgres", supersedes=first.id)
    workflow.write_project_context("alpha", first, approve(workflow, approval, "alpha", first))
    workflow.write_project_context("alpha", second, approve(workflow, approval, "alpha", second))
    workflow.write_project_context("beta", first, approve(workflow, approval, "beta", first))
    alpha = workflow.retrieve_project_context("alpha")
    beta = Workflow(workflow.settings, Store(workflow.store.home)).retrieve_project_context("beta")
    assert alpha.project_id == "alpha" and beta.project_id == "beta"
    assert [item.entry.text for item in alpha.decisions] == ["Postgres"]
    assert [item.entry.text for item in alpha.superseded] == ["SQLite"]
    assert [item.entry.text for item in beta.decisions] == ["SQLite"]
    assert not beta.superseded
    assert alpha.decisions[0].entry.source == "design review"
    assert alpha.decisions[0].approval.actor == "operator"
    assert workflow.retrieve_project_context("alpha") == alpha


def test_facts_reference_verified_evidence_and_hypotheses_stay_separate(workflow, contracts):
    approval, entry = contracts
    hypothesis = entry(id="hyp-1", key="io", kind="hypothesis", text="Possibly I/O bound", source="notes")
    fact = entry(id="fact-1", key="io", kind="fact", text="Local test passed", source="local validation",
                 evidence_artifact="verified.json")
    workflow.write_project_context("alpha", hypothesis)
    workflow.write_project_context("alpha", fact, approve(workflow, approval, "alpha", fact))
    context = workflow.retrieve_project_context("alpha")
    assert [item.entry for item in context.facts] == [fact]
    assert [item.entry for item in context.hypotheses] == [hypothesis]
    assert context.facts[0].evidence_fingerprint == fingerprint({"receipt": "deterministic local test"})
    assert context.hypotheses[0].evidence_fingerprint is None
    with pytest.raises(FactoryError, match="evidence"):
        missing = fact.model_copy(update={"id": "fact-2", "evidence_artifact": "absent.json"})
        workflow.project_context_fingerprint("alpha", missing)


def test_rejected_writes_leave_context_requirements_and_approvals_untouched(workflow, contracts):
    approval, entry = contracts
    proposal = decision(entry, "choice-1", "SQLite")
    original = workflow.store.artifact("alpha", "approval-plan.json")
    before = workflow.retrieve_project_context("alpha")
    with pytest.raises(FactoryError, match="approval"):
        workflow.write_project_context("alpha", proposal)
    with pytest.raises(FactoryError, match="approval"):
        workflow.write_project_context("alpha", proposal, approve(workflow, approval, "beta", proposal))
    with pytest.raises(FactoryError, match="sensitive"):
        flagged = entry(id="s-1", key="credential", kind="hypothesis", text="local only",
                        source="notes", classification="sensitive")
        workflow.write_project_context("alpha", flagged)
    with pytest.raises(FactoryError, match="sensitive"):
        assignment = "AWS_SECRET_ACCESS_" + "KEY=synthetic-canary"
        undeclared = entry(id="s-2", key="credential", kind="hypothesis", text=assignment, source="notes")
        workflow.write_project_context("alpha", undeclared)
    with pytest.raises(FactoryError, match="approved requirements"):
        workflow.store.checkpoint(workflow.store.get("alpha"), "unexpected_change",
                                  artifacts={"REQUIREMENTS.json": [{"id": "R-1", "statement": "Changed"}]})
    reopened = Store(workflow.store.home)
    assert reopened.project_context("alpha") == before
    assert reopened.artifact("alpha", "REQUIREMENTS.json") == BASELINE
    assert reopened.artifact("alpha", "approval-plan.json") == original
    assert not any(e.kind in {"unexpected_change", "project_context_written"} for e in reopened.records("alpha"))


def test_stale_supersession_and_replayed_writes_are_handled(workflow, contracts):
    approval, entry = contracts
    first = decision(entry, "choice-1", "SQLite")
    receipt = approve(workflow, approval, "alpha", first)
    stored = workflow.write_project_context("alpha", first, receipt)
    assert workflow.write_project_context("alpha", first, receipt) == stored
    assert sum(e.kind == "project_context_written" for e in workflow.store.records("alpha")) == 1
    second = decision(entry, "choice-2", "Postgres", supersedes=first.id)
    workflow.write_project_context("alpha", second, approve(workflow, approval, "alpha", second))
    stale = decision(entry, "choice-3", "MariaDB", supersedes=first.id)
    with pytest.raises(FactoryError, match="current decision"):
        workflow.write_project_context("alpha", stale, approve(workflow, approval, "alpha", stale))
    assert [item.entry.id for item in workflow.retrieve_project_context("alpha").decisions] == [second.id]


def test_reopen_resume_uses_durable_context_and_keeps_write_guards(tmp_path, contracts, factory_settings):
    approval, entry = contracts
    project_id = "resume-project"
    root = (tmp_path / "repo").resolve()
    root.mkdir()
    git = Git(root)
    git.call("init", "-b", "resume")
    git.call("commit", "--allow-empty", "-m", "Reviewed resume baseline")
    branch, head = git.identity()
    state = tmp_path / "state"
    store = Store(state)
    command = factory_settings.security.commands["pytest"].argv
    project = Project(id=project_id, workspace=str(root), branch=branch, head=head, stage="validation", budget_microusd=0)
    task = AgentTask(task_id="T-RESUME", requirement_ids=["R-1"], objective="Verify restart",
                     dependencies=[], allowed_paths=["tests/prd2/fixture.py"],
                     acceptance_criteria=["Resume with the same decision history"], validation_commands=[command])
    store.register(project, {"source": [], "architecture.json": {}, "TASKS.json": [task.model_dump()]})

    calls = []

    class PauseAfterValidation:
        def run(self, workspace, argv, tool):
            calls.append((workspace.root, argv, tool))
            Store(state).request_control(project_id, "pause")
            return Validation(command=argv, environment="docker:fixture", exit_code=0, stdout="passed",
                              stderr="", duration_ms=1)

    initial = Workflow(factory_settings, store, runner=PauseAfterValidation())
    authorized = fingerprint(initial._plan_fingerprint(project, Plan(tasks=[task])))
    store.checkpoint(project, "fixture_plan_approved", artifacts={"approval-plan.json": {
        "gate": "plan", "fingerprint": authorized, "approved": True, "actor": "operator",
    }})
    first = decision(entry, "choice-1", "SQLite")
    second = decision(entry, "choice-2", "Postgres", supersedes=first.id)
    initial.write_project_context(project_id, first, approve(initial, approval, project_id, first))
    initial.write_project_context(project_id, second, approve(initial, approval, project_id, second))
    stopped = initial.set_status(project_id, "pause")
    assert stopped.status == "paused" and stopped.stage == "validation"
    fresh = Workflow(factory_settings, Store(state), runner=PauseAfterValidation())
    restored = fresh.store.working_memory(project_id)
    assert [item.entry.id for item in restored.project_context.superseded] == [first.id]
    assert asyncio.run(fresh.run(project_id)).status == "paused"
    assert not calls
    assert fresh.set_status(project_id, "resume").status == "ready"
    finished = asyncio.run(fresh.run(project_id))
    assert (finished.status, finished.stage, finished.gate) == ("paused", "review", None)
    assert calls == [(root, command, "run_tests")]
    assert fresh.store.artifact(project_id, "T-RESUME-validation.json")[0]["exit_code"] == 0
    record = fresh.store.working_memory(project_id).project_context
    assert [item.entry.id for item in record.decisions] == [second.id]
    assert [item.entry.id for item in record.superseded] == [first.id]
    assert any(e.kind == "working_memory_restored" and e.data.get("context_fingerprint") == fingerprint(record.model_dump())
               for e in fresh.store.records(project_id))
    third = decision(entry, "choice-3", "MariaDB", supersedes=second.id)
    with pytest.raises(FactoryError, match="approval"):
        fresh.write_project_context(project_id, third)
    assert fresh.retrieve_project_context(project_id) == record
