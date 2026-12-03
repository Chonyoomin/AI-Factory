import asyncio
import json
from pathlib import Path

import pytest

from factory.config import FactoryError, Settings
from factory.models import Router
from factory.orchestration import Workflow
from factory.persistence import Store
from factory.schemas import Approval, ModelResponse, Usage
from factory.security import Git

ROOT = Path(__file__).resolve().parents[2]
PROJECT = "document-intake"
SPEC = "# Existing product\n\nThe CLI must show an original help message."


class IntakeAdapter:
    def __init__(self, state):
        self.state = state
        self.roles = []
        self.ingested = []

    async def generate(self, request):
        role = request.instructions.split("\n# ", 1)[1].splitlines()[0]
        self.roles.append(role)
        context = json.loads(request.prompt)
        evidence = context["evidence"]
        result = {"summary": role}
        if role == "prd":
            if (
                self.state == "two_sections"
                and "Second behavior" in evidence["source"]["text"]
                and not context["answers"]
            ):
                result["question"] = "Confirm the second behavior?"
                return ModelResponse(
                    content=json.dumps(result), usage=Usage(input_tokens=100, output_tokens=100)
                )
            result["payload"] = {
                "accepted": self.state != "invalid",
                "gaps": ["No valid requirement"] if self.state == "invalid" else [],
                "material_changes": False,
                "summary": "Reviewed the current document",
            }
            if self.state == "ambiguous" and not evidence.get("intent"):
                result["payload"]["ambiguities"] = ["Which help audience is required?"]
        elif role == "intent":
            if not context["answers"]:
                result["question"] = "Who should the help message address?"
            else:
                result["payload"] = {
                    "markdown": "Address the first-time operator.",
                    "confirmed_decisions": ["Address the first-time operator."],
                    "assumptions": [],
                }
        elif role == "ingestion":
            entry = evidence["source"]
            self.ingested.append(entry["text"])
            result["payload"] = {
                "requirements": [
                    {
                        "id": "R1",
                        "statement": "Show the original help message.",
                        "sources": [entry["reference"]],
                        "acceptance": ["The help text is shown."],
                    }
                ],
                "issues": [
                    {
                        "id": "I1",
                        "title": "Show help",
                        "requirement_ids": ["R1"],
                        "dependencies": [],
                    }
                ],
            }
        elif role == "architect":
            result["question"] = "Stop after the ingestion fixture?"
        else:
            raise AssertionError(role)
        return ModelResponse(
            content=json.dumps(result), usage=Usage(input_tokens=100, output_tokens=100)
        )


def setup_intake(tmp_path, monkeypatch, state, *, spec=SPEC):
    settings = Settings(ROOT)
    for role in settings.models.agents:
        settings.models.agents[role] = "qwen-local"
    monkeypatch.setenv("LOCAL_MODEL_ID", "intake-fixture")
    monkeypatch.setenv("LOCAL_CONTEXT_TOKENS", "32768")
    source = tmp_path / "product.md"
    source.write_text(spec, encoding="utf-8")
    root = tmp_path / "worktree"
    root.mkdir()
    Git(root).call("init")
    store = Store(tmp_path / "state")
    adapter = IntakeAdapter(state)

    def new_workflow():
        reopened = Store(tmp_path / "state")
        return Workflow(
            settings, reopened, router=Router(settings, reopened, {"qwen-local": adapter})
        )

    new_workflow().register(PROJECT, root, prd=source)
    return new_workflow, store, adapter


def run(workflow):
    return asyncio.run(workflow().run(PROJECT, planning_only=True))


def approve(workflow, snapshot):
    return workflow().approve(
        PROJECT,
        Approval(
            gate="prd",
            fingerprint=snapshot.pending_fingerprint,
            approved=True,
            actor="fixture-operator",
        ),
    )


def test_mode_a_persists_and_ingests_only_the_approved_revision(tmp_path, monkeypatch):
    workflow, store, adapter = setup_intake(tmp_path, monkeypatch, "valid")
    waiting = run(workflow)
    assert waiting.gate == "prd"
    assert adapter.roles == ["prd"]
    source = store.artifact(PROJECT, "source")
    approved = approve(workflow, waiting)
    if "INGESTION_RECORD.json" not in store.artifact_names(PROJECT):
        pytest.fail("The approved Mode A ingestion record is missing", pytrace=False)
    record = store.artifact(PROJECT, "INGESTION_RECORD.json")
    assert record["original_source"]["sections"] == source
    assert record["confirmed_intent"]["status"] == "as_written"
    assert record["validation"][0]["accepted"] is True
    assert record["approved_revision"]["sections"] == source
    assert record["approval"]["fingerprint"] == waiting.pending_fingerprint
    new_draft = [{**source[0], "text": "An unapproved draft."}]
    store.checkpoint(approved, "fixture_replace_draft", artifacts={"source": new_draft})
    assert run(workflow).stage == "architecture"
    assert adapter.ingested == [source[0]["text"]]
    assert store.artifact(PROJECT, "INGESTION_RECORD.json") == record


def test_ambiguity_invokes_intent_and_requires_resolution(tmp_path, monkeypatch):
    workflow, store, adapter = setup_intake(tmp_path, monkeypatch, "ambiguous")
    waiting = run(workflow)
    if waiting.status != "waiting" or waiting.waiting_agent != "intent":
        pytest.fail("Mode A did not ask the Intent Agent to resolve ambiguity", pytrace=False)
    assert waiting.gate is None
    assert "ingestion" not in adapter.roles
    with pytest.raises(FactoryError, match="active gate"):
        workflow().approve(
            PROJECT, Approval(gate="prd", fingerprint="premature", approved=True, actor="fixture")
        )
    workflow().answer(PROJECT, "First-time operators.")
    waiting = run(workflow)
    assert waiting.gate == "prd"
    approve(workflow, waiting)
    record = store.artifact(PROJECT, "INGESTION_RECORD.json")
    assert record["confirmed_intent"]["intent"]["confirmed_decisions"] == [
        "Address the first-time operator."
    ]
    assert run(workflow).stage == "architecture"


def test_invalid_input_never_reaches_ingestion(tmp_path, monkeypatch):
    workflow, store, adapter = setup_intake(tmp_path, monkeypatch, "invalid")
    result = run(workflow)
    assert result.status == "blocked" and result.gate is None
    assert "ingestion" not in adapter.roles
    assert "INGESTION_RECORD.json" not in store.artifact_names(PROJECT)


def test_approval_rejects_a_draft_changed_after_validation(tmp_path, monkeypatch):
    workflow, store, adapter = setup_intake(tmp_path, monkeypatch, "valid")
    waiting = run(workflow)
    source = store.artifact(PROJECT, "source")
    store.checkpoint(
        waiting, "fixture_replace_draft", artifacts={"source": [{**source[0], "text": "Changed"}]}
    )
    with pytest.raises(FactoryError, match="validated PRD"):
        approve(workflow, waiting)
    assert "INGESTION_RECORD.json" not in store.artifact_names(PROJECT)
    assert "ingestion" not in adapter.roles


def test_mode_a_rejects_a_change_between_validated_sections(tmp_path, monkeypatch):
    workflow, store, adapter = setup_intake(
        tmp_path,
        monkeypatch,
        "two_sections",
        spec=SPEC + "\n\n## Second behavior\n\nShow the version.",
    )
    waiting = run(workflow)
    assert waiting.status == "waiting" and waiting.question == "Confirm the second behavior?"
    assert len(store.artifact(PROJECT, "PRD_VALIDATION.json")) == 1
    source = store.artifact(PROJECT, "source")
    changed = [{**source[0], "text": "An earlier section now contains different requirements."}, source[1]]
    store.checkpoint(waiting, "fixture_change_validated_section", artifacts={"source": changed})
    workflow().answer(PROJECT, "Confirmed.")
    blocked = run(workflow)
    assert blocked.status == "blocked" and blocked.gate is None
    assert "changed during validation" in blocked.stop_reason
    assert len([role for role in adapter.roles if role == "prd"]) == 2
    assert "INGESTION_RECORD.json" not in store.artifact_names(PROJECT)
