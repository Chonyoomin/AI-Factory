import json
import runpy
from pathlib import Path

import pytest

from factory.config import FactoryError
from factory.models import Router
from factory.orchestration import Workflow
from factory.persistence import Store
from factory.schemas import Approval, ModelResponse, Usage
from factory.security import Git

INTAKE = runpy.run_path(str(Path(__file__).with_name("test_b2_s2_iss_02_01.py")))
PROJECT = INTAKE["PROJECT"]
PROMPT = "Build a CLI help screen for a new operator."
CONFIRMED = "Address the first-time operator."
SUBSTITUTE = "Address the administrator instead."


class PromptAdapter(INTAKE["IntakeAdapter"]):
    def __init__(self, state, *, pause_author=False):
        super().__init__(state)
        self.author_inputs = []
        self.validation_inputs = []
        self.pause_author = pause_author

    async def generate(self, request):
        role = request.instructions.split("\n# ", 1)[1].splitlines()[0]
        evidence = json.loads(request.prompt)["evidence"]
        if role != "prd":
            return await super().generate(request)
        if "source" in evidence:
            self.validation_inputs.append(evidence.get("intent"))
            return await super().generate(request)
        self.roles.append(role)
        intent = evidence["intent"]
        self.author_inputs.append(intent)
        frame = {"summary": "Prompt author fixture"}
        if self.pause_author and len(self.author_inputs) == 1:
            frame["question"] = "Continue with this confirmed scope?"
        else:
            behavior = intent["markdown"] if isinstance(intent, dict) else intent
            frame["payload"] = {
                "accepted": True,
                "gaps": [],
                "material_changes": False,
                "summary": "Formalized the confirmed intent",
                "proposed_markdown": f"# CLI help\n\n{behavior}",
            }
        return ModelResponse(
            content=json.dumps(frame), usage=Usage(input_tokens=100, output_tokens=100)
        )


def register_prompt(tmp_path, monkeypatch, *, state="valid", pause_author=False):
    settings = INTAKE["Settings"](INTAKE["ROOT"])
    for role in settings.models.agents:
        settings.models.agents[role] = "qwen-local"
    monkeypatch.setenv("LOCAL_MODEL_ID", "prompt-intake-fixture")
    monkeypatch.setenv("LOCAL_CONTEXT_TOKENS", "32768")
    root = tmp_path / "candidate"
    root.mkdir()
    Git(root).call("init")
    store = Store(tmp_path / "state")
    adapter = PromptAdapter(state, pause_author=pause_author)

    def workflow():
        reopened = Store(tmp_path / "state")
        return Workflow(
            settings, reopened, router=Router(settings, reopened, {"qwen-local": adapter})
        )

    workflow().register(PROJECT, root, prompt=PROMPT)
    return workflow, store, adapter


def confirm_intent(workflow):
    interview = INTAKE["run"](workflow)
    assert interview.status == "waiting" and interview.stage == "intent"
    assert interview.question
    workflow().answer(PROJECT, CONFIRMED)
    return INTAKE["run"](workflow)


def test_prompt_intake_seals_confirmed_intent_across_authoring_resume(tmp_path, monkeypatch):
    workflow, store, adapter = register_prompt(tmp_path, monkeypatch, pause_author=True)
    authoring = confirm_intent(workflow)
    assert authoring.status == "waiting" and authoring.stage == "prd" and authoring.gate is None
    forged = {"markdown": SUBSTITUTE, "confirmed_decisions": [SUBSTITUTE], "assumptions": []}
    store.checkpoint(authoring, "fixture_unapproved_changes", artifacts={
        "request": SUBSTITUTE, "INTENT.md": SUBSTITUTE, "intent.json": forged,
    })
    workflow().answer(PROJECT, "Use the scope confirmed during the interview.")
    pending = INTAKE["run"](workflow)
    assert pending.gate == "prd" and not adapter.ingested
    approved = INTAKE["approve"](workflow, pending)
    snapshot = store.artifact(PROJECT, "INGESTION_RECORD.json")
    assert snapshot["original_source"]["request"] == PROMPT
    assert snapshot["confirmed_intent"]["intent"]["confirmed_decisions"] == [CONFIRMED]
    assert snapshot["validation"][0]["accepted"]
    assert snapshot["approval"]["fingerprint"] == pending.pending_fingerprint
    original_section = snapshot["approved_revision"]["sections"][0]
    assert CONFIRMED in original_section["text"] and SUBSTITUTE not in original_section["text"]
    assert adapter.validation_inputs[0]["confirmed_decisions"] == [CONFIRMED]
    store.checkpoint(approved, "fixture_later_draft", artifacts={
        "source": [{**original_section, "text": SUBSTITUTE}], "PRD.md": SUBSTITUTE,
    })
    INTAKE["run"](workflow)
    assert adapter.ingested == [original_section["text"]]
    assert store.artifact(PROJECT, "INGESTION_RECORD.json") == snapshot
    calls = [
        record.data["agent"] for record in store.records(PROJECT) if record.kind == "skill"
    ]
    assert calls.index("intent") < calls.index("prd") < calls.index("ingestion")
    for role, skill in (("intent", "grill-me"), ("prd", "write-a-prd"), ("ingestion", "prd-to-issues")):
        assert skill in workflow().settings.skills.agents[role]


@pytest.mark.parametrize("reject", ["validation", "operator"])
def test_prompt_intake_cannot_bypass_specification_approval(tmp_path, monkeypatch, reject):
    workflow, store, adapter = register_prompt(
        tmp_path, monkeypatch, state="invalid" if reject == "validation" else "valid"
    )
    status = confirm_intent(workflow)
    if reject == "operator":
        assert status.gate == "prd"
        status = workflow().approve(
            PROJECT, Approval(gate="prd", fingerprint=status.pending_fingerprint,
                              approved=False, actor="fixture-operator"),
        )
    assert status.status == "blocked"
    assert "INGESTION_RECORD.json" not in store.artifact_names(PROJECT)
    assert not adapter.ingested and "ingestion" not in adapter.roles


@pytest.mark.parametrize("prompt", ["", " \t\n"])
def test_blank_prompt_is_rejected_before_registration(tmp_path, monkeypatch, prompt):
    workflow, store, _ = register_prompt(tmp_path, monkeypatch)
    root = tmp_path / "empty-prompt-candidate"
    root.mkdir()
    Git(root).call("init")
    with pytest.raises(FactoryError, match="must contain instructions"):
        workflow().register("blank-prompt", root, prompt=prompt)
    assert store.artifact_names("blank-prompt") == []
