import asyncio
import inspect
import json
import runpy
from pathlib import Path

import pytest

from factory.cli import parser
from factory.config import FactoryError
from factory.models import Router
from factory.orchestration import Workflow
from factory.persistence import Store
from factory.schemas import Approval, ModelResponse, Usage
from factory.security import Git

INTAKE = runpy.run_path(str(Path(__file__).with_name("test_b2_s2_iss_02_01.py")))
PROJECT = INTAKE["PROJECT"]
ORIGINAL = "# Help behavior\n\nShow help only with --help."
CHANGED = "# Help behavior\n\nShow help on an empty invocation and with --help."
MATERIAL = "Show help even when the operator provides no arguments."
CLARIFICATION = "In prose, call the help text the help screen."


class SupplementAdapter(INTAKE["IntakeAdapter"]):
    def __init__(self, material):
        super().__init__("valid")
        self.material = material
        self.reconciled = []

    async def generate(self, request):
        role = request.instructions.split("\n# ", 1)[1].splitlines()[0]
        evidence = json.loads(request.prompt)["evidence"]
        source = evidence.get("source")
        if role != "prd" or not isinstance(source, dict) or "supplement" not in source:
            return await super().generate(request)
        self.roles.append(role)
        self.reconciled.append(source)
        return ModelResponse(
            content=json.dumps({
                "summary": "Reconciled the supplied instructions",
                "payload": {
                    "accepted": True,
                    "gaps": ["The empty invocation conflicts with the original --help-only behavior."]
                    if self.material else [],
                    "material_changes": self.material,
                    "summary": "Behavioral conflict" if self.material else "Terminology clarification",
                    "proposed_markdown": CHANGED if self.material else None,
                },
            }),
            usage=Usage(input_tokens=100, output_tokens=100),
        )


def register_supplement(tmp_path, monkeypatch, material):
    if "supplement" not in inspect.signature(Workflow.register).parameters:
        pytest.fail("Mode C intake cannot accept supplemental instructions", pytrace=False)
    settings = INTAKE["Settings"](INTAKE["ROOT"])
    for role in settings.models.agents:
        settings.models.agents[role] = "qwen-local"
    monkeypatch.setenv("LOCAL_MODEL_ID", "supplement-fixture")
    monkeypatch.setenv("LOCAL_CONTEXT_TOKENS", "32768")
    root = tmp_path / "candidate"
    root.mkdir()
    Git(root).call("init")
    document = tmp_path / "existing.md"
    document.write_text(ORIGINAL, encoding="utf-8")
    store = Store(tmp_path / "state")
    adapter = SupplementAdapter(material)
    workflow = Workflow(settings, store, router=Router(settings, store, {"qwen-local": adapter}))
    workflow.register(PROJECT, root, prd=document, supplement=MATERIAL if material else CLARIFICATION)
    return workflow, store, adapter, document


def run(workflow):
    return asyncio.run(workflow.run(PROJECT, planning_only=True))


def test_material_conflict_waits_for_exact_approval_and_pins_both_sources(tmp_path, monkeypatch):
    workflow, store, adapter, doc = register_supplement(tmp_path, monkeypatch, True)
    waiting = run(workflow)
    assert waiting.gate == "prd" and not adapter.ingested
    assert len(adapter.reconciled) == 1
    assert doc.read_text(encoding="utf-8") == ORIGINAL
    assert "INGESTION_RECORD.json" not in store.artifact_names(PROJECT)
    conflicts = store.artifact(PROJECT, "SUPPLEMENT_ASSESSMENT.json")
    assert conflicts[0]["material_changes"] and conflicts[0]["gaps"]
    draft = store.artifact(PROJECT, "source")
    assert draft[0]["text"] == CHANGED
    with pytest.raises(FactoryError, match="Approval does not match"):
        workflow.approve(PROJECT, Approval(
            gate="prd", fingerprint="0" * 64, approved=True, actor="fixture-operator",
        ))
    assert not adapter.ingested
    approved = INTAKE["approve"](lambda: workflow, waiting)
    record = store.artifact(PROJECT, "INGESTION_RECORD.json")
    assert record["original_source"]["sections"][0]["text"] == ORIGINAL
    assert record["original_source"]["supplement"] == MATERIAL
    assert record["original_source"]["assessment"] == conflicts
    assert record["confirmed_intent"]["status"] == "as_written"
    assert record["validation"][0]["accepted"]
    assert record["approved_revision"]["sections"][0]["text"] == CHANGED
    store.checkpoint(approved, "fixture_unapproved_draft", artifacts={
        "source": [{**draft[0], "text": "Discard the originally approved behavior."}],
    })
    run(workflow)
    assert adapter.ingested == [CHANGED]
    assert doc.read_text(encoding="utf-8") == ORIGINAL


def test_non_material_supplement_uses_only_normal_prd_approval(tmp_path, monkeypatch):
    workflow, store, adapter, doc = register_supplement(tmp_path, monkeypatch, False)
    waiting = run(workflow)
    assert waiting.gate == "prd" and not adapter.ingested
    assessment = store.artifact(PROJECT, "SUPPLEMENT_ASSESSMENT.json")
    assert not assessment[0]["material_changes"]
    INTAKE["approve"](lambda: workflow, waiting)
    run(workflow)
    record = store.artifact(PROJECT, "INGESTION_RECORD.json")
    assert record["original_source"]["supplement"] == CLARIFICATION
    assert record["approved_revision"]["sections"][0]["text"] == ORIGINAL
    assert adapter.ingested == [ORIGINAL]
    assert doc.read_text(encoding="utf-8") == ORIGINAL


def test_create_accepts_document_and_supplement_at_the_cli(tmp_path):
    cli = parser()
    try:
        args = cli.parse_args([
            "project", "create", PROJECT, "--workspace", str(tmp_path),
            "--prd", "existing.md", "--supplement", MATERIAL,
        ])
    except SystemExit:
        pytest.fail("The CLI cannot accept supplemental instructions with a PRD", pytrace=False)
    assert args.supplement == MATERIAL and args.prd == Path("existing.md")
