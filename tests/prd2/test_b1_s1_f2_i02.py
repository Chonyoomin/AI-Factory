import asyncio
import json
from pathlib import Path

import pytest

from factory.config import FactoryError, Settings
from factory.models import Router
from factory.orchestration import Workflow
from factory.persistence import Store, fingerprint
from factory.schemas import Approval, ModelResponse
from factory.security import Git

REPO = Path(__file__).resolve().parents[2]
SPEC = "# Fixture CLI\n\nProvide a help command."


class IntakeFixture:
    def __init__(self):
        self.roles = []

    async def generate(self, request):
        role = request.instructions.split("\n# ", 1)[1].splitlines()[0]
        self.roles.append(role)
        frame = json.loads(request.prompt)
        result = {"summary": f"Fixture {role}", "payload": {}}
        if role == "intent":
            result["payload"] = {
                "markdown": "A CLI with help",
                "confirmed_decisions": [],
                "assumptions": [],
            }
        elif role == "prd":
            generated = "intent" in frame["evidence"] and "source" not in frame["evidence"]
            result["payload"] = {
                "accepted": True,
                "gaps": [],
                "material_changes": False,
                "summary": "Fixture validation",
                "proposed_markdown": SPEC if generated else None,
            }
        elif role == "ingestion":
            result["payload"] = {
                "requirements": [
                    {
                        "id": "R1",
                        "statement": "Provide help",
                        "acceptance": ["Help succeeds"],
                        "sources": [frame["evidence"]["source"]["reference"]],
                    }
                ],
                "issues": [
                    {"id": "I1", "title": "CLI help", "requirement_ids": ["R1"], "dependencies": []}
                ],
            }
        elif role == "architect":
            result["question"] = "Wait at the architecture boundary"
        else:
            pytest.fail(f"Unexpected stage in intake fixture: {role}", pytrace=False)
        return ModelResponse(content=json.dumps(result))


@pytest.fixture
def intake(tmp_path, monkeypatch):
    settings = Settings(REPO)
    for role in settings.models.agents:
        settings.models.agents[role] = "qwen-local"
    monkeypatch.setenv("LOCAL_MODEL_ID", "synthetic-fixture")
    monkeypatch.setenv("LOCAL_CONTEXT_TOKENS", "32768")
    workspace = tmp_path / "candidate"
    workspace.mkdir()
    Git(workspace).call("init")
    store = Store(tmp_path / "state")
    adapter = IntakeFixture()
    workflow = Workflow(settings, store, router=Router(settings, store, {"qwen-local": adapter}))
    return workspace, store, adapter, workflow


def plan(workflow):
    return asyncio.run(workflow.run("intake", planning_only=True))


@pytest.mark.parametrize("origin", ["prompt", "document"])
def test_intake_records_approved_source_verdict_and_vertical_mapping(intake, tmp_path, origin):
    workspace, store, adapter, workflow = intake
    source = tmp_path / "product.md"
    source.write_text(SPEC, encoding="utf-8")
    original = source.read_bytes()
    request = "Build a CLI with help"
    inputs = {"prompt": request} if origin == "prompt" else {"prd": source}
    workflow.register("intake", workspace, **inputs)
    waiting = plan(workflow)
    assert waiting.status == "waiting" and waiting.gate == "prd"
    sections = store.artifact("intake", "source")
    validation = store.artifact("intake", "PRD_VALIDATION.json")
    assert validation[0]["accepted"] is True
    assert "ingestion" not in adapter.roles
    workflow.approve(
        "intake",
        Approval(
            gate="prd",
            fingerprint=waiting.pending_fingerprint,
            approved=True,
            actor="fixture-operator",
        ),
    )
    planned = plan(workflow)
    assert planned.stage == "architecture" and planned.question
    assert source.read_bytes() == original
    assert store.artifact("intake", "source") == sections
    assert store.artifact("intake", "PRD_VALIDATION.json") == validation
    assert "INTAKE_PROVENANCE.json" in store.artifact_names("intake")
    trace = store.artifact("intake", "INTAKE_PROVENANCE.json")
    assert trace["origin"] == origin
    assert trace["approved_prd_fingerprint"] == fingerprint(sections)
    assert trace["validation_fingerprint"] == fingerprint(validation)
    assert trace["requirement_issues"] == {"S1-R1": ["S1-I1"]}
    if origin == "prompt":
        assert trace["request_fingerprint"] == fingerprint(request)
        assert trace["intent_fingerprint"] == fingerprint(store.artifact("intake", "intent.json"))
    else:
        assert trace["request_fingerprint"] is None
        assert trace["intent_fingerprint"] is None
    assert any(
        record.kind == "skill"
        and record.data.get("agent") == "ingestion"
        and record.data.get("skill") == "prd-to-issues"
        for record in store.records("intake")
    )


def test_intake_preserves_source_and_blocks_stale_approval(intake, tmp_path):
    workspace, store, adapter, workflow = intake
    source = tmp_path / "product.md"
    source.write_text(SPEC, encoding="utf-8")
    replacement = tmp_path / "replacement.md"
    replacement.write_text("# Different requirements", encoding="utf-8")
    workflow.register("intake", workspace, prd=source)
    first = plan(workflow)
    with pytest.raises(FactoryError, match="active gate"):
        workflow.approve(
            "intake",
            Approval(
                gate="prd",
                fingerprint="stale",
                approved=True,
                actor="fixture-operator",
            ),
        )
    with pytest.raises(FactoryError, match="fresh registration"):
        workflow.attach("intake", replacement, [])
    assert plan(workflow).pending_fingerprint == first.pending_fingerprint
    assert not {"ingestion", "architect"} & set(adapter.roles)
    assert store.artifact("intake", "source")[0]["source"] == "product.md"
    assert source.read_text(encoding="utf-8") == SPEC
