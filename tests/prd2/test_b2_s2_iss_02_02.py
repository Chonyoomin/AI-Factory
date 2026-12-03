import json
import runpy
from pathlib import Path

import pytest

from factory.schemas import ModelResponse, Usage

INTAKE = runpy.run_path(str(Path(__file__).with_name("test_b2_s2_iss_02_01.py")))
PROJECT = INTAKE["PROJECT"]
SPEC = """
# CLI outcomes

- REQ-HELP: Show default settings in the help command.
- REQ-VERSION: Show the current version.

Do not display credentials.
Commands must return in one second.
Use accessible output labels.
The help text must show the default value.
"""
SHARED = [
    {"kind": "security", "statement": "Do not display credentials.", "scope": "shared"},
    {"kind": "performance", "statement": "Commands must return in one second.", "scope": "shared"},
    {"kind": "accessibility", "statement": "Use accessible output labels.", "scope": "shared"},
]
LOCAL = {
    "kind": "other",
    "statement": "The help text must show the default value.",
    "scope": "issue",
}


def make_slice_fixture(tmp_path, monkeypatch, *, invalid=None):
    workflow, store, adapter = INTAKE["setup_intake"](tmp_path, monkeypatch, "valid", spec=SPEC)
    initial = adapter.generate

    async def generate(request):
        role = request.instructions.split("\n# ", 1)[1].splitlines()[0]
        context = json.loads(request.prompt)
        evidence = context["evidence"]
        if role == "ingestion":
            source = evidence["source"]
            adapter.ingested.append(source["text"])
            requirements = [
                {
                    "id": f"REQ-{name}",
                    "statement": f"Show {name.lower()}",
                    "sources": [source["reference"]],
                    "acceptance": [f"The CLI displays {name.lower()}."],
                    "constraints": [*SHARED, LOCAL] if name == "HELP" else [],
                }
                for name in ("HELP", "VERSION")
            ]
            issues = [
                {
                    "id": f"I-{name}",
                    "title": f"Show {name.lower()}",
                    "requirement_ids": [f"REQ-{name}"],
                    "dependencies": ["I-HELP"] if name == "VERSION" else [],
                }
                for name in ("HELP", "VERSION")
            ]
            if invalid == "missing":
                requirements = requirements[:1]
                issues = issues[:1]
            elif invalid == "cycle":
                issues[0]["dependencies"] = ["I-VERSION"]
            elif invalid == "duplicate":
                issues[1]["id"] = issues[0]["id"]
            elif invalid == "unknown":
                issues[1]["requirement_ids"] = ["REQ-UNKNOWN"]
            elif invalid == "reference":
                requirements[0]["sources"] = ["unapproved.md section 1"]
            payload = {"requirements": requirements, "issues": issues}
        elif role == "architect":
            payload = {
                "markdown": "CLI",
                "decisions": ["Keep separate commands"],
                "review": "Reviewed",
            }
        elif role == "planner":
            tasks = []
            for name in ("HELP", "VERSION"):
                other = ["T-VERSION"] if invalid == "reverse" and name == "HELP" else []
                tasks.append(
                    {
                        "task_id": f"T-{name}",
                        "objective": f"Deliver {name.lower()}",
                        "requirement_ids": [f"S1-REQ-{name}"],
                        "dependencies": other,
                        "allowed_paths": ["app/", "tests/"],
                        "acceptance_criteria": [f"Exercise the {name.lower()} command."],
                        "validation_commands": [evidence["commands"]["pytest"]],
                    }
                )
            if invalid == "overlap":
                tasks[1]["requirement_ids"].append("S1-REQ-HELP")
                tasks[1]["dependencies"] = ["T-HELP"]
                tasks.append(dict(tasks[0], task_id="T-HELP-DETAILS"))
            payload = {"tasks": tasks}
        else:
            return await initial(request)
        return ModelResponse(
            content=json.dumps({"summary": role, "payload": payload}),
            usage=Usage(input_tokens=100, output_tokens=100),
        )

    adapter.generate = generate
    ready = INTAKE["run"](workflow)
    approved = INTAKE["approve"](workflow, ready)
    return workflow, store, adapter, approved


def test_vertical_issues_and_ordered_tasks_keep_approved_trace_and_constraints(
    tmp_path, monkeypatch
):
    workflow, store, adapter, approved = make_slice_fixture(tmp_path, monkeypatch)
    intake = store.artifact(PROJECT, "INGESTION_RECORD.json")
    store.checkpoint(approved, "fixture_unapproved_draft", artifacts={"source": []})
    plan = INTAKE["run"](workflow)
    if plan.gate != "plan":
        pytest.fail(
            f"Approved vertical issues did not reach planning: {plan.stop_reason}", pytrace=False
        )
    assert adapter.ingested == [intake["approved_revision"]["sections"][0]["text"]]
    issues = {item["id"]: item for item in store.artifact(PROJECT, "ISSUES.json")}
    assert set(issues) == {"S1-I-HELP", "S1-I-VERSION"}
    for issue in issues.values():
        assert issue["outcome"] and issue["prd_references"]
        assert issue["intent_reference"] == "INGESTION_RECORD.json#confirmed_intent"
        assert issue["acceptance_criteria"] and issue["behavioral_tests"]
        assert {scenario["outcome"] for scenario in issue["evaluation_scenarios"]} == {
            "intended",
            "blocked",
        }
        assert issue["boundaries"] and issue["human_intervention"]
    assert issues["S1-I-VERSION"]["dependencies"] == ["S1-I-HELP"]
    trace = store.artifact(PROJECT, "ISSUE_TASK_TRACE.json")
    requirements = trace["requirements"]
    assert requirements["S1-REQ-HELP"]["source"] == issues["S1-I-HELP"]["prd_references"][0]
    assert requirements["S1-REQ-HELP"]["module"] == "S1"
    assert requirements["S1-REQ-HELP"]["issues"] == ["S1-I-HELP"]
    assert trace["intake_approval"] == intake["approval"]["fingerprint"]
    assert trace["intent_reference"] == issues["S1-I-HELP"]["intent_reference"]
    tasks = {task["task_id"]: task for task in store.artifact(PROJECT, "TASKS.json")}
    assert tasks["B1-T-VERSION"]["dependencies"] == ["B1-T-HELP"]
    for name in ("HELP", "VERSION"):
        linkage = trace["tasks"][f"B1-T-{name}"]
        assert linkage["issue_ids"] == [f"S1-I-{name}"]
        constraints = {item["statement"] for item in linkage["constraints"]}
        assert {item["statement"] for item in SHARED} <= constraints
        assert (LOCAL["statement"] in constraints) == (name == "HELP")
        for statement in constraints:
            assert any(
                statement in criterion for criterion in tasks[f"B1-T-{name}"]["acceptance_criteria"]
            )


def test_missing_labeled_approved_requirement_is_reported(tmp_path, monkeypatch):
    workflow, store, _, _ = make_slice_fixture(tmp_path, monkeypatch, invalid="missing")
    state = INTAKE["run"](workflow)
    assert state.status == "blocked" and state.stage == "ingestion"
    if "ISSUE_COVERAGE.json" not in store.artifact_names(PROJECT):
        pytest.fail("The unrepresented approved requirement was not reported", pytrace=False)
    coverage = store.artifact(PROJECT, "ISSUE_COVERAGE.json")
    assert coverage["uncovered"] == ["REQ-VERSION"]
    assert "ISSUE_TASK_TRACE.json" not in store.artifact_names(PROJECT)


@pytest.mark.parametrize("invalid", ["cycle", "duplicate", "unknown", "reference", "reverse"])
def test_issue_reference_and_dependency_errors_block_plan(tmp_path, monkeypatch, invalid):
    workflow, store, _, _ = make_slice_fixture(tmp_path, monkeypatch, invalid=invalid)
    state = INTAKE["run"](workflow)
    assert state.status == "blocked"
    assert state.stage == ("planning" if invalid == "reverse" else "ingestion")
    assert state.gate is None and "ISSUE_TASK_TRACE.json" not in store.artifact_names(PROJECT)



def test_mixed_task_waits_for_other_prerequisite_tasks(tmp_path, monkeypatch):
    workflow, store, _, _ = make_slice_fixture(tmp_path, monkeypatch, invalid="overlap")
    plan = INTAKE["run"](workflow)
    assert plan.gate == "plan"
    tasks = {task["task_id"]: task for task in store.artifact(PROJECT, "TASKS.json")}
    assert tasks["B1-T-VERSION"]["requirement_ids"] == ["S1-REQ-VERSION", "S1-REQ-HELP"]
    assert tasks["B1-T-VERSION"]["dependencies"] == ["B1-T-HELP", "B1-T-HELP-DETAILS"]
