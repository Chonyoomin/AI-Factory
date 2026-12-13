from importlib.util import find_spec

import pytest

from factory.config import FactoryError
from factory.persistence import Project, Store


AREAS = ("requirements_coverage", "functional_results", "user_simulation", "regression", "security_findings",
         "execution_compliance", "unresolved_defects", "resources", "release_risks")


@pytest.fixture
def case(tmp_path):
    store = Store(tmp_path / "state")
    workspace = (tmp_path / "workspace").resolve()
    workspace.mkdir()
    head = "b" * 40
    project = Project(id="final-fixture", workspace=str(workspace), branch="refs/heads/fixture", head=head,
                      stage="evaluation", candidate=True, budget_microusd=0)
    artifacts = {f"{area}.json": {"revision": head, "outcome": "recorded", "evidence": [f"observation:{area}"]}
                 for area in AREAS}
    artifacts["mandatory.json"] = {"revision": head, "command": ["python", "-m", "pytest"],
                                    "exit_code": 0, "timed_out": False, "source": "docker:fixture"}
    store.register(project, artifacts)
    return store, project


def test_final_assessment_links_every_area_without_authorizing_release(case):
    assert find_spec("factory.final_evaluation"), "Revision-bound final assessment is missing"
    from factory.final_evaluation import assess_candidate

    store, project = case
    refs = {area: f"{area}.json" for area in AREAS}
    before = (store.get(project.id), store.records(project.id), store.artifact_names(project.id))
    result = assess_candidate(store, project.id, project.head, independent=refs, mandatory=["mandatory.json"])
    assert result["complete"] and set(result["independent"]) == set(AREAS)
    assert result["deterministic"][0]["artifact"] == "mandatory.json"
    assert result["independent"]["regression"]["artifact"] == "regression.json"
    assert result["advisory"] is True and result["promotion_authorized"] is False
    assert before == (store.get(project.id), store.records(project.id), store.artifact_names(project.id))


def test_final_assessment_flags_missing_stale_and_conflicting_evidence(case):
    assert find_spec("factory.final_evaluation"), "Revision-bound final assessment is missing"
    from factory.final_evaluation import assess_candidate

    store, project = case
    store.checkpoint(project, "fixture_incomplete", artifacts={
        "regression.json": {"revision": "c" * 40, "outcome": "passed", "evidence": ["fixture:old"]},
        "risks-other.json": {"revision": project.head, "outcome": "finding", "evidence": ["fixture:conflict"]},
    })
    result = assess_candidate(store, project.id, project.head,
                              independent={"regression": "regression.json", "release_risks": ["release_risks.json", "risks-other.json"]},
                              mandatory=["missing-docker.json"])
    assert not result["complete"] and result["promotion_authorized"] is False
    assert {(item["area"], item["status"]) for item in result["gaps"]} >= {
        ("regression", "stale"), ("release_risks", "conflicting"), ("deterministic", "missing"),
    }


def test_final_assessment_rejects_a_stale_revision_after_pending_changes(case):
    assert find_spec("factory.final_evaluation"), "Revision-bound final assessment is missing"
    from factory.final_evaluation import assess_candidate

    store, project = case
    with pytest.raises(FactoryError, match="candidate revision"):
        assess_candidate(store, project.id, "c" * 40, independent={}, mandatory=[])
    project.inventory = {"src/changed.py": "e" * 64}
    store.checkpoint(project, "fixture_pending_change")
    with pytest.raises(FactoryError, match="candidate revision"):
        assess_candidate(store, project.id, project.head, independent={}, mandatory=[])
    assert "approval-checkpoint.json" not in store.artifact_names(project.id)
