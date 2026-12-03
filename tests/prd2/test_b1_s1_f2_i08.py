import runpy
from pathlib import Path

import pytest

from factory import handoff, schemas
from factory.config import FactoryError
from factory.persistence import fingerprint

TEST_ROOT = Path(__file__).resolve().parent
TRACE = runpy.run_path(str(TEST_ROOT / "test_b1_s1_f2_i07.py"))
FixtureRunner = TRACE["FixtureRunner"]


class AttestedTestRunner(FixtureRunner):
    image = "sha256:" + "a" * 64

    def check(self, workspace):
        return self.image

    def run(self, workspace, command, tool):
        validation = super().run(workspace, command, tool)
        return validation.model_copy(update={"environment": f"docker:{self.image}"})


def test_release_requires_current_evidence_and_matching_operator_approval(tmp_path, monkeypatch):
    _, store, make = TRACE["make_works"](tmp_path, monkeypatch)
    workflow, _, root = make("synthetic-release", limit=8)
    workflow.runner = AttestedTestRunner()
    project, approvals = TRACE["continue_with_approvals"](workflow, "synthetic-release")
    assert project.status == "complete", (project.stage, project.stop_reason)
    assert approvals == ["prd", "plan", "checkpoint", "checkpoint"]
    assert "RELEASE_CANDIDATE.json" in store.artifact_names(project.id)

    bundle = store.artifact(project.id, "RELEASE_CANDIDATE.json")
    assert bundle["revision"] == project.head
    links = {
        "deterministic_validation": "validation",
        "independent_review": "review",
        "observed_functionality": "functional_evaluator",
        "final_recommendation": "final_evaluator",
    }
    for field, phase in links.items():
        link = bundle[field]
        assert link["artifact"] == f"B1-T2-{phase}.json"
        assert link["sha256"] == fingerprint(store.artifact(project.id, link["artifact"]))
    approved = schemas.ReleaseApproval(
        project_id=project.id,
        revision=project.head,
        evidence_fingerprint=fingerprint(bundle),
        actor="fixture-operator",
        approved=True,
    )
    received = []

    def hand_to_test_authority(approval):
        received.append(handoff.verify_release_handoff(workflow, project.id, approval))

    for approval in (
        None,
        approved.model_copy(update={"approved": False}),
        approved.model_copy(update={"actor": " "}),
        approved.model_copy(update={"project_id": "synthetic-other-release"}),
        approved.model_copy(update={"revision": "b" * 40}),
        approved.model_copy(update={"evidence_fingerprint": "c" * 64}),
    ):
        with pytest.raises(FactoryError, match="matching operator approval"):
            hand_to_test_authority(approval)
    assert received == []

    altered = {
        **bundle,
        "deterministic_validation": {**bundle["deterministic_validation"], "sha256": "f" * 64},
    }
    store.checkpoint(
        project, "fixture_alter_manifest", artifacts={"RELEASE_CANDIDATE.json": altered}
    )
    with pytest.raises(FactoryError, match="does not match the approved Git checkpoint"):
        hand_to_test_authority(
            approved.model_copy(update={"evidence_fingerprint": fingerprint(altered)})
        )
    store.checkpoint(
        project, "fixture_restore_manifest", artifacts={"RELEASE_CANDIDATE.json": bundle}
    )
    assert received == []

    validation = links["deterministic_validation"]
    original_validation = store.artifact(project.id, f"B1-T2-{validation}.json")
    review = store.artifact(project.id, "B1-T2-review.json")
    functionality = store.artifact(project.id, "B1-T2-functional_evaluator.json")
    final = store.artifact(project.id, "B1-T2-final_evaluator.json")
    marker = "_B1-T2-functional_evaluator-revision.json"
    modifications = (
        ("B1-T2-validation.json", []),
        ("B1-T2-validation.json", [{**original_validation[0], "exit_code": 1}]),
        ("B1-T2-review.json", {**review, "approved": False}),
        ("B1-T2-functional_evaluator.json", {**functionality, "passed": False}),
        ("B1-T2-final_evaluator.json", {**final, "passed": False}),
        (marker, "d" * 64),
        (marker, None),
        ("B1-T2-checkpoint.json", {"commit": "f" * 40}),
    )
    for key, changed in modifications:
        before = store.artifact(project.id, key)
        store.checkpoint(project, "fixture_replace_evidence", artifacts={key: changed})
        with pytest.raises(FactoryError):
            hand_to_test_authority(approved)
        store.checkpoint(project, "fixture_restore_evidence", artifacts={key: before})
    assert received == []

    saved_checkpoint = store.artifact(project.id, "B1-T2-checkpoint.json")
    store.checkpoint(project, "fixture_malformed_checkpoint", artifacts={"B1-T2-checkpoint.json": {}})
    with pytest.raises(FactoryError, match="does not match the final checkpoint"):
        hand_to_test_authority(approved)
    store.checkpoint(
        project, "fixture_restore_checkpoint", artifacts={"B1-T2-checkpoint.json": saved_checkpoint}
    )
    assert "RELEASE_HANDOFF.json" not in store.artifact_names(project.id)

    workflow.runner.image = "sha256:" + "e" * 64
    with pytest.raises(FactoryError, match="approved Docker image"):
        hand_to_test_authority(approved)
    workflow.runner.image = AttestedTestRunner.image
    assert received == []

    received.append(workflow.handoff_release(project.id, approved))
    receipt = store.artifact(project.id, "RELEASE_HANDOFF.json")
    assert receipt == {"candidate": bundle, "approval": approved.model_dump()}
    assert workflow.handoff_release(project.id, approved).model_dump() == bundle
    assert [item.model_dump() for item in received] == [bundle]
    assert len([record for record in store.records(project.id) if record.kind == "release_handoff_verified"]) == 1
    assert store.get(project.id).head == project.head
    assert (root / "app/__main__.py").is_file()
