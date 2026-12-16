import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from factory import handoff
from factory.config import FactoryError
from factory.persistence import fingerprint
from factory.schemas import ReleaseApproval
from factory.security import Git, digest

ARTIFACT = "app/__main__.py"
INSTALL = (
    "python", "-I", "-S", "-B", "-c",
    "from pathlib import Path; Path('../installed/cli.py').write_bytes(Path('app/__main__.py').read_bytes())",
)
RUN = ("python", "-I", "-S", "-B", "../installed/cli.py", "--version")


@pytest.fixture
def completed_product(tmp_path, monkeypatch):
    fixture = runpy.run_path(str(Path(__file__).with_name("test_b1_s1_f2_i08.py")))
    trace = fixture["TRACE"]
    _, store, make = trace["make_works"](tmp_path, monkeypatch)
    workflow, _, workspace = make("standalone-fixture", limit=8)
    workflow.runner = fixture["AttestedTestRunner"]()
    project, _ = trace["continue_with_approvals"](workflow, "standalone-fixture")
    assert project.status == "complete", project.stop_reason
    candidate = store.artifact(project.id, handoff.RELEASE_ARTIFACT)
    approval = ReleaseApproval(
        project_id=project.id, revision=project.head, evidence_fingerprint=fingerprint(candidate),
        actor="fixture-operator", approved=True,
    )
    return workflow, workspace, approval


def test_approved_handoff_installs_and_runs_without_factory(tmp_path, completed_product):
    workflow, workspace, approval = completed_product
    assert callable(getattr(handoff, "export_product_handoff", None)), "Standalone handoff is missing"
    bundle = tmp_path / "delivery"
    installed = tmp_path / "installed"
    installed.mkdir()
    git = Git(workspace)
    before = git.call("show-ref")
    receipt = handoff.export_product_handoff(
        workflow, approval.project_id, approval, bundle, artifacts=(ARTIFACT,), install=INSTALL, run=RUN,
    )
    assert json.loads((bundle / "DELIVERY.json").read_text(encoding="utf-8")) == receipt
    assert receipt["revision"] == approval.revision
    assert receipt["artifacts"] == {ARTIFACT: digest(git.call("show", f"{approval.revision}:{ARTIFACT}"))}
    assert {path.relative_to(bundle).as_posix() for path in bundle.rglob("*") if path.is_file()} == {
        ARTIFACT, "DELIVERY.json",
    }
    assert list(installed.iterdir()) == []
    assert git.call("show-ref") == before
    assert git.call("remote").strip() == b""
    assert workflow.store.artifact(approval.project_id, handoff.RELEASE_HANDOFF)["approval"] == approval.model_dump()

    # Ignore environment, site packages, and the checkout in every product process.
    def execute(command, cwd):
        return subprocess.run(
            [sys.executable, *command[1:]], cwd=cwd, env={}, check=True,
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()

    assert execute(receipt["install"], bundle) == ""
    (bundle / ARTIFACT).unlink()
    assert execute(receipt["run"], bundle) == "1.0"
    assert execute(
        ("python", "-I", "-S", "-B", "-c",
         "import importlib.util; assert importlib.util.find_spec('factory') is None"),
        installed,
    ) == ""


def test_handoff_rejects_unapproved_or_invalid_exports(tmp_path, completed_product):
    workflow, workspace, approval = completed_product
    assert callable(getattr(handoff, "export_product_handoff", None)), "Standalone handoff is missing"
    bundle = tmp_path / "delivery"

    def export(value, files, destination=bundle):
        return handoff.export_product_handoff(
            workflow, approval.project_id, value, destination, artifacts=files, install=INSTALL, run=RUN,
        )

    with pytest.raises(FactoryError, match="matching operator approval"):
        export(None, (ARTIFACT,))
    assert handoff.RELEASE_HANDOFF not in workflow.store.artifact_names(approval.project_id)
    for files in (
        ("../" + ARTIFACT,), (ARTIFACT, ARTIFACT), (ARTIFACT, "missing.py"), (".git/config",), ("app",),
    ):
        with pytest.raises(FactoryError):
            export(approval, files)
        assert not bundle.exists()
    with pytest.raises(FactoryError):
        export(approval, (ARTIFACT,), workspace / "delivery")
    bundle.mkdir()
    (bundle / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(FactoryError):
        export(approval, (ARTIFACT,))
    assert [path.name for path in bundle.iterdir()] == ["keep.txt"]
