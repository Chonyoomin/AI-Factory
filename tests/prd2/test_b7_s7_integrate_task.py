from pathlib import Path
from subprocess import check_output

import pytest

from factory.config import FactoryError, Settings
from factory.orchestration import Workflow
from factory.persistence import Store, fingerprint
from factory.schemas import Approval, Plan


def git(repo, *args):
    return check_output(["git", "-C", str(repo), *args], text=True).strip()


def head(repo):
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def projects(tmp_path):
    settings = Settings(Path(__file__).resolve().parents[2])
    store = Store(tmp_path / "state")
    flow = Workflow(settings, store)
    repos = []
    for name in ("one", "two"):
        repo = tmp_path / name
        repo.mkdir()
        git(repo, "init", "-b", "main")
        git(repo, "config", "user.name", "Tester")
        git(repo, "config", "user.email", "tester@localhost")
        (repo / "src").mkdir()
        (repo / "src/item.txt").write_text(name)
        git(repo, "add", "src/item.txt")
        git(repo, "commit", "-m", "base")
        project = flow.register(name, repo)
        plan = Plan.model_validate({"tasks": [
            {"task_id": task, "requirement_ids": ["REQ"], "objective": "Edit the fixture",
             "acceptance_criteria": ["Keep repositories separate"], "dependencies": [],
             "allowed_paths": ["src/item.txt"], "validation_commands": [settings.security.commands["pytest"].argv]}
            for task in ("a", "b")
        ]})
        store.checkpoint(project, "fixture_plan", artifacts={"source": [], "architecture.json": {},
                                                            "TASKS.json": plan.model_dump()["tasks"]})
        approval = {"gate": "plan", "approved": True, "actor": "Fixture operator",
                    "fingerprint": fingerprint(flow._plan_fingerprint(project, plan))}
        store.checkpoint(project, "fixture_approval", artifacts={"approval-plan.json": approval})
        repos.append(repo)
    return flow, *repos


def test_task_isolation(projects):
    flow, one, two = projects
    assert callable(getattr(flow, "prepare_task_worktree", None))
    tasks = [flow.prepare_task_worktree(p, t) for p, t in [("one", "a"), ("one", "b"), ("two", "a")]]
    assert len({task.checkpoint_id for task in tasks}) == 3
    paths = [Path(task.worktree) for task in tasks]
    assert len(set(paths + [one, two])) == 5
    assert len({git(path, "branch", "--show-current") for path in paths} - {"main", ""}) == 3
    assert [(path / "src/item.txt").read_text() for path in paths] == ["one", "one", "two"]
    assert flow.prepare_task_worktree("one", "a") == tasks[0]
    with pytest.raises(FactoryError):
        flow.prepare_task_worktree("two", "unplanned")


def test_reconcile_and_recover(projects):
    flow, one, two = projects
    for method in ("prepare_task_worktree", "checkpoint_task_worktree", "integrate_task", "rollback_task"):
        assert callable(getattr(flow, method, None))
    base, other = head(one), head(two)
    foreign = flow.prepare_task_worktree("two", "a")
    foreign_path = Path(foreign.worktree)
    (foreign_path / "src/item.txt").write_text("separate")
    git(foreign_path, "commit", "-am", "separate task")
    for key in ("a", "b"):
        task = flow.prepare_task_worktree("one", key)
        workspace = Path(task.worktree)
        (workspace / "src/item.txt").write_text(key)
        git(workspace, "commit", "-am", key)
        with pytest.raises(FactoryError):
            flow.integrate_task("one", key)
        approval = Approval(gate="checkpoint", approved=True, actor="Fixture operator", fingerprint=fingerprint({
            "checkpoint_id": task.checkpoint_id, "head": head(workspace),
        }))
        with pytest.raises(FactoryError, match="approval"):
            flow.checkpoint_task_worktree("two", "a", approval)
        flow.checkpoint_task_worktree("one", key, approval)
    with pytest.raises(FactoryError, match="approved task checkpoint"):
        flow.integrate_task("two", "a")
    assert head(one) == base
    flow.integrate_task("one", "a")
    merged = head(one)
    assert merged != base and (one / "src/item.txt").read_text() == "a"
    assert flow.integrate_task("one", "b").conflict
    assert head(one) == merged
    (one / "unrelated").write_text("keep")
    git(one, "add", "unrelated")
    git(one, "commit", "-m", "unrelated")
    unrelated = head(one)
    flow.rollback_task("one", "a")
    assert git(one, "rev-parse", "HEAD^") == unrelated
    assert (one / "src/item.txt").read_text() == "one"
    assert (one / "unrelated").read_text() == "keep"
    assert head(two) == other
    assert "release" not in git(one, "for-each-ref", "--format=%(refname)")


def test_integration_rejects_target_rename_outside_task_scope(projects):
    flow, one, _ = projects
    task = flow.prepare_task_worktree("one", "a")
    workspace = Path(task.worktree)
    (workspace / "src/item.txt").write_text("proposed")
    git(workspace, "commit", "-am", "approved edit")
    approval = Approval(gate="checkpoint", approved=True, actor="Fixture operator", fingerprint=fingerprint({
        "checkpoint_id": task.checkpoint_id, "head": head(workspace),
    }))
    flow.checkpoint_task_worktree("one", "a", approval)
    git(one, "mv", "src/item.txt", "src/elsewhere.txt")
    git(one, "commit", "-m", "target-only rename")
    target = head(one)
    with pytest.raises(FactoryError, match="approved scope"):
        flow.integrate_task("one", "a")
    assert head(one) == target
    assert (one / "src/elsewhere.txt").read_text() == "one"
