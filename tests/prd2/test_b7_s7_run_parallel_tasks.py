import asyncio
import subprocess
from pathlib import Path

import pytest

from factory.config import FactoryError, Settings
from factory.orchestration import Workflow
from factory.persistence import Store, fingerprint
from factory.schemas import Plan


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def fixture(tmp_path, second_scope="src/second.txt", *, dependency=False, capacity=2):
    settings = Settings(Path(__file__).resolve().parents[2])
    model = settings.models.agents["coder"]
    settings.models.models[model] = settings.models.models[model].model_copy(update={"concurrency": capacity})
    store = Store(tmp_path / "state")
    repo = tmp_path / "project"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    (repo / "README.md").write_text("parallel fixture", encoding="utf-8")
    git(repo, "add", "README.md")
    git(repo, "-c", "user.name=Fixture", "-c", "user.email=fixture@localhost", "commit", "-m", "base")
    flow = Workflow(settings, store)
    project = flow.register("fixture", repo)
    tasks = [("first", "src/first.txt", []), ("second", second_scope, ["before"] if dependency else [])]
    if dependency:
        tasks.append(("before", "src/before.txt", []))
    command = settings.security.commands["pytest"].argv
    plan = Plan.model_validate({"tasks": [
        {"task_id": name, "requirement_ids": ["REQ"], "objective": "Edit one fixture path",
         "acceptance_criteria": ["Keep task paths separate"], "dependencies": deps,
         "allowed_paths": [path, f"tests/test_{name}.py"], "validation_commands": [command]}
        for name, path, deps in tasks
    ]})
    store.checkpoint(project, "fixture_plan", artifacts={"source": [], "architecture.json": {},
                                                        "TASKS.json": plan.model_dump()["tasks"]})
    store.checkpoint(project, "fixture_approval", artifacts={"approval-plan.json": {
        "gate": "plan", "approved": True, "actor": "Fixture operator",
        "fingerprint": fingerprint(flow._plan_fingerprint(project, plan)),
    }})
    assert callable(getattr(flow, "run_parallel_tasks", None)), "The parallel execution driver is missing"
    records = {name: flow.prepare_task_worktree(project.id, name) for name in ("first", "second")}
    return flow, store, repo, records


def test_worktrees_execute_concurrently_and_release_reservations(tmp_path):
    flow, _, repo, records = fixture(tmp_path)
    arrived = set()
    barrier = asyncio.Event()

    async def execute(task, write):
        arrived.add(task.task_id)
        if len(arrived) == 2:
            barrier.set()
        await asyncio.wait_for(barrier.wait(), 1)
        if task.task_id == "first":
            with pytest.raises(FactoryError):
                write("src/second.txt", "conflicting write", None)
        write(f"src/{task.task_id}.txt", task.task_id, None)

    result = asyncio.run(flow.run_parallel_tasks("fixture", ["first", "second"], execute))
    assert result == {"first": "completed", "second": "completed"}
    for name, record in records.items():
        worktree = Path(record.worktree)
        assert (worktree / f"src/{name}.txt").read_text() == name
        assert not (worktree / f"src/{'first' if name == 'second' else 'second'}.txt").exists()
    assert not (repo / "src").exists()

    async def verify_released(task, write):
        assert task.task_id == "first"

    assert asyncio.run(flow.run_parallel_tasks("fixture", ["first"], verify_released)) == {"first": "completed"}


@pytest.mark.parametrize("reason", ["dependency", "scope", "capacity", "budget", "workspace"])
def test_admission_checks_each_requirement_independently(tmp_path, reason):
    flow, store, _, records = fixture(
        tmp_path, "src/first.txt" if reason == "scope" else "src/second.txt",
        dependency=reason == "dependency", capacity=1 if reason == "capacity" else 2,
    )
    if reason == "budget":
        store.set_budget_limit("project", "fixture", "tokens", 1)
    if reason == "workspace":
        project = store.get("fixture")
        bad = records["second"].model_copy(update={"worktree": records["first"].worktree})
        store.checkpoint(project, "fixture_alias", artifacts={"second-worktree.json": bad.model_dump()})
    invoked = []

    async def execute(task, write):
        invoked.append(task.task_id)

    result = asyncio.run(flow.run_parallel_tasks(
        "fixture", ["first", "second"], execute, budget={"tokens": 1},
    ))
    assert result == {"first": "completed", "second": reason}
    assert invoked == ["first"]


def test_error_releases_reservation(tmp_path):
    flow, store, _, _ = fixture(tmp_path, capacity=1)
    store.set_budget_limit("project", "fixture", "tokens", 1)

    async def fail(task, write):
        raise RuntimeError("fixture task exits early")

    with pytest.raises(RuntimeError, match="early"):
        asyncio.run(flow.run_parallel_tasks("fixture", ["first"], fail, budget={"tokens": 1}))

    async def succeed(task, write):
        assert task.task_id == "second"

    assert asyncio.run(flow.run_parallel_tasks(
        "fixture", ["second"], succeed, budget={"tokens": 1},
    )) == {"second": "completed"}
