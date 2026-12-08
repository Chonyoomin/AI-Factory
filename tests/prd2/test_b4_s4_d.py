"""B4-S4-D: durable, project-scoped, deterministic memory with a replaceable backend."""

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

PROJECT_KINDS = {
    "requirement": "confirmed requirement alpha login must use sso",
    "prd": "approved prd alpha factory memory store",
    "decision": "decision alpha use sqlite for bootstrap memory",
    "interface": "interface alpha Store.search_memory contract",
    "convention": "convention alpha snake case module names",
    "dependency": "dependency alpha pyyaml for configs",
    "limitation": "limitation alpha no semantic search yet",
    "feature": "completed feature alpha doctor command",
}

HISTORY_KINDS = {
    "failure_signature": "failure signature alpha KeyError task_id in handoff",
    "attempt": "attempt alpha retried handoff parse",
    "fix": "successful fix alpha default task_id to None",
    "review_finding": "review finding alpha missing close on store",
    "regression": "regression alpha ordering changed after restart",
    "routing": "effective routing setting alpha coder uses large model",
}

ALL_KINDS = {**PROJECT_KINDS, **HISTORY_KINDS}


def _need(module_name, attr):
    try:
        module = __import__(module_name, fromlist=[attr])
    except Exception as exc:  # pragma: no cover - reported as behavioral failure
        pytest.fail(f"cannot import {module_name}: {exc}", pytrace=False)
    value = getattr(module, attr, None)
    if value is None:
        pytest.fail(f"{module_name}.{attr} is missing", pytrace=False)
    return value


def _store_cls():
    return _need("factory.persistence", "Store")


def _record(kind, source_id, text, task_id=None):
    MemoryRecord = _need("factory.schemas", "MemoryRecord")
    return MemoryRecord(kind=kind, source_id=source_id, text=text, task_id=task_id)


def _query(text="", kinds=None, limit=20):
    MemoryQuery = _need("factory.schemas", "MemoryQuery")
    return MemoryQuery(text=text, kinds=list(kinds or []), limit=limit)


def _open(state_dir):
    store = _store_cls()(state_dir)
    for name in ("put_memory", "search_memory"):
        if not callable(getattr(store, name, None)):
            pytest.fail(f"Store.{name} is missing", pytrace=False)
    return store


def _close(store):
    close = getattr(store, "close", None)
    if callable(close):
        close()


def _key(result):
    return (result.kind, result.source_id, result.text, getattr(result, "task_id", None))


def _seed(store, project_id, prefix=""):
    for index, (kind, text) in enumerate(sorted(ALL_KINDS.items())):
        store.put_memory(
            project_id,
            _record(kind, f"{prefix}{kind}-{index}", text, task_id=f"T-{index}"),
        )


def test_every_record_kind_survives_restart(tmp_path):
    state = tmp_path / "state"
    store = _open(state)
    _seed(store, "proj-a")
    _close(store)

    reopened = _open(state)
    try:
        for kind, text in ALL_KINDS.items():
            results = list(reopened.search_memory("proj-a", _query("alpha", [kind])))
            assert results, f"no {kind} record after restart"
            assert all(r.kind == kind for r in results)
            assert text in [r.text for r in results]
    finally:
        _close(reopened)


def test_history_signals_retrievable_by_text_after_restart(tmp_path):
    state = tmp_path / "state"
    store = _open(state)
    _seed(store, "proj-a")
    _close(store)

    reopened = _open(state)
    try:
        results = list(
            reopened.search_memory("proj-a", _query("handoff", list(HISTORY_KINDS)))
        )
        texts = [r.text for r in results]
        assert HISTORY_KINDS["failure_signature"] in texts
        assert HISTORY_KINDS["attempt"] in texts
        assert all("handoff" in t.lower() for t in texts)
        assert all(r.kind in HISTORY_KINDS for r in results)
    finally:
        _close(reopened)


def test_identical_queries_return_identical_order_across_restart(tmp_path):
    state = tmp_path / "state"
    store = _open(state)
    _seed(store, "proj-a")
    query = _query("alpha")
    first = [_key(r) for r in store.search_memory("proj-a", query)]
    second = [_key(r) for r in store.search_memory("proj-a", query)]
    _close(store)

    reopened = _open(state)
    try:
        third = [_key(r) for r in reopened.search_memory("proj-a", query)]
    finally:
        _close(reopened)

    assert first, "query returned nothing"
    assert first == second == third
    assert len(first) == len(set(first))


def test_limit_is_respected(tmp_path):
    store = _open(tmp_path / "state")
    try:
        _seed(store, "proj-a")
        results = list(store.search_memory("proj-a", _query("alpha", limit=3)))
        assert len(results) == 3
    finally:
        _close(store)


def test_records_are_scoped_to_their_project(tmp_path):
    state = tmp_path / "state"
    store = _open(state)
    store.put_memory("proj-a", _record("decision", "a-1", "shared token decision for project a"))
    store.put_memory("proj-b", _record("decision", "b-1", "shared token decision for project b"))
    _close(store)

    reopened = _open(state)
    try:
        a = list(reopened.search_memory("proj-a", _query("shared token")))
        b = list(reopened.search_memory("proj-b", _query("shared token")))
        c = list(reopened.search_memory("proj-c", _query("shared token")))
    finally:
        _close(reopened)

    assert [r.source_id for r in a] == ["a-1"]
    assert [r.source_id for r in b] == ["b-1"]
    assert c == []


class _FakeBackend:
    def __init__(self, records):
        self.records = records
        self.calls = []

    def search(self, project_id, query):
        self.calls.append((project_id, query))
        return list(self.records)


def _workflow(tmp_path, store, **kwargs):
    Settings = _need("factory.config", "Settings")
    Workflow = _need("factory.orchestration", "Workflow")
    settings = Settings(REPO_ROOT)
    try:
        return Workflow(settings, store, **kwargs)
    except TypeError as exc:
        pytest.fail(f"Workflow does not accept {sorted(kwargs)}: {exc}", pytrace=False)


def test_workflow_uses_replacement_backend(tmp_path):
    store = _open(tmp_path / "state")
    try:
        store.put_memory("proj-a", _record("decision", "sqlite-1", "sqlite only alpha"))
        fake_record = _record("fix", "fake-1", "from fake backend alpha")
        backend = _FakeBackend([fake_record])
        workflow = _workflow(tmp_path, store, memory_backend=backend)
        retrieve = getattr(workflow, "retrieve_memory", None)
        if not callable(retrieve):
            pytest.fail("Workflow.retrieve_memory is missing", pytrace=False)
        query = _query("alpha")
        results = list(retrieve("proj-a", query))
    finally:
        _close(store)

    assert [r.source_id for r in results] == ["fake-1"]
    assert len(backend.calls) == 1
    assert backend.calls[0][0] == "proj-a"
    assert backend.calls[0][1] == query


def test_workflow_defaults_to_sqlite_search(tmp_path):
    store = _open(tmp_path / "state")
    try:
        store.put_memory("proj-a", _record("decision", "sqlite-1", "sqlite default alpha"))
        workflow = _workflow(tmp_path, store)
        retrieve = getattr(workflow, "retrieve_memory", None)
        if not callable(retrieve):
            pytest.fail("Workflow.retrieve_memory is missing", pytrace=False)
        results = list(retrieve("proj-a", _query("alpha")))
    finally:
        _close(store)

    assert [r.source_id for r in results] == ["sqlite-1"]
