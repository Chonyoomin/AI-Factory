import hashlib
import json
import re
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, Protocol

from factory.schemas import MemoryKind, MemoryQuery, MemoryRecord

if TYPE_CHECKING:
    from factory.persistence import Store


class MemoryBackend(Protocol):
    def search(self, project_id: str, query: MemoryQuery) -> list[MemoryRecord]: ...


class SQLiteMemoryBackend:
    def __init__(self, store: "Store") -> None:
        self.store = store

    def search(self, project_id: str, query: MemoryQuery) -> list[MemoryRecord]:
        return self.store.search_memory(project_id, query)


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def _entry(kind: MemoryKind, source_id: str, text: str, task_id: str | None = None) -> MemoryRecord:
    if len(source_id) > 80:
        source_id = source_id[:63] + "-" + hashlib.sha256(source_id.encode()).hexdigest()[:16]
    return MemoryRecord(kind=kind, source_id=source_id, text=text.strip()[:12000], task_id=task_id)


def _architecture_notes(markdown: str) -> Iterator[tuple[MemoryKind, str]]:
    headings: dict[str, MemoryKind] = {
        "interfaces": "interface", "conventions": "convention", "dependencies": "dependency", "limitations": "limitation",
    }
    sections = re.split(r"(?m)^#{1,6}[ \t]+([^\n]+)\n", markdown)
    for title, content in zip(sections[1::2], sections[2::2], strict=True):
        kind = headings.get(title.strip().casefold())
        if kind and content.strip():
            yield kind, content


def checkpoint_records(
    event: str, data: dict[str, Any], artifacts: dict[str, Any], approved_tasks: list[dict[str, Any]],
    fixed_tasks: set[str],
) -> Iterator[MemoryRecord]:
    if event == "approval" and data.get("approved") and data.get("gate") == "prd":
        fingerprint = data.get("fingerprint")
        if isinstance(fingerprint, str) and re.fullmatch(r"[a-f0-9]{64}", fingerprint):
            yield _entry("prd", "approved-prd-" + fingerprint, "Approved PRD recorded in approval-prd.json: " + fingerprint)

    for item in artifacts.get("REQUIREMENTS.json", []):
        yield _entry("requirement", item["id"], item["statement"])

    architecture = artifacts.get("architecture.json")
    if architecture:
        for index, decision in enumerate(architecture.get("decisions", [])):
            yield _entry("decision", f"architecture-decision-{index}", decision)
        for index, (kind, content) in enumerate(_architecture_notes(architecture.get("markdown", ""))):
            yield _entry(kind, f"architecture-section-{index}", content)

    if event == "approval" and data.get("approved") and data.get("gate") == "plan":
        for task in approved_tasks:
            if task["dependencies"]:
                task_id = task["task_id"]
                yield _entry("dependency", task_id, "Requires " + ", ".join(task["dependencies"]), task_id)

    for key, value in artifacts.items():
        if event == "review" and key.endswith("-review.json") and isinstance(value, dict):
            task_id = key.removesuffix("-review.json")
            for index, finding in enumerate(value.get("findings", [])):
                summary = finding["summary"]
                signature = hashlib.sha256(summary.encode()).hexdigest()[:12]
                yield _entry("review_finding", f"{task_id}-review-{index}-{signature}", summary, task_id)
        if event == "evaluated" and key.endswith("-regression_evaluator.json") and isinstance(value, dict) and not value.get("passed"):
            task_id = key.removesuffix("-regression_evaluator.json")
            if value.get("summary"):
                yield _entry("regression", task_id, value["summary"], task_id)
    for task in approved_tasks:
        task_id = task["task_id"]
        value = artifacts.get(f"{task_id}-checkpoint.json")
        if isinstance(value, dict) and re.fullmatch(r"[a-f0-9]{40,64}", str(value.get("commit"))):
            objective = task["objective"]
            yield _entry("feature", task_id, f"{objective} (checkpoint {value['commit']})", task_id)
            if task_id in fixed_tasks:
                yield _entry("fix", task_id, f"Validated correction for {objective} (checkpoint {value['commit']})", task_id)


def audit_record(sequence: int, event: str, data: dict[str, Any]) -> MemoryRecord | None:
    categories: dict[str, tuple[MemoryKind, tuple[str, ...]]] = {
        "model_failure": ("failure_signature", ("agent", "model", "error", "attempt")),
        "failure_classified": ("failure_signature", ("task", "failure")),
        "model": ("routing", ("agent", "model", "model_id", "effort", "controls")),
        "recovery_started": ("attempt", ("task", "step", "position")),
    }
    if event == "validation" and data.get("phase") == "validation":
        run = data.get("result", {})
        if not (run.get("timed_out") or run.get("exit_code")):
            return None
        kind: MemoryKind = "failure_signature"
        details = {key: run[key] for key in ("command", "exit_code", "timed_out") if key in run}
    else:
        category = categories.get(event)
        if category is None:
            return None
        kind, keys = category
        details = {key: data[key] for key in keys if key in data}
    if not details:
        return None
    task = data.get("task")
    return _entry(kind, f"audit-{sequence}", json.dumps(details, sort_keys=True, ensure_ascii=False),
                  task if isinstance(task, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", task) else None)
