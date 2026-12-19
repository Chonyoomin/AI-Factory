import hashlib
import json
import os
import re
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, get_args
from uuid import uuid4

from pydantic import Field

from factory.config import FactoryError
from factory.memory import audit_record, checkpoint_records, normalize
from factory.schemas import (
    AgentTask, Approval, BudgetContext, BudgetMetric, BudgetReservation, BudgetScope, CommercialRoutingPolicy, Contract, ContextApproval, ContextEntry, ContextRecord, DefectTransition, ProjectContext, ExecutionRecord, Identifier, MemoryQuery, MemoryRecord, ParallelTaskClaim, Plan, ProjectEvaluationReport, WorkingMemory,
)

from factory.telemetry import summarize_inference

SECRET_PATTERNS = (
    re.compile(r"(?i)authorization\s*:\s*(?:basic|bearer)\s+\S+"),
    re.compile(
        r"(?:sk-(?:ant-)?[A-Za-z0-9_\-]{12,}|gh[pousr]_[A-Za-z0-9_]{12,}|github_pat_[A-Za-z0-9_]{12,})"
    ),
    re.compile(
        r"(?i)(?:bearer\s+|(?:api[_-]?key|password|token)\s*[=:]\s*[\"']?)[A-Za-z0-9_./+\-]{6,}"
    ),
)


SENSITIVE_CONTEXT_ASSIGNMENT = re.compile(
    r"(?i)\b(?:[a-z0-9]+_)*(?:token|password|secret(?:_access)?_key|api_?key|private_key)\s*[:=]"
)


_AUDIT_SECRETS = {
    "authorization", "proxy_authorization", "api_key", "x_api_key", "token", "password",
    "secret", "private_key", "credential", "credentials", "cookie", "set_cookie",
}


def _environment_secrets() -> tuple[str, ...]:
    return tuple(value for name, value in os.environ.items()
                 if len(value) >= 6 and re.search(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", name, re.I))


def _redact_text(value: str, secrets: tuple[str, ...]) -> str:
    for secret in secrets:
        value = value.replace(secret, "[REDACTED]")
    for pattern in SECRET_PATTERNS:
        value = pattern.sub("[REDACTED]", value)
    return value


def redact(value: str) -> str:
    return _redact_text(value, _environment_secrets())


def _secret_field(name: str) -> bool:
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).casefold().replace("-", "_")
    return name in _AUDIT_SECRETS or name.endswith(
        ("_token", "_password", "_secret", "_api_key", "_private_key", "_access_key")
    )


def _audit_command(arguments: list[Any] | tuple[Any, ...], secrets: tuple[str, ...]) -> list[Any]:
    result = []
    hide_next = False
    for argument in arguments:
        if (
            isinstance(argument, str)
            and argument.startswith("-")
            and _secret_field(argument.lstrip("-").split("=", 1)[0])
        ):
            flag, equals, _ = argument.partition("=")
            result.append(flag + "=[REDACTED]" if equals else flag)
            hide_next = not equals
        elif hide_next:
            result.append("[REDACTED]")
            hide_next = False
        else:
            result.append(audit_clean(argument, secrets))
    return result


def audit_clean(value: Any, secrets: tuple[str, ...]) -> Any:
    if isinstance(value, str):
        return _redact_text(value, secrets)
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            name = str(key)
            if _secret_field(name):
                sanitized = "[REDACTED]"
            elif name == "command" and isinstance(item, list | tuple):
                sanitized = _audit_command(item, secrets)
            else:
                sanitized = audit_clean(item, secrets)
            result[_redact_text(name, secrets)] = sanitized
        return result
    if isinstance(value, list | tuple):
        return [audit_clean(item, secrets) for item in value]
    return value


def clean(value: Any) -> Any:
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {redact(str(key)): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    return value


def encode(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def fingerprint(value: Any) -> str:
    return hashlib.sha256(encode(value).encode("utf-8")).hexdigest()


class Project(Contract):
    id: Identifier
    workspace: str
    branch: str
    head: str | None
    stage: str
    status: Literal["ready", "paused", "waiting", "complete", "blocked", "cancelled"] = "ready"
    task_index: int = 0
    section_index: int = 0
    eval_index: int = 0
    repairs: int = 0
    test_replay: int = Field(default=0, ge=0)
    gate: str | None = None
    pending_fingerprint: str | None = None
    question: str | None = None
    waiting_agent: str | None = None
    question_count: int = 0
    stop_reason: str | None = None
    budget_microusd: int = Field(ge=0)
    external_models: bool = False
    subscription_call_limit: int = Field(default=0, ge=0)
    subscription_mode: bool = False
    candidate: bool = False
    supervised: bool = False
    autonomous: bool = False
    inventory: dict[str, str] = Field(default_factory=dict)
    baseline: dict[str, str] = Field(default_factory=dict)


class BudgetExhausted(FactoryError):
    def __init__(self, scope: BudgetScope, metric: BudgetMetric):
        self.scope = scope
        self.metric = metric
        super().__init__(f"Budget exhausted for {scope} scope: {metric}")


class Busy(FactoryError):
    pass


class Store:
    def __init__(self, home: Path):
        self.home = home.resolve()
        self.home.mkdir(parents=True, exist_ok=True)
        self.db = self.home / "state.sqlite3"
        with self.connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS project (id TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS artifact (
                    project TEXT NOT NULL, name TEXT NOT NULL, value TEXT NOT NULL,
                    PRIMARY KEY (project, name)
                );
                CREATE TABLE IF NOT EXISTS audit (
                    seq INTEGER PRIMARY KEY, project TEXT NOT NULL, time TEXT NOT NULL,
                    kind TEXT NOT NULL, value TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS audit_project_sequence ON audit(project, seq);
                CREATE INDEX IF NOT EXISTS audit_project_kind_sequence ON audit(project, kind, seq);
                CREATE TABLE IF NOT EXISTS spend (
                    seq INTEGER PRIMARY KEY, project TEXT NOT NULL, amount INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS subscription_calls (
                    seq INTEGER PRIMARY KEY, project TEXT NOT NULL, model TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS dispatch_reservation (
                    project TEXT NOT NULL, task TEXT NOT NULL, model TEXT NOT NULL, lease TEXT NOT NULL,
                    PRIMARY KEY (project, task)
                );
                CREATE TABLE IF NOT EXISTS parallel_task_claim (
                    project TEXT NOT NULL, task TEXT NOT NULL, value TEXT NOT NULL,
                    PRIMARY KEY (project, task)
                );
                CREATE TABLE IF NOT EXISTS scoped_budget_limit (
                    scope TEXT NOT NULL, scope_key TEXT NOT NULL, metric TEXT NOT NULL,
                    maximum INTEGER NOT NULL CHECK(maximum >= 0),
                    PRIMARY KEY(scope, scope_key, metric)
                );
                CREATE TABLE IF NOT EXISTS scoped_budget_usage (
                    scope TEXT NOT NULL, scope_key TEXT NOT NULL, metric TEXT NOT NULL,
                    amount INTEGER NOT NULL CHECK(amount >= 0),
                    PRIMARY KEY(scope, scope_key, metric)
                );
                CREATE TABLE IF NOT EXISTS scoped_budget_reservation (
                    id TEXT PRIMARY KEY, context TEXT NOT NULL, usage TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS commercial_routing (
                    project TEXT PRIMARY KEY, policy TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS memory_record (
                    project TEXT NOT NULL, kind TEXT NOT NULL, source_id TEXT NOT NULL,
                    record TEXT NOT NULL, searchable TEXT NOT NULL,
                    PRIMARY KEY(project, kind, source_id)
                );
                CREATE TABLE IF NOT EXISTS defect_transition (
                    sequence INTEGER PRIMARY KEY, project TEXT NOT NULL, defect TEXT NOT NULL,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS project_evaluation_run (
                    sequence INTEGER PRIMARY KEY, project TEXT NOT NULL, value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS project_context (
                    project TEXT NOT NULL, id TEXT NOT NULL, value TEXT NOT NULL,
                    kind TEXT NOT NULL, context_key TEXT NOT NULL, supersedes TEXT,
                    PRIMARY KEY (project, id),
                    UNIQUE (project, supersedes)
                );
                CREATE INDEX IF NOT EXISTS project_context_key
                    ON project_context (project, kind, context_key);
                CREATE TABLE IF NOT EXISTS control (
                    project TEXT PRIMARY KEY, action TEXT NOT NULL
                );
            """)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db, timeout=10)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @contextmanager
    def lock(self, key: str) -> Iterator[None]:
        locks = self.home / "locks"
        locks.mkdir(exist_ok=True)
        path = locks / (fingerprint(key) + ".lock")
        with path.open("a+b") as stream:
            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            if sys.platform == "win32":
                import msvcrt

                def operate(acquire: bool) -> None:
                    msvcrt.locking(
                        stream.fileno(), msvcrt.LK_NBLCK if acquire else msvcrt.LK_UNLCK, 1
                    )
            else:
                import fcntl

                def operate(acquire: bool) -> None:
                    fcntl.flock(
                        stream, (fcntl.LOCK_EX | fcntl.LOCK_NB) if acquire else fcntl.LOCK_UN
                    )

            try:
                operate(True)
            except OSError as exc:
                raise Busy("The project or workspace is already in use") from exc
            try:
                yield
            finally:
                operate(False)

    @staticmethod
    def _project_row(conn: sqlite3.Connection, project_id: str) -> Project:
        row = conn.execute("SELECT value FROM project WHERE id = ?", (project_id,)).fetchone()
        if row is None:
            raise FactoryError(f"Unknown project {project_id}")
        return Project.model_validate_json(row[0])

    def get(self, project_id: str) -> Project:
        with self.connect() as conn:
            return self._project_row(conn, project_id)

    def working_memory(self, project_id: str) -> WorkingMemory:
        return self.restore_checkpoint(project_id)[1]

    def restore_checkpoint(self, project_id: str) -> tuple[Project, WorkingMemory]:
        """Materialize workflow position and evidence from a single durable read snapshot."""
        with self.connect() as conn:
            conn.execute("BEGIN")
            project = self._project_row(conn, project_id)

            def read(name: str) -> Any:
                row = conn.execute("SELECT value FROM artifact WHERE project = ? AND name = ?",
                                   (project_id, name)).fetchone()
                return json.loads(row[0]) if row is not None else None

            tasks = read("TASKS.json")
            ordered = Plan.model_validate({"tasks": tasks}).ordered() if tasks else []
            active = ordered[project.task_index].task_id if 0 <= project.task_index < len(ordered) else None
            approval = None
            if project.stage == "checkpoint" and project.gate is None:
                decision = read("approval-checkpoint.json")
                if decision is not None:
                    approval = Approval.model_validate(decision)
            memory = WorkingMemory(
                project_id=project.id, active_task=active, last_checkpoint=project.head,
                status=project.status, stage=project.stage, gate=project.gate,
                pending_fingerprint=project.pending_fingerprint, approval=approval,
                repair_count=project.repairs, test_replays=project.test_replay,
                evaluation_index=project.eval_index,
                project_context=self._project_context(conn, project_id),
            )
            return project, memory


    def register(self, project: Project, artifacts: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute("SELECT value FROM project").fetchall()
            candidate = Path(project.workspace)
            for (value,) in rows:
                occupied = Project.model_validate_json(value)
                workspace = Path(occupied.workspace)
                if candidate.is_relative_to(workspace) or workspace.is_relative_to(candidate):
                    raise FactoryError("Workspaces may not overlap existing registrations")
            try:
                conn.execute(
                    "INSERT INTO project VALUES (?, ?)", (project.id, project.model_dump_json())
                )
            except sqlite3.IntegrityError as exc:
                raise FactoryError("Project ID already registered") from exc
            self._artifacts(conn, project.id, artifacts)
            self._log(conn, project.id, "registered", {"candidate": project.candidate})

    def checkpoint(
        self,
        project: Project,
        kind: str,
        data: dict[str, Any] | None = None,
        artifacts: dict[str, Any] | None = None,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE project SET value = ? WHERE id = ?", (project.model_dump_json(), project.id)
            )
            self._artifacts(conn, project.id, artifacts or {})
            details = data or {}
            if project.candidate and artifacts:
                details = {**details, "recorded_artifacts": sorted(artifacts)}
            self._log(conn, project.id, kind, details)
            if artifacts:
                self._checkpoint_memory(conn, project.id, kind, details, artifacts)

    @staticmethod
    def _project_context(conn: sqlite3.Connection, project_id: str) -> ProjectContext:
        rows = conn.execute(
            "SELECT value, supersedes FROM project_context WHERE project = ? ORDER BY context_key, id",
            (project_id,),
        ).fetchall()
        superseded = {previous for _, previous in rows if previous is not None}
        context = ProjectContext(project_id=project_id)
        for value, _ in rows:
            record = ContextRecord.model_validate_json(value)
            entry = record.entry
            if entry.kind == "decision":
                (context.superseded if entry.id in superseded else context.decisions).append(record)
            elif entry.kind == "fact":
                context.facts.append(record)
            else:
                context.hypotheses.append(record)
        return context

    def project_context(self, project_id: str) -> ProjectContext:
        with self.connect() as conn:
            conn.execute("BEGIN")
            self._project_row(conn, project_id)
            return self._project_context(conn, project_id)

    @staticmethod
    def _context_authorization(
        conn: sqlite3.Connection, project: Project, entry: ContextEntry
    ) -> tuple[str, str | None]:
        required = conn.execute(
            "SELECT value FROM artifact WHERE project = ? AND name = 'REQUIREMENTS.json'", (project.id,)
        ).fetchone()
        evidence = None
        if entry.evidence_artifact:
            row = conn.execute("SELECT value FROM artifact WHERE project = ? AND name = ?",
                               (project.id, entry.evidence_artifact)).fetchone()
            if row is None:
                raise FactoryError("Project context evidence is unavailable")
            evidence = fingerprint(json.loads(row[0]))
        value = {
            "scope": "project_context", "project_id": project.id, "head": project.head,
            "requirements": fingerprint(json.loads(required[0])) if required is not None else None,
            "entry": entry.model_dump(), "evidence": evidence,
        }
        return fingerprint(value), evidence

    def project_context_fingerprint(self, project_id: str, entry: ContextEntry) -> str:
        with self.connect() as conn:
            conn.execute("BEGIN")
            project = self._project_row(conn, project_id)
            return self._context_authorization(conn, project, entry)[0]

    def put_project_context(
        self, project_id: str, entry: ContextEntry, approval: ContextApproval | None
    ) -> ContextRecord:
        entry = ContextEntry.model_validate(entry.model_dump())
        if approval is not None:
            approval = ContextApproval.model_validate(approval.model_dump())
        fields = [entry.text, entry.source, entry.id, entry.key, entry.evidence_artifact or ""]
        if approval is not None:
            fields.append(approval.actor)
        if entry.classification == "sensitive" or any(
            redact(value) != value or SENSITIVE_CONTEXT_ASSIGNMENT.search(value) for value in fields
        ):
            raise FactoryError("Project context rejected sensitive data")
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            project = self._project_row(conn, project_id)
            existing = conn.execute("SELECT value FROM project_context WHERE project = ? AND id = ?",
                                    (project.id, entry.id)).fetchone()
            if existing is not None:
                prior = ContextRecord.model_validate_json(existing[0])
                if prior.entry == entry and prior.approval == approval:
                    return prior
                raise FactoryError("A project context record ID cannot be rewritten")
            expected, evidence = self._context_authorization(conn, project, entry)
            if approval is None and entry.kind != "hypothesis":
                raise FactoryError("A project context fact or decision requires approval")
            if approval is not None and (not approval.approved or approval.fingerprint != expected):
                raise FactoryError("The project context approval is stale or denied")
            if entry.kind == "decision":
                active = conn.execute(
                    """SELECT d.id FROM project_context d
                       WHERE d.project = ? AND d.kind = 'decision' AND d.context_key = ?
                       AND NOT EXISTS (SELECT 1 FROM project_context s
                                       WHERE s.project = d.project AND s.supersedes = d.id)""",
                    (project.id, entry.key),
                ).fetchone()
                if entry.supersedes != (active[0] if active is not None else None):
                    raise FactoryError("A replacement must reference the current decision for this project and key")
            record = ContextRecord(entry=entry, approval=approval, evidence_fingerprint=evidence)
            conn.execute("INSERT INTO project_context VALUES (?, ?, ?, ?, ?, ?)",
                         (project.id, entry.id, record.model_dump_json(), entry.kind, entry.key, entry.supersedes))
            self._log(conn, project.id, "project_context_written", {
                "entry": entry.id, "kind": entry.kind, "supersedes": entry.supersedes,
                "approval": approval.fingerprint if approval is not None else None,
            })
            return record

    def put_memory(self, project_id: str, record: MemoryRecord) -> None:
        if not project_id.strip():
            raise FactoryError("A project namespace is required for memory")
        with self.connect() as conn:
            self._put_memory(conn, project_id, record)

    @staticmethod
    def _put_memory(conn: sqlite3.Connection, project: str, record: MemoryRecord) -> None:
        value = MemoryRecord.model_validate(clean(record.model_dump()))
        searchable = normalize(" ".join((value.kind, value.source_id, value.task_id or "", value.text)))
        conn.execute(
            "INSERT INTO memory_record VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(project, kind, source_id) DO UPDATE SET record=excluded.record, searchable=excluded.searchable",
            (project, value.kind, value.source_id, value.model_dump_json(), searchable),
        )

    def search_memory(self, project_id: str, query: MemoryQuery) -> list[MemoryRecord]:
        conditions = ["project = ?"]
        arguments: list[str | int] = [project_id]
        text = normalize(query.text)
        if text:
            conditions.append("instr(searchable, ?) > 0")
            arguments.append(text)
        if query.kinds:
            conditions.append("kind IN (" + ",".join("?" for _ in query.kinds) + ")")
            arguments.extend(query.kinds)
        arguments.append(query.limit)
        with self.connect() as conn:
            rows = conn.execute("SELECT record FROM memory_record WHERE " + " AND ".join(conditions)
                                + " ORDER BY kind, source_id LIMIT ?", arguments)
            return [MemoryRecord.model_validate_json(row[0]) for row in rows]

    def _checkpoint_memory(
        self, conn: sqlite3.Connection, project: str, event: str, data: dict[str, Any], artifacts: dict[str, Any],
    ) -> None:
        completed = [name.removesuffix("-checkpoint.json") for name, value in artifacts.items()
                     if name.endswith("-checkpoint.json") and isinstance(value, dict) and value.get("commit")]
        tasks = []
        if completed or (event == "approval" and data.get("gate") == "plan" and data.get("approved")):
            row = conn.execute("SELECT value FROM artifact WHERE project = ? AND name = 'TASKS.json'", (project,)).fetchone()
            tasks = json.loads(row[0]) if row else []
        fixed = {task for task in completed if conn.execute(
            "SELECT 1 FROM artifact WHERE project = ? AND name GLOB ? LIMIT 1",
            (project, f"_journal-{task}-debugging-*"),
        ).fetchone()}
        for record in checkpoint_records(event, data, artifacts, tasks, fixed):
            self._put_memory(conn, project, record)

    def _artifacts(self, conn: sqlite3.Connection, project: str, artifacts: dict[str, Any]) -> None:
        if "REQUIREMENTS.json" in artifacts:
            approved = conn.execute(
                "SELECT value FROM artifact WHERE project = ? AND name = 'approval-plan.json'", (project,)
            ).fetchone()
            previous = conn.execute(
                "SELECT value FROM artifact WHERE project = ? AND name = 'REQUIREMENTS.json'", (project,)
            ).fetchone()
            if approved is not None and Approval.model_validate_json(approved[0]).approved and previous is not None:
                if previous[0] != encode(clean(artifacts["REQUIREMENTS.json"])):
                    raise FactoryError("The workflow cannot replace approved requirements")
        conn.executemany(
            "INSERT OR REPLACE INTO artifact VALUES (?, ?, ?)",
            [(project, name, encode(clean(value))) for name, value in artifacts.items()],
        )

    def append_defect_transition(
        self, project: str, transition: DefectTransition, *, expected_length: int,
    ) -> None:
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            length = conn.execute(
                "SELECT COUNT(*) FROM defect_transition WHERE project = ? AND defect = ?",
                (project, transition.defect_id),
            ).fetchone()[0]
            if length != expected_length:
                raise FactoryError("The defect history advanced during the transition")
            conn.execute("INSERT INTO defect_transition(project, defect, value) VALUES (?, ?, ?)",
                         (project, transition.defect_id, encode(clean(transition.model_dump()))))
            self._log(conn, project, "defect_transition", {
                "defect": transition.defect_id, "phase": transition.phase,
                "actor_role": transition.role, "revision": transition.revision,
            })

    def defect_history(self, project: str, defect: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            return [json.loads(value) for (value,) in conn.execute(
                "SELECT value FROM defect_transition WHERE project = ? AND defect = ? ORDER BY sequence",
                (project, defect),
            )]

    def begin_project_evaluation(self, project: str, report: ProjectEvaluationReport) -> int:
        with self.connect() as conn:
            result = conn.execute(
                "INSERT INTO project_evaluation_run(project, value) VALUES (?, ?)",
                (project, encode(clean(report.model_dump()))),
            )
            assert result.lastrowid is not None
            self._log(conn, project, "project_evaluation_scheduled", {
                "run": result.lastrowid, "event": report.event, "task": report.task_id, "revision": report.revision,
            })
            return result.lastrowid

    def finish_project_evaluation(self, project: str, sequence: int, report: ProjectEvaluationReport) -> None:
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT value FROM project_evaluation_run WHERE project = ? AND sequence = ?",
                               (project, sequence)).fetchone()
            if row is None:
                raise FactoryError("Unknown project evaluation run")
            pending = ProjectEvaluationReport.model_validate_json(row[0])
            if (pending.state != "pending" or report.state != "complete"
                    or (pending.event, pending.task_id, pending.revision) !=
                       (report.event, report.task_id, report.revision)):
                raise FactoryError("Project evaluation receipt does not match its schedule")
            conn.execute("UPDATE project_evaluation_run SET value = ? WHERE project = ? AND sequence = ?",
                         (encode(clean(report.model_dump())), project, sequence))
            self._log(conn, project, "project_evaluation_recorded", {
                "run": sequence, "event": report.event, "task": report.task_id,
                "revision": report.revision, "passed": report.passed,
            })

    def project_evaluation_history(self, project: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            return [json.loads(value) for (value,) in conn.execute(
                "SELECT value FROM project_evaluation_run WHERE project = ? ORDER BY sequence", (project,)
            )]

    def artifact(self, project: str, name: str) -> Any:
        with self.connect() as conn:
            if name == "EXECUTION_TRACE.json":
                conn.execute("BEGIN")
            row = conn.execute(
                "SELECT value FROM artifact WHERE project = ? AND name = ?", (project, name)
            ).fetchone()
            if row is None:
                raise FactoryError(f"No artifact named {name}")
            value = json.loads(row[0])
            if name == "EXECUTION_TRACE.json":
                return self._execution_trace(conn, project, value)
            return value

    def _execution_trace(self, conn: sqlite3.Connection, project: str, trace: dict[str, Any]) -> dict[str, Any]:
        def read(name: str) -> Any:
            row = conn.execute(
                "SELECT value FROM artifact WHERE project = ? AND name = ?", (project, name)
            ).fetchone()
            return None if row is None else json.loads(row[0])

        defects: list[dict[str, Any]] = []
        plan = trace["plan_trace"]
        if read("ISSUE_TASK_TRACE.json") != plan:
            defects.append({"task_id": None, "artifact": "ISSUE_TASK_TRACE.json", "reason": "Plan trace mismatch"})
        issues = {item["id"] for item in read("ISSUES.json") or []}
        requirements = {item["id"] for item in read("REQUIREMENTS.json") or []}
        project_row = conn.execute("SELECT value FROM project WHERE id = ?", (project,)).fetchone()
        completed_count = json.loads(project_row[0])["task_index"] if project_row is not None else 0
        completed = set(trace["task_order"][:completed_count])
        tasks = trace["tasks"] = {}
        for task_id, linkage in plan["tasks"].items():
            binding = read(f"_{task_id}-execution-checkpoint.json") or {}
            checkpoint = read(f"{task_id}-checkpoint.json") or {}
            commit = binding.get("commit") or checkpoint.get("commit")
            revision = binding.get("revision") or read(f"_{task_id}-validation-revision.json")
            is_complete = task_id in completed
            if commit:
                state = "recorded"
            elif is_complete:
                state = "missing"
            else:
                state = "active" if revision else "pending"
            task = tasks[task_id] = {
                **linkage, "status": state, "commit": commit, "revision": revision,
                "source_changes": {}, "evaluations": {},
            }
            if is_complete and (not commit or checkpoint.get("commit") != binding.get("commit")):
                defects.append({"task_id": task_id, "artifact": f"{task_id}-checkpoint.json",
                                "reason": "Checkpoint and evidence binding disagree"})
            if is_complete and (set(linkage["requirement_ids"]) - requirements or set(linkage["issue_ids"]) - issues):
                defects.append({"task_id": task_id, "artifact": "ISSUE_TASK_TRACE.json",
                                "reason": "Completed task has a missing issue or requirement link"})
            for phase in ("source", "validation", "review", *trace["evaluator_roles"]):
                artifact = f"{task_id}-{phase}-{revision}.json" if revision else None
                content = None if artifact is None else read(artifact)
                expected = binding.get("evidence", {}).get(phase)
                if expected is not None and content is not None and fingerprint(content) != expected:
                    content = None
                if content is None and is_complete:
                    defects.append({"task_id": task_id, "artifact": artifact, "phase": phase,
                                    "reason": "Completed task has missing or changed evidence"})
                item = {
                    "artifact": artifact, "revision": revision,
                    "status": "recorded" if content is not None else "missing" if is_complete else "pending",
                }
                if phase == "source":
                    task["source_changes"] = content or {}
                    task["source_evidence"] = item
                elif phase == "validation":
                    if content is not None:
                        item["passed"] = bool(content) and all(
                            run["exit_code"] == 0 and not run["timed_out"] for run in content
                        )
                    task[phase] = item
                elif phase == "review":
                    if content is not None:
                        item["approved"] = content["approved"]
                    task[phase] = item
                else:
                    if content is not None:
                        item["passed"] = content["passed"]
                    task["evaluations"][phase] = item
        trace["coverage"] = read("ISSUE_COVERAGE.json")
        trace["defects"] = defects
        return trace

    def artifact_names(self, project: str) -> list[str]:
        with self.connect() as conn:
            return [
                row[0]
                for row in conn.execute(
                    "SELECT name FROM artifact WHERE project = ? ORDER BY name", (project,)
                )
            ]

    def log(self, project: str, kind: str, **data: Any) -> None:
        with self.connect() as conn:
            self._log(conn, project, kind, data)

    @staticmethod
    def _parallel_overlap(left: list[str], right: list[str]) -> bool:
        first = [path.casefold().rstrip("/") for path in left]
        second = [path.casefold().rstrip("/") for path in right]
        return any(a == b or a.startswith(b + "/") or b.startswith(a + "/") for a in first for b in second)

    @staticmethod
    def _parallel_claims(conn: sqlite3.Connection) -> list[ParallelTaskClaim]:
        return [ParallelTaskClaim.model_validate_json(value)
                for (value,) in conn.execute("SELECT value FROM parallel_task_claim")]

    def claim_parallel_task(
        self, project_id: str, task: AgentTask, *, model: str, capacity: int,
        repository: str, workspace: str, budget: dict[BudgetMetric, int],
    ) -> tuple[ParallelTaskClaim | None, str]:
        self._budget_units(budget)
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            project = self._project_row(conn, project_id)
            if project.status != "ready" or conn.execute(
                "SELECT 1 FROM control WHERE project = ?", (project_id,)
            ).fetchone():
                return None, "control"
            for dependency in task.dependencies:
                row = conn.execute("SELECT value FROM artifact WHERE project = ? AND name = ?",
                                   (project_id, f"{dependency}-checkpoint.json")).fetchone()
                if row is None or not json.loads(row[0]).get("commit"):
                    return None, "dependency"
            for current in self._parallel_claims(conn):
                if current.project == project_id and current.task == task.task_id:
                    return None, "workspace"
                left, right = Path(current.workspace), Path(workspace)
                if left.is_relative_to(right) or right.is_relative_to(left):
                    return None, "workspace"
                if Path(current.repository) == Path(repository) and self._parallel_overlap(current.scopes, task.allowed_paths):
                    return None, "scope"
            active = conn.execute(
                "SELECT COUNT(*) FROM dispatch_reservation WHERE model = ?", (model,)
            ).fetchone()[0]
            if active >= capacity or conn.execute(
                "SELECT 1 FROM dispatch_reservation WHERE project = ? AND task = ?", (project_id, task.task_id)
            ).fetchone():
                return None, "capacity"
            lease = uuid4().hex
            context = BudgetContext(project=project_id, agent="coder", task=task.task_id, request=lease)
            try:
                reservation = self._reserve_budget(conn, context, budget, clamp_runtime=False)
            except BudgetExhausted:
                return None, "budget"
            claim = ParallelTaskClaim(project=project_id, task=task.task_id, lease=lease, repository=repository,
                                      workspace=workspace, scopes=task.allowed_paths, budget=reservation)
            conn.execute("INSERT INTO dispatch_reservation VALUES (?, ?, ?, ?)",
                         (project_id, task.task_id, model, lease))
            conn.execute("INSERT INTO parallel_task_claim VALUES (?, ?, ?)",
                         (project_id, task.task_id, claim.model_dump_json()))
            self._log(conn, project_id, "parallel_task_admitted", {"task": task.task_id, "model": model})
            return claim, "admitted"

    @contextmanager
    def parallel_task_write(self, claim: ParallelTaskClaim, path: str) -> Iterator[None]:
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            current = self._parallel_claims(conn)
            dispatch = conn.execute("SELECT lease FROM dispatch_reservation WHERE project = ? AND task = ?",
                                    (claim.project, claim.task)).fetchone()
            if claim not in current or dispatch != (claim.lease,):
                raise FactoryError("Task no longer owns its parallel reservation")
            if conn.execute("SELECT 1 FROM control WHERE project = ?", (claim.project,)).fetchone():
                raise FactoryError("A project control request prevents task writes")
            name = path.casefold()
            if not any(name == scope.casefold() or (scope.endswith("/") and name.startswith(scope.casefold()))
                       for scope in claim.scopes):
                raise FactoryError("Write is outside the reserved task scope")
            if any(peer != claim and Path(peer.repository) == Path(claim.repository) and
                   self._parallel_overlap(peer.scopes, [path]) for peer in current):
                raise FactoryError("Write conflicts with another active task scope")
            yield

    def release_parallel_task(self, claim: ParallelTaskClaim) -> None:
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._release_parallel_task(conn, claim)

    def _release_parallel_task(self, conn: sqlite3.Connection, claim: ParallelTaskClaim) -> None:
        row = conn.execute("SELECT value FROM parallel_task_claim WHERE project = ? AND task = ?",
                           (claim.project, claim.task)).fetchone()
        if row is None or ParallelTaskClaim.model_validate_json(row[0]) != claim:
            return
        self._settle_budget(conn, claim.budget, dict.fromkeys(claim.budget.usage, 0))
        conn.execute("DELETE FROM parallel_task_claim WHERE project = ? AND task = ?", (claim.project, claim.task))
        conn.execute("DELETE FROM dispatch_reservation WHERE project = ? AND task = ? AND lease = ?",
                     (claim.project, claim.task, claim.lease))
        self._log(conn, claim.project, "parallel_task_released", {"task": claim.task})

    def reconcile_parallel_tasks(self, project: str) -> None:
        """Reclaim abandoned leases while the caller exclusively owns the project lock."""
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._reconcile_parallel_tasks(conn, project)

    def _reconcile_parallel_tasks(self, conn: sqlite3.Connection, project: str) -> None:
        for claim in self._parallel_claims(conn):
            if claim.project == project:
                self._release_parallel_task(conn, claim)

    def reserve_dispatch(self, project: str, task: str, model: str, capacity: int) -> str | None:
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            pending = conn.execute("SELECT 1 FROM control WHERE project = ?", (project,)).fetchone()
            owner = conn.execute("SELECT value FROM project WHERE id = ?", (project,)).fetchone()
            if pending is not None or (owner is not None and json.loads(owner[0])["status"] != "ready"):
                return None
            active = conn.execute("SELECT COUNT(*) FROM dispatch_reservation WHERE model = ?", (model,)).fetchone()[0]
            if active >= capacity:
                return None
            lease = uuid4().hex
            inserted = conn.execute(
                "INSERT OR IGNORE INTO dispatch_reservation VALUES (?, ?, ?, ?)", (project, task, model, lease)
            ).rowcount
            if not inserted:
                return None
            self._log(conn, project, "dispatch_capacity_reserved", {"task": task, "model": model})
            return lease

    def release_dispatch(self, project: str, task: str, lease: str) -> None:
        with self.connect() as conn:
            released = conn.execute(
                "DELETE FROM dispatch_reservation WHERE project = ? AND task = ? AND lease = ?",
                (project, task, lease),
            ).rowcount
            if released:
                self._log(conn, project, "dispatch_capacity_released", {"task": task})

    def reconcile_dispatch(self, project: str) -> None:
        """Release stale proposal leases after the caller acquires the project lock."""
        with self.connect() as conn:
            self._reconcile_dispatch(conn, project)

    def _reconcile_dispatch(self, conn: sqlite3.Connection, project: str) -> None:
        self._reconcile_parallel_tasks(conn, project)
        released = conn.execute("DELETE FROM dispatch_reservation WHERE project = ?", (project,)).rowcount
        if released:
            self._log(conn, project, "dispatch_capacity_reconciled", {"released": released})

    def pending_control(self, project: str) -> Literal["pause", "cancel"] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT action FROM control WHERE project = ?", (project,)).fetchone()
        return row[0] if row else None

    def has_control_request(self, project: str) -> bool:
        with self.connect() as conn:
            return conn.execute("SELECT 1 FROM control WHERE project = ?", (project,)).fetchone() is not None

    def request_control(self, project: str, action: Literal["pause", "cancel"]) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO control VALUES (?,?) ON CONFLICT(project) DO UPDATE SET action = "
                "CASE WHEN control.action = 'cancel' THEN 'cancel' ELSE excluded.action END",
                (project, action),
            )
            self._log(conn, project, "control_requested", {"action": action})

    def apply_control(self, project: Project) -> None:
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            command = conn.execute(
                "SELECT action FROM control WHERE project = ?", (project.id,)
            ).fetchone()
            if command is None:
                return
            action = command[0]
            if action == "cancel" and project.status != "complete":
                self._reconcile_dispatch(conn, project.id)
                project.status = "cancelled"
            elif action == "pause" and project.status == "ready":
                project.status = "paused"
            conn.execute("DELETE FROM control WHERE project = ?", (project.id,))
            conn.execute(
                "UPDATE project SET value = ? WHERE id = ?", (project.model_dump_json(), project.id)
            )
            self._log(
                conn, project.id, "control_processed", {"action": action, "status": project.status}
            )

    def _log(self, conn: sqlite3.Connection, project: str, kind: str, data: dict[str, Any]) -> None:
        sanitized = audit_clean(data, _environment_secrets())
        cursor = conn.execute(
            "INSERT INTO audit(project,time,kind,value) VALUES (?,?,?,?)",
            (project, datetime.now(UTC).isoformat(), kind, encode(sanitized)),
        )
        record = audit_record(int(cursor.lastrowid or 0), kind, sanitized)
        if record is not None:
            self._put_memory(conn, project, record)

    def latest_sequence(self, project: str) -> int:
        with self.connect() as conn:
            return conn.execute(
                "SELECT COALESCE(MAX(seq), 0) FROM audit WHERE project = ?", (project,),
            ).fetchone()[0]

    def records(self, project: str, *, after: int | None = None,
                kinds: tuple[str, ...] | None = None) -> list[ExecutionRecord]:
        if kinds == ():
            return []
        sql = "SELECT seq,time,kind,value FROM audit WHERE project = ?"
        parameters: list[str | int] = [project]
        if after is not None:
            sql += " AND seq > ?"
            parameters.append(after)
        if kinds is not None:
            sql += " AND kind IN (" + ",".join("?" for _ in kinds) + ")"
            parameters.extend(kinds)
        secrets = _environment_secrets()
        with self.connect() as conn:
            return [
                ExecutionRecord(sequence=s, project_id=project, time=t, kind=k,
                                data=audit_clean(json.loads(v), secrets))
                for s, t, k, v in conn.execute(sql + " ORDER BY seq", parameters)
            ]

    def routing_statistics(self, project: str, models: list[str]) -> dict[str, tuple[float | None, float | None]]:
        """Aggregate model attempts using the same visible identifiers and durations as the audit."""
        secrets = _environment_secrets()
        visible = set(models)
        redacted_names: dict[str, str] = {}
        relevant = {
            name for name in ("model", "duration_ms", "elapsed_ms")
            if _redact_text(name, secrets) == name
        }
        attempts = dict.fromkeys(models, 0)
        successes = dict.fromkeys(models, 0)
        timings: dict[str, list[float]] = {name: [] for name in models}
        if "model" in relevant and visible:
            with self.connect() as conn:
                for kind, value in conn.execute(
                    "SELECT kind,value FROM audit INDEXED BY audit_project_kind_sequence WHERE project = ? "
                    "AND kind IN ('model', 'model_failure') ORDER BY seq", (project,),
                ):
                    data = json.loads(value)
                    raw_model = data.get("model")
                    if not isinstance(raw_model, str):
                        continue
                    if raw_model not in redacted_names:
                        redacted_names[raw_model] = _redact_text(raw_model, secrets)
                    model = redacted_names[raw_model]
                    if model not in visible:
                        continue
                    attempts[model] += 1
                    successes[model] += int(kind == "model")
                    elapsed = data.get("elapsed_ms") if "elapsed_ms" in relevant else None
                    if "duration_ms" in relevant:
                        elapsed = data.get("duration_ms", elapsed)
                    if isinstance(elapsed, int | float):
                        timings[model].append(elapsed)
        return {
            name: (
                sum(timings[name]) / len(timings[name]) if timings[name] else None,
                successes[name] / attempts[name] if attempts[name] else None,
            )
            for name in models
        }

    def execution_report(self, project: str) -> dict[str, Any]:
        """Read the project's redacted local audit and inference totals."""
        self.get(project)
        events = self.records(project)
        return {
            "project_id": project,
            "events": [event.model_dump() for event in events],
            "inference": summarize_inference(events),
        }

    def spent(self, project: str) -> int:
        with self.connect() as conn:
            return self._spent(conn, project)

    def set_budget_limit(self, scope: BudgetScope, key: str, metric: BudgetMetric, maximum: int) -> None:
        if scope not in get_args(BudgetScope) or not key or (scope == "global" and key != "*"):
            raise FactoryError("Invalid budget scope or key")
        self._budget_units({metric: maximum})
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO scoped_budget_limit VALUES (?, ?, ?, ?) "
                "ON CONFLICT(scope, scope_key, metric) DO UPDATE SET maximum=excluded.maximum",
                (scope, key, metric, maximum),
            )

    def budget_usage(self, scope: BudgetScope, key: str, metric: BudgetMetric) -> int:
        with self.connect() as conn:
            return self._budget_used(conn, scope, key, metric)

    def set_commercial_routing(self, project_id: str, policy: CommercialRoutingPolicy) -> None:
        """Persist operator-supplied route edges and price ceilings outside agent artifacts."""
        value = CommercialRoutingPolicy.model_validate_json(policy.model_dump_json())
        with self.lock(project_id), self.connect() as conn:
            self._project_row(conn, project_id)
            conn.execute("INSERT INTO commercial_routing VALUES (?, ?) "
                         "ON CONFLICT(project) DO UPDATE SET policy=excluded.policy",
                         (project_id, value.model_dump_json()))

    def commercial_routing(self, project_id: str) -> CommercialRoutingPolicy:
        with self.connect() as conn:
            row = conn.execute("SELECT policy FROM commercial_routing WHERE project = ?", (project_id,)).fetchone()
        return CommercialRoutingPolicy.model_validate_json(row[0]) if row else CommercialRoutingPolicy()

    def reserve_inference(
        self, project: Project, context: BudgetContext, model: str, increments: dict[BudgetMetric, int],
        *, subscription: bool = False,
    ) -> tuple[BudgetReservation, int | None]:
        if context.project != project.id:
            raise FactoryError("The inference budget belongs to a different project")
        self._budget_units(increments)
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            scoped = self._reserve_budget(conn, context, increments, clamp_runtime=True)
            reservation = None
            if subscription:
                self._reserve_subscription(conn, project, model)
            elif "commercial_cost_microusd" in increments:
                reservation = self._reserve_charge(conn, project, increments["commercial_cost_microusd"])
            return scoped, reservation

    def settle_inference(
        self, project: Project, scoped: BudgetReservation, observed: dict[BudgetMetric, int],
        *, charge: int | None,
    ) -> None:
        self._budget_units(observed)
        over_budget = False
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT context FROM scoped_budget_reservation WHERE id = ?", (scoped.id,)).fetchone()
            if row is None:
                return
            if BudgetContext.model_validate_json(row[0]).project != project.id:
                raise FactoryError("The inference reservation belongs to a different project")
            exhausted = self._settle_budget(conn, scoped, observed)
            if charge is not None and "commercial_cost_microusd" in observed:
                self._settle_charge(conn, project, charge, observed["commercial_cost_microusd"])
                over_budget = self._spent(conn, project.id) > project.budget_microusd
        if exhausted:
            raise BudgetExhausted(*exhausted)
        if over_budget:
            raise FactoryError("Reported provider usage exceeded the reserved budget")

    def reserve_budget(
        self, context: BudgetContext, increments: dict[BudgetMetric, int], *, clamp_runtime: bool = False,
    ) -> BudgetReservation:
        self._budget_units(increments)
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            return self._reserve_budget(conn, context, increments, clamp_runtime=clamp_runtime)

    def _reserve_budget(
        self, conn: sqlite3.Connection, context: BudgetContext, increments: dict[BudgetMetric, int],
        *, clamp_runtime: bool,
    ) -> BudgetReservation:
        usage = {metric: amount for metric, amount in increments.items() if amount}
        reservation = uuid4().hex
        scopes = context.scopes()
        for scope, key in scopes.items():
            for metric, amount in usage.items():
                ceiling = self._budget_limit(conn, scope, key, metric)
                if ceiling is None:
                    continue
                remaining = ceiling - self._budget_used(conn, scope, key, metric)
                if amount <= remaining:
                    continue
                if clamp_runtime and metric == "local_runtime_ms" and remaining > 0:
                    usage[metric] = remaining
                    continue
                raise BudgetExhausted(scope, metric)
        for scope, key in scopes.items():
            for metric, amount in usage.items():
                self._adjust_budget(conn, scope, key, metric, amount)
        conn.execute("INSERT INTO scoped_budget_reservation VALUES (?, ?, ?)",
                     (reservation, context.model_dump_json(), encode(usage)))
        return BudgetReservation(id=reservation, usage=usage)

    def settle_budget(self, reservation: BudgetReservation, observed: dict[BudgetMetric, int]) -> None:
        self._budget_units(observed)
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            exhausted = self._settle_budget(conn, reservation, observed)
        if exhausted:
            raise BudgetExhausted(*exhausted)

    def _settle_budget(
        self, conn: sqlite3.Connection, reservation: BudgetReservation, observed: dict[BudgetMetric, int],
    ) -> tuple[BudgetScope, BudgetMetric] | None:
        exhausted: tuple[BudgetScope, BudgetMetric] | None = None
        row = conn.execute("SELECT context, usage FROM scoped_budget_reservation WHERE id = ?",
                           (reservation.id,)).fetchone()
        if row is None:
            return None
        context = BudgetContext.model_validate_json(row[0])
        reserved = json.loads(row[1])
        if observed.keys() - reserved.keys():
            raise FactoryError("Observed usage contains unreserved budget metrics")
        for scope, key in context.scopes().items():
            for metric, amount in observed.items():
                change = amount - reserved[metric]
                if not change:
                    continue
                self._adjust_budget(conn, scope, key, metric, change)
                ceiling = self._budget_limit(conn, scope, key, metric)
                if change > 0 and ceiling is not None and self._budget_used(conn, scope, key, metric) > ceiling:
                    exhausted = exhausted or (scope, metric)
        conn.execute("DELETE FROM scoped_budget_reservation WHERE id = ?", (reservation.id,))
        return exhausted

    @staticmethod
    def _budget_units(usage: dict[BudgetMetric, int]) -> None:
        if any(metric not in get_args(BudgetMetric) or type(amount) is not int or not 0 <= amount < 2**63
               for metric, amount in usage.items()):
            raise FactoryError("Invalid budget metric or quantity")

    @staticmethod
    def _budget_limit(conn: sqlite3.Connection, scope: BudgetScope, key: str, metric: BudgetMetric) -> int | None:
        keys = (key, "*") if scope == "request" else (key, key)
        row = conn.execute(
            "SELECT MIN(maximum) FROM scoped_budget_limit WHERE scope = ? AND metric = ? "
            "AND scope_key IN (?, ?)", (scope, metric, *keys),
        ).fetchone()
        return row[0]

    @staticmethod
    def _budget_used(conn: sqlite3.Connection, scope: BudgetScope, key: str, metric: BudgetMetric) -> int:
        row = conn.execute("SELECT amount FROM scoped_budget_usage WHERE scope = ? AND scope_key = ? AND metric = ?",
                           (scope, key, metric)).fetchone()
        return row[0] if row else 0

    @staticmethod
    def _adjust_budget(conn: sqlite3.Connection, scope: BudgetScope, key: str, metric: BudgetMetric, delta: int) -> None:
        updated = Store._budget_used(conn, scope, key, metric) + delta
        conn.execute("INSERT INTO scoped_budget_usage VALUES (?, ?, ?, ?) "
                     "ON CONFLICT(scope, scope_key, metric) DO UPDATE SET amount=excluded.amount",
                     (scope, key, metric, updated))


    def subscription_calls(self, project: str) -> dict[str, int]:
        with self.connect() as conn:
            return dict(
                conn.execute(
                    "SELECT model, COUNT(*) FROM subscription_calls WHERE project = ? GROUP BY model",
                    (project,),
                )
            )

    def reserve_subscription(self, project: Project, model: str) -> None:
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._reserve_subscription(conn, project, model)

    def _reserve_subscription(self, conn: sqlite3.Connection, project: Project, model: str) -> None:
        count = conn.execute(
            "SELECT COUNT(*) FROM subscription_calls WHERE project = ?", (project.id,)
        ).fetchone()[0]
        if count >= project.subscription_call_limit:
            raise FactoryError("Subscription call allowance exhausted")
        conn.execute(
            "INSERT INTO subscription_calls(project,model) VALUES (?,?)", (project.id, model)
        )

    def _spent(self, conn: sqlite3.Connection, project: str) -> int:
        return int(
            conn.execute(
                "SELECT COALESCE(SUM(amount),0) FROM spend WHERE project = ?", (project,)
            ).fetchone()[0]
        )

    def reserve(self, project: Project, amount: int) -> int:
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            return self._reserve_charge(conn, project, amount)

    def _reserve_charge(self, conn: sqlite3.Connection, project: Project, amount: int) -> int:
        if self._spent(conn, project.id) + amount > project.budget_microusd:
            raise FactoryError("Commercial model budget exhausted")
        cursor = conn.execute(
            "INSERT INTO spend(project,amount) VALUES (?,?)", (project.id, amount)
        )
        return int(cursor.lastrowid or 0)

    def settle(self, project: Project, reservation: int, actual: int) -> None:
        with self.connect() as conn:
            self._settle_charge(conn, project, reservation, actual)
        if self.spent(project.id) > project.budget_microusd:
            raise FactoryError("Reported provider usage exceeded the reserved budget")

    @staticmethod
    def _settle_charge(conn: sqlite3.Connection, project: Project, reservation: int, actual: int) -> None:
        conn.execute("UPDATE spend SET amount = ? WHERE seq = ? AND project = ?", (actual, reservation, project.id))
