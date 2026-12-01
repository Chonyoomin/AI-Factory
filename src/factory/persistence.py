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
from typing import Any, Literal

from pydantic import Field

from factory.config import FactoryError
from factory.schemas import Contract, ExecutionRecord, Identifier

SECRET_PATTERNS = (
    re.compile(
        r"(?:sk-(?:ant-)?[A-Za-z0-9_\-]{12,}|gh[pousr]_[A-Za-z0-9_]{12,}|github_pat_[A-Za-z0-9_]{12,})"
    ),
    re.compile(
        r"(?i)(?:bearer\s+|(?:api[_-]?key|password|token)\s*[=:]\s*[\"']?)[A-Za-z0-9_./+\-]{6,}"
    ),
)


def redact(value: str) -> str:
    for name, secret in os.environ.items():
        if len(secret) >= 6 and re.search(r"(?:KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)", name, re.I):
            value = value.replace(secret, "[REDACTED]")
    for pattern in SECRET_PATTERNS:
        value = pattern.sub("[REDACTED]", value)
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
    inventory: dict[str, str] = Field(default_factory=dict)
    baseline: dict[str, str] = Field(default_factory=dict)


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
                CREATE TABLE IF NOT EXISTS spend (
                    seq INTEGER PRIMARY KEY, project TEXT NOT NULL, amount INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS subscription_calls (
                    seq INTEGER PRIMARY KEY, project TEXT NOT NULL, model TEXT NOT NULL
                );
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

    def get(self, project_id: str) -> Project:
        with self.connect() as conn:
            row = conn.execute("SELECT value FROM project WHERE id = ?", (project_id,)).fetchone()
        if row is None:
            raise FactoryError(f"Unknown project {project_id}")
        return Project.model_validate_json(row[0])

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
            self._log(conn, project.id, kind, data or {})

    def _artifacts(self, conn: sqlite3.Connection, project: str, artifacts: dict[str, Any]) -> None:
        conn.executemany(
            "INSERT OR REPLACE INTO artifact VALUES (?, ?, ?)",
            [(project, name, encode(clean(value))) for name, value in artifacts.items()],
        )

    def artifact(self, project: str, name: str) -> Any:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT value FROM artifact WHERE project = ? AND name = ?", (project, name)
            ).fetchone()
        if row is None:
            raise FactoryError(f"No artifact named {name}")
        return json.loads(row[0])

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
        conn.execute(
            "INSERT INTO audit(project,time,kind,value) VALUES (?,?,?,?)",
            (project, datetime.now(UTC).isoformat(), kind, encode(clean(data))),
        )

    def records(self, project: str) -> list[ExecutionRecord]:
        with self.connect() as conn:
            return [
                ExecutionRecord(sequence=s, project_id=project, time=t, kind=k, data=json.loads(v))
                for s, t, k, v in conn.execute(
                    "SELECT seq,time,kind,value FROM audit WHERE project = ? ORDER BY seq",
                    (project,),
                )
            ]

    def spent(self, project: str) -> int:
        with self.connect() as conn:
            return self._spent(conn, project)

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
            if self._spent(conn, project.id) + amount > project.budget_microusd:
                raise FactoryError("Commercial model budget exhausted")
            cursor = conn.execute(
                "INSERT INTO spend(project,amount) VALUES (?,?)", (project.id, amount)
            )
            return int(cursor.lastrowid or 0)

    def settle(self, project: Project, reservation: int, actual: int) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE spend SET amount = ? WHERE seq = ?", (actual, reservation))
        if self.spent(project.id) > project.budget_microusd:
            raise FactoryError("Reported provider usage exceeded the reserved budget")
