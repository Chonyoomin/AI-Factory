import hashlib
import json
import os
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, get_args

import yaml
from pydantic import Field, ValidationError, field_validator, model_validator

from factory.schemas import Contract, Identifier, Tool, ValidationCategory, ValidationProfileKind

AGENT_IDS = (
    "intent",
    "prd",
    "ingestion",
    "architect",
    "planner",
    "coder",
    "tester",
    "debugger",
    "documentation",
    "reviewer",
    "integrator",
    "overseer",
    "execution_evaluator",
    "functional_evaluator",
    "user_simulator",
    "bug_detector",
    "regression_evaluator",
    "security_evaluator",
    "final_evaluator",
)


class FactoryError(Exception):
    """An operator-facing failure with no raw provider or process internals."""


class UniqueKeys(yaml.SafeLoader):
    def construct_mapping(self, node: Any, deep: bool = False) -> dict[Any, Any]:
        result = super().construct_mapping(node, deep)
        if len(result) != len(node.value):
            raise FactoryError("Duplicate YAML keys are forbidden")
        return result


def read_yaml(path: Path, markdown: bool = False) -> Any:
    value = path.read_text(encoding="utf-8")
    if markdown:
        blocks = re.findall(r"^```ya?ml\s*\n(.*?)^```[ \t]*$", value, re.MULTILINE | re.DOTALL)
        if len(blocks) != 1:
            raise FactoryError(f"{path.name} must contain exactly one YAML block")
        value = blocks[0]
    return yaml.load(value, Loader=UniqueKeys)


def env_value(value: str | int | None) -> str | None:
    if value is None:
        return None
    value = str(value)
    match = re.fullmatch(r"\$\{([A-Z][A-Z0-9_]*)(?::-(.+))?\}", value)
    return (os.getenv(match[1]) or match[2]) if match else value


class AgentSpec(Contract):
    responsibility: str
    prompt: str
    output: str
    context: list[str]
    tools: list[Tool]
    timeout_seconds: int = Field(gt=0, le=900)
    retries: int = Field(ge=0, le=3)
    escalation: Literal["human"] = "human"


class AgentConfig(Contract):
    version: Literal[1]
    agents: dict[Identifier, AgentSpec]


class ModelSpec(Contract):
    provider: Literal["openai_compatible", "anthropic", "codex_adapter", "claude_cli", "codex_cli"]
    model: str
    endpoint: str | None = None
    credential_env: str | None = None
    context_tokens: int | str
    concurrency: int = Field(default=1, ge=1, le=8)
    timeout_seconds: int = Field(default=120, gt=0, le=900)
    reasoning: Literal["none", "openai", "anthropic_adaptive", "ollama_disabled"] = "none"
    structured: bool = True
    input_microusd_per_token: int | None = Field(default=None, ge=0)
    output_microusd_per_token: int | None = Field(default=None, ge=0)
    managed_input_tokens: int = Field(default=0, ge=0, le=32000)
    agent_models: dict[Identifier, str] = Field(default_factory=dict)

    @property
    def commercial(self) -> bool:
        return self.provider != "openai_compatible"

    @property
    def subscription(self) -> bool:
        return self.provider in {"claude_cli", "codex_cli"}

    @field_validator("reasoning", mode="before")
    @classmethod
    def resolve_reasoning(cls, value: Any) -> Any:
        return env_value(value) if isinstance(value, str) else value

    @model_validator(mode="after")
    def compatibility(self) -> "ModelSpec":
        supported = {
            "openai_compatible": {"none", "ollama_disabled"},
            "anthropic": {"none", "anthropic_adaptive"},
            "codex_adapter": {"none", "openai"},
            "claude_cli": {"none"},
            "codex_cli": {"none", "openai"},
        }
        if self.reasoning not in supported[self.provider]:
            raise ValueError("Reasoning control is unsupported by this adapter")
        if (self.provider == "openai_compatible") != (self.endpoint is not None):
            raise ValueError("Only the local adapter takes a configurable endpoint")
        if self.commercial and not self.subscription and not self.credential_env:
            raise ValueError("Commercial adapters require an explicit credential variable")
        if self.subscription and any(
            value is not None
            for value in (
                self.credential_env,
                self.input_microusd_per_token,
                self.output_microusd_per_token,
            )
        ):
            raise ValueError("Subscription adapters use native sign-in and a call allowance")
        if self.agent_models and (
            not self.subscription or set(self.agent_models) != set(AGENT_IDS)
            or any(not model.strip() or model == "default" for model in self.agent_models.values())
        ):
            raise ValueError("Subscription agent models must assign all agents explicit model IDs")
        if self.managed_input_tokens and not self.subscription:
            raise ValueError("Only native CLI adapters have managed input overhead")
        return self


class ModelConfig(Contract):
    version: Literal[1]
    models: dict[Identifier, ModelSpec]
    agents: dict[Identifier, Identifier]
    subscription_alternatives: dict[Identifier, Identifier] = Field(default_factory=dict)


class SkillSpec(Contract):
    source: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    upstream_path: str
    license: str
    guidance: str
    files: dict[str, str]
    requires: list[Identifier] = Field(default_factory=list)


class SkillConfig(Contract):
    version: Literal[1]
    skills: dict[Identifier, SkillSpec]
    agents: dict[Identifier, list[Identifier]]


class Effort(Contract):
    max_input_tokens: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)


class RoutePolicy(Contract):
    allow_commercial_fallback: bool
    fallback_models: dict[Identifier, Identifier] = Field(default_factory=dict)
    max_retries: int = Field(ge=0, le=3)


class AdaptiveEffort(Contract):
    enabled: bool = False
    minimum: Literal["minimal", "low", "medium", "high", "maximum"]
    maximum: Literal["minimal", "low", "medium", "high", "maximum"]

    @model_validator(mode="after")
    def check_order(self) -> "AdaptiveEffort":
        levels = ("minimal", "low", "medium", "high", "maximum")
        if levels.index(self.minimum) > levels.index(self.maximum):
            raise ValueError("Adaptive effort minimum exceeds its maximum")
        return self


class RouterConfig(Contract):
    version: Literal[1]
    effort_profiles: dict[Identifier, Effort]
    agents: dict[Identifier, Identifier]
    routing: RoutePolicy
    adaptive_effort: dict[Identifier, AdaptiveEffort] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_adaptive_effort(self) -> "RouterConfig":
        for role, policy in self.adaptive_effort.items():
            if role not in self.agents or {policy.minimum, policy.maximum} - self.effort_profiles.keys():
                raise ValueError("Adaptive effort refers to an unknown role or profile")
        return self


class CommandSpec(Contract):
    argv: list[str] = Field(min_length=1)
    tools: list[Literal["execute_command", "run_tests", "launch_application"]]
    red_exit_code: int | None = Field(default=None, ge=1, le=125)


class SecurityConfig(Contract):
    version: Literal[1]
    image: str
    cpus: float = Field(gt=0, le=8)
    memory: str = Field(pattern=r"^[1-9][0-9]*[mg]$")
    pids: int = Field(gt=0, le=512)
    timeout_seconds: int = Field(gt=0, le=300)
    max_file_bytes: int = Field(gt=0, le=2_000_000)
    max_workspace_bytes: int = Field(gt=0, le=100_000_000)
    max_workspace_files: int = Field(gt=0, le=20_000)
    commands: dict[Identifier, CommandSpec]
    write_paths: list[str]
    test_paths: list[str]
    protected_names: list[str]


class ProfileCheck(Contract):
    command: Identifier | None = None
    mandatory: bool = True


class ValidationProfile(Contract):
    checks: dict[ValidationCategory, ProfileCheck]
    protected_paths: list[str] = Field(default_factory=list, max_length=200)

    @model_validator(mode="after")
    def verify_checks(self) -> "ValidationProfile":
        for path in self.protected_paths:
            parts = path.removesuffix("/").split("/")
            if any(part in {"", ".", ".."} or not re.fullmatch(r"[A-Za-z0-9_. -]+", part) for part in parts):
                raise ValueError("Protected review paths must be workspace-relative files or directory scopes")
        if set(self.checks) != set(get_args(ValidationCategory)):
            raise ValueError("A validation profile must cover every validation category")
        for category, check in self.checks.items():
            if category == "unauthorized_changes":
                if check.command is not None or not check.mandatory:
                    raise ValueError("Workspace integrity is a mandatory built-in validation check")
            elif check.command is None:
                raise ValueError("Validation checks must name an authorized command")
        return self


class ValidationProfiles(Contract):
    profiles: dict[ValidationProfileKind, ValidationProfile]
    projects: dict[Identifier, ValidationProfileKind] = Field(default_factory=dict)

    @model_validator(mode="after")
    def verify_projects(self) -> "ValidationProfiles":
        if set(self.projects.values()) - self.profiles.keys():
            raise ValueError("A project selects an undefined validation profile")
        return self

    def verify_commands(self, security: SecurityConfig) -> None:
        for profile in self.profiles.values():
            for check in profile.checks.values():
                if check.command is not None:
                    command = security.commands.get(check.command)
                    if command is None or "run_tests" not in command.tools:
                        raise FactoryError("A validation profile command is outside the run_tests allowlist")


class Settings:
    def project_workspace(self, name: str) -> Path:
        """Select a Git workspace directly under the sibling Projects directory."""
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name) or re.fullmatch(
            r"CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", name, re.IGNORECASE
        ):
            raise FactoryError("Project folder must be a single portable directory name")

        projects = self.root.parent / "Projects"
        workspace = projects / name
        try:
            for directory in (projects, workspace):
                if directory.is_symlink() or directory.is_junction():
                    raise FactoryError("Named project paths cannot use directory links")
                if directory.resolve(strict=True) != directory or not directory.is_dir():
                    raise FactoryError("Named project path must be a directory below Projects")
        except (OSError, RuntimeError) as exc:
            raise FactoryError("Named project directory could not be resolved below Projects") from exc
        return workspace

    def __init__(self, root: Path, *, subscriptions: bool = False,
                 documents: dict[str, Any] | None = None):
        self.root = root.resolve(strict=True)
        self.subscriptions = subscriptions
        self._verify_snapshot()
        self.documents = documents if documents is not None else self.read_documents(self.root)
        self.agents = AgentConfig.model_validate(self.documents["AGENTS.md"])
        self.models = ModelConfig.model_validate(self.documents["MODELS.md"])
        alternatives = self.models.subscription_alternatives
        for original, replacement in alternatives.items():
            source = self.models.models.get(original)
            target = self.models.models.get(replacement)
            if (
                not source
                or not target
                or (source.provider, target.provider)
                not in {
                    ("anthropic", "claude_cli"),
                    ("codex_adapter", "codex_cli"),
                }
            ):
                raise FactoryError("Invalid subscription replacement for model assignment")
        if subscriptions:
            self.models.agents = {
                name: alternatives.get(model, model) for name, model in self.models.agents.items()
            }
            provider = os.getenv("FACTORY_SUBSCRIPTION_PROVIDER", "hybrid")
            if provider not in {"hybrid", "claude", "codex"}:
                raise FactoryError("FACTORY_SUBSCRIPTION_PROVIDER must be hybrid, claude or codex")
            if provider != "hybrid":
                selected = alternatives.get(provider)
                if selected is None:
                    raise FactoryError("The selected subscription provider is not configured")
                self.models.agents = {name: selected for name in self.models.agents}
        self.skills = SkillConfig.model_validate(self.documents["SKILLS.md"])
        self.router = RouterConfig.model_validate(self.documents["ROUTER.md"])
        security_document = self.documents["configs/security.yaml"]
        security = dict(security_document) if isinstance(security_document, dict) else security_document
        profiles = security.pop("validation_profiles", None) if isinstance(security, dict) else None
        self.security = SecurityConfig.model_validate(security)
        self.validation_profiles = ValidationProfiles.model_validate(profiles) if profiles is not None else None
        if self.validation_profiles is not None:
            self.validation_profiles.verify_commands(self.security)
        ids = set(AGENT_IDS)
        if any(
            set(mapping) != ids
            for mapping in (self.agents.agents, self.models.agents, self.router.agents)
        ):
            raise FactoryError("Agent, model and effort registries must cover all 19 agent IDs")
        if (
            set(self.models.agents.values()) | set(self.router.routing.fallback_models.values())
        ) - self.models.models.keys():
            raise FactoryError("Unknown model assignment")
        if subscriptions and any(
            self.models.models[key].commercial and not self.models.models[key].subscription
            for key in self.active_models
        ):
            raise FactoryError("The subscription profile has an active usage-billed API assignment")
        if set(self.router.routing.fallback_models) - ids:
            raise FactoryError("Unknown agent fallback assignment")
        if set(self.router.agents.values()) - self.router.effort_profiles.keys():
            raise FactoryError("Unknown effort profile")
        if self.skills.agents.keys() - ids or any(
            set(names) - self.skills.skills.keys() for names in self.skills.agents.values()
        ):
            raise FactoryError("Unknown agent or skill assignment")
        commands = [tuple(spec.argv) for spec in self.security.commands.values()]
        if len(commands) != len(set(commands)):
            raise FactoryError("Duplicate command authorization")

    @staticmethod
    def read_documents(root: Path) -> dict[str, Any]:
        documents = {name: read_yaml(root / name, True) for name in ("AGENTS.md", "MODELS.md", "SKILLS.md", "ROUTER.md")}
        documents["configs/security.yaml"] = read_yaml(root / "configs/security.yaml")
        evaluation = root / "EVALUATION.md"
        documents["EVALUATION.md"] = evaluation.read_text(encoding="utf-8") if evaluation.is_file() else ""
        return documents

    @property
    def configuration_revision(self) -> str:
        effective = {name: getattr(self, name).model_dump()
                     for name in ("agents", "models", "skills", "router", "security")}
        effective["validation_profiles"] = self.validation_profiles.model_dump() if self.validation_profiles else None
        effective["evaluation"] = self.documents["EVALUATION.md"]
        effective["subscriptions"] = self.subscriptions
        return hashlib.sha256(json.dumps(effective, sort_keys=True, ensure_ascii=True).encode()).hexdigest()

    def resolve_settings(
        self, *, defaults: dict[str, Any], budget_ceiling: int, allow_external_models: bool,
        project: dict[str, Any] | None = None, task: dict[str, Any] | None = None,
        fallback: dict[str, Any] | None = None, project_authorized: bool = False, task_authorized: bool = False,
    ) -> dict[str, Any]:
        """Resolve approved run settings and enforce the operator's mandatory limits."""
        if type(budget_ceiling) is not int or budget_ceiling < 0 or type(allow_external_models) is not bool:
            raise FactoryError("Invalid mandatory limits")
        result = {"timeout_seconds": self.security.timeout_seconds, "budget_microusd": 0, "external_models": False}
        effective = {**(fallback or {}), **defaults}
        if project_authorized:
            effective.update(project or {})
        if task_authorized:
            effective.update(task or {})
        if effective.keys() - result.keys():
            raise FactoryError("Unknown configurable run setting")
        result.update(effective)
        timeout, budget, external = (result[name] for name in ("timeout_seconds", "budget_microusd", "external_models"))
        if type(timeout) is not int or timeout < 1 or type(budget) is not int or budget < 0 or type(external) is not bool:
            raise FactoryError("Invalid configurable run setting")
        return {"timeout_seconds": min(timeout, self.security.timeout_seconds),
                "budget_microusd": min(budget, budget_ceiling),
                "external_models": external and allow_external_models}

    @property
    def active_models(self) -> set[str]:
        return set(self.models.agents.values())

    def _verify_snapshot(self) -> None:
        manifest = self.root / "BOOTSTRAP-MANIFEST.json"
        if not manifest.exists():
            return
        try:
            entries = json.loads(manifest.read_text(encoding="utf-8"))["files"]
            if not isinstance(entries, dict) or not entries:
                raise ValueError
            for relative, expected in entries.items():
                path = self.root / relative
                if (
                    not path.resolve(strict=True).is_relative_to(self.root)
                    or path.is_symlink()
                    or hashlib.sha256(path.read_bytes()).hexdigest() != expected
                ):
                    raise ValueError
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise FactoryError("Frozen bootstrap files failed manifest verification") from exc



class ConfigurationRegistry:
    """Manage the operator's configuration revisions and reload receipts."""

    def __init__(self, root: Path, state: Path, *, subscriptions: bool = False):
        self.root = root.resolve()
        self.database = state.resolve() / "configuration.sqlite3"
        self.subscriptions = subscriptions
        self.scope = json.dumps([str(self.root), subscriptions])

    @contextmanager
    def _connect(self):
        self.database.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.database, timeout=10)
        try:
            with connection:
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS config_active (scope TEXT PRIMARY KEY, revision TEXT NOT NULL, documents TEXT NOT NULL)"
                )
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS config_audit (seq INTEGER PRIMARY KEY, scope TEXT NOT NULL, "
                    "status TEXT NOT NULL, revision TEXT, detail TEXT)"
                )
                yield connection
        finally:
            connection.close()

    def _active_row(self, connection):
        return connection.execute(
            "SELECT revision, documents FROM config_active WHERE scope = ?", (self.scope,),
        ).fetchone()

    def active(self) -> Settings:
        if self.database.exists():
            with self._connect() as connection:
                row = self._active_row(connection)
            if row:
                settings = Settings(self.root, subscriptions=self.subscriptions, documents=json.loads(row[1]))
                if settings.configuration_revision != row[0]:
                    raise FactoryError("Stored configuration revision no longer matches the effective settings")
                return settings
        return Settings(self.root, subscriptions=self.subscriptions)

    def reload(self) -> dict[str, Any]:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            previous = self._active_row(connection)
            try:
                settings = Settings(self.root, subscriptions=self.subscriptions)
                if previous:
                    self._require_same_policy(json.loads(previous[1]), settings.documents)
                revision = settings.configuration_revision
            except (FactoryError, ValidationError, OSError, yaml.YAMLError, TypeError) as exc:
                revision = previous[0] if previous else None
                return self._record(connection, "rejected", revision, type(exc).__name__)
            connection.execute(
                "INSERT INTO config_active VALUES (?, ?, ?) ON CONFLICT(scope) DO UPDATE SET "
                "revision = excluded.revision, documents = excluded.documents",
                (self.scope, revision, json.dumps({
                    **settings.documents, "MODELS.md": settings.models.model_dump(),
                }, sort_keys=True)),
            )
            return self._record(connection, "active", revision, None)

    @staticmethod
    def _require_same_policy(previous: dict[str, Any], current: dict[str, Any]) -> None:
        for name in ("configs/security.yaml", "EVALUATION.md"):
            if previous[name] != current[name]:
                raise FactoryError("Reload cannot alter mandatory security or evaluation policy")
        for role, old in previous["AGENTS.md"]["agents"].items():
            active = current["AGENTS.md"]["agents"][role]
            if any(old[field] != active[field] for field in ("tools", "prompt", "output")):
                raise FactoryError("Reload cannot alter the agent authorization boundary")

    def _record(self, connection, status: str, revision: str | None, detail: str | None) -> dict[str, Any]:
        connection.execute("INSERT INTO config_audit(scope, status, revision, detail) VALUES (?, ?, ?, ?)",
                           (self.scope, status, revision, detail))
        return {"status": status, "revision": revision, "detail": detail}

    def status(self) -> dict[str, Any]:
        if not self.database.exists():
            return {"revision": None, "audit": []}
        with self._connect() as connection:
            active = self._active_row(connection)
            audit = [{"status": status, "revision": revision, "detail": detail}
                     for status, revision, detail in connection.execute(
                "SELECT status, revision, detail FROM config_audit WHERE scope = ? ORDER BY seq", (self.scope,),
            )]
        return {"revision": active[0] if active else None, "audit": audit}

    def diagnose(self) -> dict[str, Any]:
        active = self.status()["revision"]
        try:
            settings = Settings(self.root, subscriptions=self.subscriptions)
            if active is not None:
                self.active()
        except (FactoryError, ValidationError, OSError, yaml.YAMLError, TypeError) as exc:
            return {"valid": False, "active_revision": active, "error": type(exc).__name__}
        return {"valid": True, "active_revision": active or settings.configuration_revision,
                "input_revision": settings.configuration_revision}
