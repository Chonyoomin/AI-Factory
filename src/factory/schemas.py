from collections import Counter
from graphlib import CycleError, TopologicalSorter
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")]
Text = Annotated[str, Field(min_length=1)]
Tool = Literal[
    "read_file",
    "list_directory",
    "search_files",
    "search_symbols",
    "create_file",
    "apply_patch",
    "execute_command",
    "run_tests",
    "git_status",
    "git_diff",
    "git_commit",
    "store_artifact",
    "load_artifact",
    "launch_application",
]
Severity = Literal["low", "medium", "high", "critical"]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class SourceSection(Contract):
    source: Text
    locator: Text
    text: Text


class Intent(Contract):
    markdown: Text
    confirmed_decisions: list[str]
    assumptions: list[str]


class PRDValidation(Contract):
    accepted: bool
    gaps: list[str]
    material_changes: bool
    summary: Text
    proposed_markdown: str | None = None


class Requirement(Contract):
    id: Identifier
    statement: Text
    sources: list[Text] = Field(min_length=1)
    acceptance: list[Text] = Field(min_length=1)


class Issue(Contract):
    id: Identifier
    title: Text
    requirement_ids: list[Identifier] = Field(min_length=1)
    dependencies: list[Identifier]


class Ingestion(Contract):
    requirements: list[Requirement] = Field(min_length=1)
    issues: list[Issue] = Field(min_length=1)

    @model_validator(mode="after")
    def traceability(self) -> "Ingestion":
        requirement_ids = unique_ids([item.id for item in self.requirements])
        dependency_order({item.id: item.dependencies for item in self.issues}, len(self.issues))
        covered = {rid for issue in self.issues for rid in issue.requirement_ids}
        if covered != requirement_ids:
            raise ValueError("Issues must reference every requirement and only known requirements")
        return self


class Architecture(Contract):
    markdown: Text
    decisions: list[Text]
    review: Text


class AgentTask(Contract):
    task_id: Identifier
    requirement_ids: list[Identifier] = Field(min_length=1)
    agent_id: Literal["coder"] = "coder"
    objective: Text
    dependencies: list[Identifier]
    allowed_paths: list[Text] = Field(min_length=1)
    acceptance_criteria: list[Text] = Field(min_length=1)
    validation_commands: list[list[Text]] = Field(min_length=1)
    retry_limit: int = Field(default=3, ge=0, le=3)


class Plan(Contract):
    tasks: list[AgentTask] = Field(min_length=1, max_length=100)

    def ordered(self) -> list[AgentTask]:
        by_id = {task.task_id: task for task in self.tasks}
        order = dependency_order(
            {key: val.dependencies for key, val in by_id.items()}, len(self.tasks)
        )
        return [by_id[key] for key in order]

    @model_validator(mode="after")
    def acyclic(self) -> "Plan":
        self.ordered()
        return self


def unique_ids(ids: list[str]) -> set[str]:
    if any(count > 1 for count in Counter(ids).values()):
        raise ValueError("Duplicate identifiers")
    return set(ids)


def dependency_order(graph: dict[str, list[str]], count: int) -> tuple[str, ...]:
    if len(graph) != count or any(dep not in graph for deps in graph.values() for dep in deps):
        raise ValueError("Duplicate identifiers or unknown dependencies")
    try:
        return tuple(TopologicalSorter(graph).static_order())
    except CycleError as exc:
        raise ValueError("Dependency cycle") from exc


class Finding(Contract):
    severity: Severity
    summary: Text
    evidence: list[Text] = Field(min_length=1)
    blocking: bool


class Review(Contract):
    approved: bool
    findings: list[Finding]
    summary: Text


class Defect(Contract):
    id: Identifier
    requirement_ids: list[Identifier]
    severity: Severity
    steps: list[Text]
    expected: Text
    actual: Text
    evidence: list[Text]
    blocking: bool
    reproducible: bool


class Evaluation(Contract):
    passed: bool
    covered_requirements: list[Identifier]
    findings: list[Finding]
    defects: list[Defect]
    summary: Text


class FileChange(Contract):
    path: Text
    content: str
    before_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class ToolCall(Contract):
    name: Tool
    path: str | None = None
    query: str | None = None
    command: list[str] | None = None
    artifact: str | None = None
    content: str | None = None


class AgentContext(Contract):
    project_id: Identifier
    objective: Text
    task: AgentTask | None = None
    evidence: dict[str, Any] = Field(default_factory=dict)
    answers: list[Text] = Field(default_factory=list)


class AgentResult(Contract):
    summary: Text
    question: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    changes: list[FileChange] = Field(default_factory=list, max_length=12)
    tools: list[ToolCall] = Field(default_factory=list, max_length=8)


class Validation(Contract):
    command: list[str]
    environment: Text
    exit_code: int
    stdout: str
    stderr: str
    duration_ms: int
    timed_out: bool = False

    @property
    def passed(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


class Approval(Contract):
    gate: Literal["prd", "plan", "checkpoint"]
    fingerprint: Text
    approved: bool
    actor: Text


class Usage(Contract):
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    reasoning_tokens: int | None = Field(default=None, ge=0)
    cached_tokens: int | None = Field(default=None, ge=0)
    estimated_cost_microusd: int | None = Field(default=None, ge=0)


class ModelRequest(Contract):
    instructions: Text
    prompt: Text
    schema_: dict[str, Any]
    effort: Text
    max_output_tokens: int = Field(gt=0)


class ModelResponse(Contract):
    content: Text
    usage: Usage = Field(default_factory=Usage)
    effective_controls: dict[str, Any] = Field(default_factory=dict)


class ExecutionRecord(Contract):
    sequence: int
    project_id: Identifier
    time: Text
    kind: Text
    data: dict[str, Any]
