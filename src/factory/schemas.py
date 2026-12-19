from collections import Counter
from enum import StrEnum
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
    ambiguities: list[str] = Field(default_factory=list)


class Constraint(Contract):
    kind: Literal["security", "performance", "accessibility", "other"]
    statement: Text
    scope: Literal["shared", "issue"] = "issue"


class IssueScenario(Contract):
    outcome: Literal["intended", "blocked"]
    exercise: Text
    expected: Text


class Requirement(Contract):
    id: Identifier
    statement: Text
    sources: list[Text] = Field(min_length=1)
    acceptance: list[Text] = Field(min_length=1)
    constraints: list[Constraint] = Field(default_factory=list)


class Issue(Contract):
    id: Identifier
    title: Text
    requirement_ids: list[Identifier] = Field(min_length=1)
    dependencies: list[Identifier]

    outcome: Text | None = None
    prd_references: list[Text] = Field(default_factory=list)
    intent_reference: Text | None = None
    constraints: list[Constraint] = Field(default_factory=list)
    acceptance_criteria: list[Text] = Field(default_factory=list)
    behavioral_tests: list[Text] = Field(default_factory=list)
    evaluation_scenarios: list[IssueScenario] = Field(default_factory=list)
    boundaries: list[Text] = Field(default_factory=list)
    human_intervention: list[Text] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_outcomes(self) -> "Issue":
        unique_ids(self.requirement_ids)
        unique_ids(self.dependencies)
        if self.evaluation_scenarios and {case.outcome for case in self.evaluation_scenarios} != {
            "intended", "blocked"
        }:
            raise ValueError("Issue scenarios must cover intended and blocked outcomes")
        return self


class Ingestion(Contract):
    requirements: list[Requirement] = Field(min_length=1)
    issues: list[Issue] = Field(min_length=1)

    @model_validator(mode="after")
    def traceability(self) -> "Ingestion":
        requirement_ids = unique_ids([item.id for item in self.requirements])
        dependency_order({item.id: item.dependencies for item in self.issues}, len(self.issues))
        covered = {rid for issue in self.issues for rid in issue.requirement_ids}
        if covered != requirement_ids:
            detail = f"uncovered {sorted(requirement_ids - covered)}; unknown {sorted(covered - requirement_ids)}"
            raise ValueError(f"Issues must reference every requirement and only known requirements ({detail})")
        return self


class Architecture(Contract):
    markdown: Text
    decisions: list[Text]
    review: Text


class TaskState(StrEnum):
    CREATED = "CREATED"
    READY = "READY"
    IN_PROGRESS = "IN_PROGRESS"
    VALIDATING = "VALIDATING"
    UNDER_REVIEW = "UNDER_REVIEW"
    CHANGES_REQUESTED = "CHANGES_REQUESTED"
    EVALUATING = "EVALUATING"
    APPROVED = "APPROVED"
    COMMITTED = "COMMITTED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    RETRYING = "RETRYING"
    BLOCKED = "BLOCKED"
    ESCALATED = "ESCALATED"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    CANCELLED = "CANCELLED"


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


class TaskWorktree(Contract):
    project_id: Identifier
    task_id: Identifier
    checkpoint_id: Text
    worktree: Text
    branch: Text
    base: Text
    checkpoint: str | None = None
    integration: str | None = None
    integration_base: str | None = None
    rollback: str | None = None
    pending_target: str | None = None
    pending_revision: str | None = None
    pending_operation: Literal["integrate", "rollback"] | None = None


class TaskIntegrationResult(Contract):
    revision: str | None = None
    conflict: bool = False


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


FailureKind = Literal[
    "insufficient_reasoning", "missing_context", "truncated_output", "invalid_schema",
    "implementation_defect", "tool_failure", "infrastructure_failure", "missing_capability",
    "unresolved_requirement",
]
RecoveryStep = Literal[
    "deterministic", "local_qwen", "higher_local_effort", "codex_diagnosis", "claude_intervention", "human",
]


class FailureObservation(Contract):
    kind: FailureKind
    detail: Text
    missing_context: list[str] = Field(default_factory=list, max_length=12)
    reasoning_justification: Text | None = None


class FailureEvidence(FailureObservation):
    action: Text


class RecoveryRoute(Contract):
    step: RecoveryStep
    model: Identifier
    effort: Literal["minimal", "low", "medium", "high", "maximum"]
    evidence: FailureEvidence


class RecoveryState(Contract):
    revision: str
    origin: str
    evidence: FailureEvidence
    limit: int = Field(ge=0, le=6)
    position: int = Field(default=0, ge=0, le=6)
    in_flight: RecoveryStep | None = None


class Review(Contract):
    approved: bool
    recovery: FailureObservation | None = None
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


class ObservedDefect(Contract):
    bug_id: Identifier
    requirement_ids: list[Identifier]
    severity: Severity
    source_agent: Identifier
    reproducible: bool
    steps_to_reproduce: list[str]
    expected_behavior: str
    actual_behavior: str
    evidence: list[dict[str, Any] | str]
    blocking: bool
    status: Text


DefectPhase = Literal[
    "detected", "reproduced", "unreproducible", "regression_test", "correction_task",
    "implemented", "validated", "re_evaluated", "closed", "escalated",
]


class DefectTransition(Contract):
    defect_id: Identifier
    phase: DefectPhase
    role: Identifier
    revision: Text
    task_id: Identifier
    artifact: str | None = None
    evidence: dict[str, Any]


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


ValidationProfileKind = Literal["python_cli", "api", "web"]
ValidationCategory = Literal[
    "syntax", "formatting", "linting", "types", "unit", "integration", "regression",
    "build", "security", "dependencies", "unauthorized_changes",
]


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


ProjectEvaluationEvent = Literal[
    "implementation_attempt", "task_completed", "phase_completed", "feature_completed",
    "milestone_completed", "change_accepted", "integration_completed", "sensitive_change",
    "architecture_drift", "project_completed", "release",
]


class ProjectEvaluationRequest(Contract):
    event: ProjectEvaluationEvent
    task_id: Identifier
    attempt: int = Field(default=1, ge=1)
    user_facing: bool = False
    risk: Literal["minor", "high"] = "minor"
    cost_pressure: bool = False


class ProjectEvaluationVerdict(Contract):
    role: Identifier
    status: Literal["passed", "failed", "unavailable"]
    payload: dict[str, Any] | None = None
    detail: str | None = None


class ProjectEvaluationReport(Contract):
    event: ProjectEvaluationEvent
    task_id: Identifier
    attempt: int
    revision: str
    risk: Literal["minor", "high"]
    user_facing: bool
    cost_pressure: bool
    scheduled: list[str]
    passed: bool = False
    state: Literal["pending", "complete"] = "pending"
    deterministic_validation: list[Validation] = Field(default_factory=list)
    validation_error: str | None = None
    independent_verdicts: list[ProjectEvaluationVerdict] = Field(default_factory=list)


class ProfileCheckResult(Contract):
    category: ValidationCategory
    mandatory: bool
    result: Validation
    artifact_references: list[Text] = Field(min_length=1)


class ProfileValidation(Contract):
    profile: ValidationProfileKind
    revision: Text
    checks: list[ProfileCheckResult]


class TddException(Contract):
    actor: str = Field(min_length=1, max_length=200)
    reason: str = Field(min_length=1, max_length=1600)
    approved: bool
    fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")


class TddRun(Contract):
    revision: Text
    runs: list[Validation] = Field(min_length=1)


class TddCycle(Contract):
    test_hashes: dict[str, str]
    red: TddRun
    exception: TddException | None = None
    green: TddRun | None = None
    refactor: TddRun | None = None
    refactored: bool = False


AutonomousExceptionKind = Literal[
    "requirements_change", "architecture_deviation", "privileged_operation",
    "security_policy", "budget_increase", "release",
]


class Approval(Contract):
    gate: Literal["prd", "architecture", "plan", "checkpoint", "autonomous-exception"]
    fingerprint: Text
    approved: bool
    actor: Text


class Usage(Contract):
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    reasoning_tokens: int | None = Field(default=None, ge=0)
    cached_tokens: int | None = Field(default=None, ge=0)
    estimated_cost_microusd: int | None = Field(default=None, ge=0)
    actual_cost_microusd: int | None = Field(default=None, ge=0)


class RouteAssessment(Contract):
    complexity: Literal["low", "medium", "high"]
    uncertainty: Literal["low", "medium", "high"]


class RouteDecision(RouteAssessment):
    tier: Literal[0, 1, 2, 3]
    risk: Literal["low", "medium", "high"]
    model: str | None
    effort: str | None
    max_input_tokens: int = 0
    max_output_tokens: int = 0


BudgetScope = Literal["global", "project", "agent", "task", "request"]
BudgetMetric = Literal["local_runtime_ms", "commercial_calls", "commercial_cost_microusd", "tokens", "retries"]


class BudgetContext(Contract):
    project: Identifier
    agent: Identifier
    task: Identifier | None = None
    request: Identifier

    def scopes(self) -> dict[BudgetScope, str]:
        result: dict[BudgetScope, str] = {
            "global": "*", "project": self.project, "agent": self.agent, "request": self.request,
        }
        if self.task is not None:
            result["task"] = f"{self.project}/{self.task}"
        return result


class BudgetReservation(Contract):
    id: str
    usage: dict[BudgetMetric, int]


class ParallelTaskClaim(Contract):
    project: Identifier
    task: Identifier
    lease: str
    repository: str
    workspace: str
    scopes: list[str]
    budget: BudgetReservation


ContextKind = Literal["decision", "fact", "hypothesis"]


class ContextEntry(Contract):
    id: Identifier
    key: Identifier
    kind: ContextKind
    text: str = Field(min_length=1, max_length=4000)
    source: str = Field(min_length=1, max_length=500)
    evidence_artifact: str | None = Field(default=None, min_length=1, max_length=200)
    supersedes: Identifier | None = None
    classification: Literal["project", "sensitive"] = "project"

    @model_validator(mode="after")
    def verify_kind_fields(self) -> "ContextEntry":
        if self.kind == "fact" and not self.evidence_artifact:
            raise ValueError("A fact requires durable verification evidence")
        if self.supersedes is not None and (self.kind != "decision" or self.supersedes == self.id):
            raise ValueError("A decision can only supersede an earlier decision")
        return self


class ContextApproval(Contract):
    actor: str = Field(min_length=1, max_length=200)
    approved: bool
    fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")


class ContextRecord(Contract):
    entry: ContextEntry
    approval: ContextApproval | None = None
    evidence_fingerprint: str | None = None


class ProjectContext(Contract):
    project_id: Identifier
    decisions: list[ContextRecord] = Field(default_factory=list)
    superseded: list[ContextRecord] = Field(default_factory=list)
    facts: list[ContextRecord] = Field(default_factory=list)
    hypotheses: list[ContextRecord] = Field(default_factory=list)


class WorkingMemory(Contract):
    project_id: Identifier
    active_task: Identifier | None = None
    last_checkpoint: str | None = None
    status: str
    stage: str
    gate: str | None = None
    pending_fingerprint: str | None = None
    approval: Approval | None = None
    repair_count: int
    test_replays: int
    evaluation_index: int
    project_context: ProjectContext | None = None


class CommercialTokenCeiling(Contract):
    input_microusd_per_token: int = Field(ge=0)
    output_microusd_per_token: int = Field(ge=0)

    @model_validator(mode="after")
    def configured(self) -> "CommercialTokenCeiling":
        if not (self.input_microusd_per_token or self.output_microusd_per_token):
            raise ValueError("A conservative commercial price needs at least one positive rate")
        return self


class CommercialRoutingPolicy(Contract):
    fallback_by_model: dict[Identifier, Identifier] = Field(default_factory=dict)
    cost_ceilings: dict[Identifier, CommercialTokenCeiling] = Field(default_factory=dict)

    @model_validator(mode="after")
    def acyclic(self) -> "CommercialRoutingPolicy":
        nodes = set(self.fallback_by_model) | set(self.fallback_by_model.values())
        graph = {node: [self.fallback_by_model[node]] if node in self.fallback_by_model else [] for node in nodes}
        dependency_order(graph, len(graph))
        return self


MemoryKind = Literal[
    "requirement", "prd", "decision", "interface", "convention", "dependency", "limitation", "feature",
    "failure_signature", "attempt", "fix", "review_finding", "regression", "routing",
]


class MemoryRecord(Contract):
    kind: MemoryKind
    source_id: Identifier
    text: str = Field(min_length=1, max_length=12000)
    task_id: Identifier | None = None


class MemoryQuery(Contract):
    text: str = Field(default="", max_length=1200)
    kinds: list[MemoryKind] = Field(default_factory=list, max_length=14)
    limit: int = Field(default=20, ge=1, le=100)


class ModelRequest(Contract):
    agent: Identifier | None = None
    instructions: Text
    prompt: Text
    schema_: dict[str, Any]
    effort: Text
    max_output_tokens: int = Field(gt=0)


class ModelResponse(Contract):
    content: Text
    usage: Usage = Field(default_factory=Usage)
    effective_controls: dict[str, Any] = Field(default_factory=dict)


class CavemanQuality(Contract):
    behavior: bool
    readability: bool
    error_handling: bool
    typed_contracts: bool
    scope: bool
    security: bool
    evidence: bool


class CavemanBenchmarkArm(Contract):
    mode: Literal["baseline", "caveman"]
    model: Text
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    quality: CavemanQuality
    measurement: Literal["provider", "fixture"]


class CavemanBenchmarkReport(Contract):
    role: Literal["coder", "debugger"]
    task_id: Identifier
    case: Text
    skill_revision: Text
    measurement: Literal["provider", "fixture"]
    baseline: CavemanBenchmarkArm
    applied: CavemanBenchmarkArm
    input_savings: int
    output_savings: int
    total_savings: int
    quality_preserved: bool


class ExecutionRecord(Contract):
    sequence: int
    project_id: Identifier
    time: Text
    kind: Text
    data: dict[str, Any]


CommitId = Annotated[str, Field(pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class ReleaseEvidence(Contract):
    artifact: Text
    sha256: Sha256


class ReleaseCandidate(Contract):
    version: Literal[1] = 1
    project_id: Identifier
    task_id: Identifier
    revision: CommitId
    checkpoint_fingerprint: Sha256
    deterministic_validation: ReleaseEvidence
    independent_review: ReleaseEvidence
    observed_functionality: ReleaseEvidence
    final_recommendation: ReleaseEvidence


class ReleaseApproval(Contract):
    project_id: Identifier
    revision: CommitId
    evidence_fingerprint: Sha256
    approved: bool
    actor: Annotated[str, Field(pattern=r"\S")]


class IntakeSource(Contract):
    kind: Literal["document", "prompt"]
    sections: list[SourceSection]
    request: str | None = None


class IntakeIntent(Contract):
    status: Literal["as_written", "confirmed"]
    intent: Intent | None = None


class IntakeRevision(Contract):
    sections: list[SourceSection] = Field(min_length=1)
    sha256: Sha256


class IntakeValidation(PRDValidation):
    source: Text


class SupplementedIntakeSource(Contract):
    kind: Literal["supplemented_document"]
    sections: list[SourceSection] = Field(min_length=1)
    request: Literal[None] = None
    supplement: Text
    assessment: list[IntakeValidation] = Field(min_length=1)


class ValidatedIntake(Contract):
    project_id: Identifier
    original_source: IntakeSource | SupplementedIntakeSource
    confirmed_intent: IntakeIntent
    validation: list[IntakeValidation] = Field(min_length=1)
    approved_revision: IntakeRevision


class IngestionRecord(ValidatedIntake):
    approval: Approval
