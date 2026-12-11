from pathlib import PurePosixPath
from typing import Literal

from factory.config import FactoryError, Settings
from factory.schemas import AgentTask, CavemanBenchmarkArm, CavemanBenchmarkReport
from factory.security import digest


class Skills:
    def __init__(self, settings: Settings):
        self.settings = settings

    def read(self, name: str, relative: str) -> bytes:
        spec = self.settings.skills.skills.get(name)
        if spec is None or relative not in spec.files:
            raise FactoryError("Unknown pinned skill file")
        base = self.settings.root / "skills" / name
        path = base / relative
        if not path.resolve(strict=True).is_relative_to(base) or path.is_symlink():
            raise FactoryError("Pinned skill path escapes the skill store")
        value = path.read_bytes().replace(b"\r\n", b"\n")
        if digest(value) != spec.files[relative]:
            raise FactoryError(f"Skill integrity check failed for {name}/{relative}")
        return value

    def assigned(self, agent: str) -> list[str]:
        definitions = self.settings.skills.skills
        visited: set[str] = set()
        active: set[str] = set()
        result: list[str] = []

        def collect(name: str) -> None:
            if name in active or name not in definitions:
                raise FactoryError("Skill dependency is missing or cyclic")
            if name in visited:
                return
            active.add(name)
            for dependency in definitions[name].requires:
                collect(dependency)
            active.remove(name)
            visited.add(name)
            result.append(name)

        for name in self.settings.skills.agents.get(agent, []):
            collect(name)
        return result

    def verify(self) -> None:
        for name, spec in self.settings.skills.skills.items():
            if "SKILL.md" not in spec.files or "LICENSE" not in spec.files:
                raise FactoryError("A pinned skill lacks instructions or license")
            for relative in spec.files:
                self.read(name, relative)
        for agent in self.settings.agents.agents:
            self.assigned(agent)


SOURCE_DIRECTORIES = {"src", "app", "lib", "packages"}
SOURCE_SUFFIXES = {".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".java", ".rb", ".cs"}


def caveman_applicability(role: str, task: AgentTask | None, can_write: bool) -> str | None:
    if role not in {"coder", "debugger"} or task is None or not can_write:
        return "no source-edit authorization"
    for scope in task.allowed_paths:
        path = PurePosixPath(scope)
        first = path.parts[0] if path.parts else ""
        if first not in {"tests", "docs", "configs", "prompts"} and (
            first in SOURCE_DIRECTORIES or path.suffix in SOURCE_SUFFIXES
        ):
            return None
    return "non-source task"


def compare_caveman(
    role: Literal["coder", "debugger"], task_id: str, case: str, revision: str,
    baseline: CavemanBenchmarkArm, applied: CavemanBenchmarkArm,
) -> CavemanBenchmarkReport:
    if (baseline.mode != "baseline" or applied.mode != "caveman"
            or baseline.model != applied.model or baseline.measurement != applied.measurement):
        raise FactoryError("Caveman benchmark runs are not comparable")
    baseline_quality = baseline.quality.model_dump()
    applied_quality = applied.quality.model_dump()
    input_savings = baseline.input_tokens - applied.input_tokens
    output_savings = baseline.output_tokens - applied.output_tokens
    return CavemanBenchmarkReport(
        role=role, task_id=task_id, case=case, skill_revision=revision, measurement=baseline.measurement,
        baseline=baseline, applied=applied, input_savings=input_savings, output_savings=output_savings,
        total_savings=input_savings + output_savings,
        quality_preserved=all(baseline_quality.values()) and all(applied_quality.values()),
    )
