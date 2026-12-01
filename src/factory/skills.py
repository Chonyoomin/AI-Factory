from factory.config import FactoryError, Settings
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
