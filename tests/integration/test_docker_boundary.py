import os
from pathlib import Path

import pytest

from factory.config import Settings
from factory.execution import DockerRunner
from factory.security import Workspace

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(
    os.getenv("FACTORY_TEST_DOCKER") != "1", reason="Requires a Linux Docker daemon"
)
def test_runner_isolates_candidate_inputs(tmp_path, monkeypatch):
    settings = Settings(ROOT)
    workspace = Workspace(tmp_path.resolve(), settings.security)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "factory-synthetic-host-secret")
    (tmp_path / ".env").write_text("factory-synthetic-host-secret", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_boundaries.py").write_text(
        """
import os
from pathlib import Path

def test_container_boundary():
    assert os.getuid() == 65534
    assert "ANTHROPIC_API_KEY" not in os.environ
    assert not Path("/project/.env").exists()
    assert not Path("/project/.git").exists()
    assert not Path("/var/run/docker.sock").exists()
    assert {p.name for p in Path("/sys/class/net").iterdir()} == {"lo"}
    assert "ro" in next(
        row.split()[3].split(",")
        for row in Path("/proc/mounts").read_text().splitlines()
        if row.split()[1] == "/project"
    )
""",
        encoding="utf-8",
    )
    result = DockerRunner().run(workspace, settings.security.commands["pytest"].argv, "run_tests")
    assert result.passed, (result.stdout, result.stderr)
    assert result.environment.startswith("docker:sha256:")
