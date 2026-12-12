from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

import httpx

from factory.config import FactoryError
from factory.execution import DockerRunner
from factory.security import Workspace


FIXTURE_ORIGIN = "https://fixture.test"


def fixture_path(path: str) -> str:
    parsed = urlsplit(path)
    if (not path.startswith("/") or path.startswith("//") or "\\" in path
            or parsed.scheme or parsed.netloc or parsed.fragment or any(ord(char) < 32 for char in path)):
        raise FactoryError("Use an absolute path within the synthetic fixture")
    return path


def observe_cli(
    runner: DockerRunner, workspace: Workspace, command: list[str], *, requirement: str,
    expected_exit: int, expected_text: str,
) -> dict[str, Any]:
    if not any(item.argv == command and "launch_application" in item.tools for item in workspace.config.commands.values()):
        raise FactoryError("The CLI observation command must be approved by the workspace policy")
    receipt = runner.run(workspace, command, "launch_application")
    matched = expected_text in receipt.stdout or expected_text in receipt.stderr
    return {"interface": "cli", "requirement": requirement,
            "expected": {"exit_code": expected_exit, "text": expected_text},
            "actual": {"exit_code": receipt.exit_code, "matched_text": matched, "timed_out": receipt.timed_out},
            "passed": not receipt.timed_out and receipt.exit_code == expected_exit and matched,
            "evidence": {"source": "sandbox CLI execution", "validation": receipt.model_dump()}}


def observe_http(
    handler: Callable[[httpx.Request], httpx.Response], *, method: str, path: str, requirement: str,
    expected_status: int, body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    path = fixture_path(path)
    with httpx.Client(transport=httpx.MockTransport(handler), base_url=FIXTURE_ORIGIN,
                      trust_env=False, follow_redirects=False, timeout=5) as client:
        response = client.request(method, path, json=body)
        actual = {"status": response.status_code, "body": response.text[:4000]}
        return {"interface": "rest", "requirement": requirement, "expected": {"status": expected_status},
                "actual": actual, "passed": response.status_code == expected_status,
                "evidence": {"source": "HTTPX synthetic fixture", "method": response.request.method,
                             "url": str(response.request.url), **actual}}
