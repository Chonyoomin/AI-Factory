from base64 import b64encode
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Literal
from urllib.parse import urlsplit

from factory.config import FactoryError
from factory.evaluation import FIXTURE_ORIGIN, fixture_path


@dataclass(frozen=True)
class BrowserStep:
    action: Literal["navigate", "fill", "click", "reload", "text"]
    target: str = ""
    value: str = ""


@dataclass(frozen=True)
class FixturePage:
    body: str
    content_type: str = "text/html; charset=utf-8"
    status: int = 200


def capture_evidence(
    capture: bytes, *, vision_capable: bool, interpret: Callable[[bytes], str] | None = None,
    verify_vision: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    if not capture or len(capture) > 2_000_000:
        raise FactoryError("A browser capture must be nonempty and within the evidence size limit")
    interpreted = vision_capable and interpret is not None and verify_vision is not None and verify_vision() is True
    return {"capture_sha256": sha256(capture).hexdigest(), "capture_base64": b64encode(capture).decode("ascii"),
            "interpreted": interpreted,
            "interpretation": interpret(capture) if interpreted else "Capture retained without model interpretation"}


def observe_browser(
    browser: Any, fixtures: Mapping[tuple[str, str], FixturePage], steps: Sequence[BrowserStep], *,
    requirement: str, vision_capable: bool = False, interpret: Callable[[bytes], str] | None = None,
    verify_vision: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Drive a supplied Playwright browser through operator-approved synthetic fixtures."""
    if not steps or len(steps) > 40:
        raise FactoryError("An observed browser journey must contain between one and forty steps")
    console: list[dict[str, str]] = []
    blocked: list[str] = []
    outcomes: list[dict[str, Any]] = []
    origin = urlsplit(FIXTURE_ORIGIN)
    context = browser.new_context(service_workers="block", viewport={"width": 1024, "height": 680})
    try:
        def respond(route):
            request = route.request
            url = urlsplit(request.url)
            fixture = fixtures.get((request.method, url.path)) if (url.scheme, url.netloc) == (origin.scheme, origin.netloc) else None
            if fixture is None:
                blocked.append(f"{url.scheme}://{url.netloc}{url.path}")
                route.abort()
                return
            route.fulfill(status=fixture.status, content_type=fixture.content_type, body=fixture.body)

        context.route("**/*", respond)
        context.route_web_socket("**/*", lambda socket: socket.close(code=1008, reason="Fixture-only browser journey"))
        page = context.new_page()
        page.set_default_timeout(4000)
        page.on("console", lambda event: console.append({"level": event.type, "text": event.text[:1000]}) if len(console) < 100 else None)
        for step in steps:
            if step.action == "navigate":
                response = page.goto(FIXTURE_ORIGIN + fixture_path(step.target))
                actual = response.status if response else None
                passed = actual == (int(step.value) if step.value else 200)
            elif step.action == "reload":
                response = page.reload()
                actual = response.status if response else None
                passed = actual == (int(step.value) if step.value else 200)
            elif step.action == "fill":
                page.locator(step.target).fill(step.value)
                actual = page.locator(step.target).input_value()
                passed = actual == step.value
            elif step.action == "click":
                page.locator(step.target).click()
                actual = page.url
                passed = not step.value or actual == FIXTURE_ORIGIN + fixture_path(step.value)
            elif step.action == "text":
                actual = page.locator(step.target).inner_text()
                passed = actual == step.value
            else:
                raise FactoryError("Unsupported browser observation step")
            outcomes.append({"action": step.action, "target": step.target, "expected": step.value, "actual": actual,
                             "passed": passed})
        capture = capture_evidence(page.screenshot(), vision_capable=vision_capable, interpret=interpret,
                                   verify_vision=verify_vision)
        return {"interface": "browser", "requirement": requirement,
                "passed": not blocked and all(item["passed"] for item in outcomes), "steps": outcomes,
                "evidence": {"source": "Playwright synthetic fixture", "console": console,
                             "blocked_requests": blocked, **capture}}
    finally:
        context.close()
