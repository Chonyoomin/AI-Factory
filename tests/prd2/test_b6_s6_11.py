from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from factory import config
from factory.schemas import Validation
from factory.security import Workspace


ROOT = Path(__file__).resolve().parents[2]


def test_cli_observations_report_passing_and_failing_behavior(tmp_path):
    assert find_spec("factory.evaluation"), "Observed interface evaluation is missing"
    from factory import evaluation

    settings = config.Settings(ROOT)
    command = list(settings.security.commands["cli_help"].argv)
    workspace = Workspace(tmp_path.resolve(), settings.security)

    def run(ws, argv, tool):
        assert ws is workspace and argv == command and tool == "launch_application"
        return Validation(command=argv, environment="docker:fixture", exit_code=0, duration_ms=1,
                          stdout="usage: factory", stderr="")

    runner = SimpleNamespace(run=run)
    passed = evaluation.observe_cli(runner, workspace, command, requirement="CLI-1", expected_exit=0,
                                    expected_text="usage: factory")
    failure = evaluation.observe_cli(runner, workspace, command, requirement="CLI-1", expected_exit=2,
                                     expected_text="required argument")
    assert passed["passed"] and not failure["passed"]
    assert passed["evidence"]["validation"]["stdout"] == "usage: factory"


def test_http_observations_use_only_the_httpx_fixture_transport():
    assert find_spec("factory.evaluation"), "Observed interface evaluation is missing"
    from factory import evaluation

    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(200 if request.url.path == "/items" else 404, json={"path": request.url.path})

    passed = evaluation.observe_http(handler, method="GET", path="/items", requirement="HTTP-1", expected_status=200)
    failed = evaluation.observe_http(handler, method="GET", path="/absent", requirement="HTTP-1", expected_status=200)
    assert passed["passed"] and not failed["passed"]
    assert passed["evidence"]["status"] == 200 and failed["evidence"]["status"] == 404
    with pytest.raises(config.FactoryError):
        evaluation.observe_http(handler, method="GET", path="https://example.invalid/", requirement="HTTP-1",
                                expected_status=200)
    assert seen == ["https://fixture.test/items", "https://fixture.test/absent"]


def test_text_only_route_retains_capture_without_sending_image():
    assert find_spec("factory.simulation"), "Browser simulation evidence is missing"
    from factory import simulation

    capture = simulation.capture_evidence(b"fixture-image", vision_capable=False, interpret=lambda _: pytest.fail(
        "A text-only route cannot receive a screenshot"
    ))
    assert capture["interpreted"] is False
    assert capture["capture_sha256"] and capture["capture_base64"]
    assert simulation.capture_evidence(b"fixture-image", vision_capable=True, interpret=lambda _: pytest.fail(
        "A route without capability verification cannot receive a screenshot"
    ))["interpreted"] is False
    assert simulation.capture_evidence(b"fixture-image", vision_capable=True, verify_vision=lambda: True,
                                       interpret=lambda _: "Verified fixture")["interpretation"] == "Verified fixture"


def test_browser_fixture_aborts_external_requests_and_records_observation():
    assert find_spec("factory.simulation"), "Browser simulation evidence is missing"
    check_fixture_route()


def check_fixture_route():
    from factory import simulation

    observed = []

    class Route:
        def __init__(self, url):
            self.request = SimpleNamespace(url=url, method="GET")

        def abort(self):
            observed.append("blocked")

        def fulfill(self, **response):
            observed.append(response["status"])

    class Context:
        def route(self, pattern, handler):
            handler(Route("https://fixture.test/form"))
            handler(Route("https://example.invalid/form"))

        def route_web_socket(self, *args):
            pass

        def new_page(self):
            return SimpleNamespace(set_default_timeout=lambda _: None, on=lambda *_: None,
                                   goto=lambda _: SimpleNamespace(status=200), screenshot=lambda: b"fixture-image")

        def close(self):
            observed.append("closed")

    def context(**settings):
        assert settings["service_workers"] == "block"
        return Context()

    result = simulation.observe_browser(SimpleNamespace(new_context=context),
                                        {("GET", "/form"): simulation.FixturePage("<form></form>")},
                                        [simulation.BrowserStep("navigate", "/form")], requirement="BROWSER-1")
    assert observed == [200, "blocked", "closed"]
    assert result["steps"][0]["passed"] and not result["passed"]
    assert result["evidence"]["blocked_requests"] == ["https://example.invalid/form"]
