import asyncio
import json
from pathlib import Path

import httpx
import pytest

from factory.agents import OUTPUTS, role_schema
from factory.config import AGENT_IDS, ModelSpec, Settings
from factory.documents import load_sections
from factory.models import HTTPAdapter, provider_schema
from factory.schemas import ModelRequest
from factory.skills import Skills

ROOT = Path(__file__).resolve().parents[2]


def test_agent_and_skill_registries():
    settings = Settings(ROOT)
    assert set(settings.agents.agents) == set(AGENT_IDS)
    assert len(settings.skills.skills) == 6
    Skills(settings).verify()
    for agent in settings.agents.agents.values():
        assert (ROOT / agent.prompt).is_file()
        schema = provider_schema(role_schema(OUTPUTS[agent.output]))
        assert schema["additionalProperties"] is False
        assert "payload" in schema["required"]


@pytest.mark.parametrize(
    "filename, expected", [("PRD-01-BOOTSTRAP.pdf", 11), ("PRD-02-FACTORY.pdf", 12)]
)
def test_local_prd_locations(filename, expected):
    path = ROOT / "PRD" / filename
    if not path.is_file():
        pytest.skip("Private PRD input is unavailable")
    sections = load_sections(path)
    pages = {part.locator.split(",")[0] for part in sections}
    assert len(pages) == expected


@pytest.mark.parametrize(
    ("provider", "reasoning"),
    [
        ("openai_compatible", "none"),
        ("openai_compatible", "ollama_disabled"),
        ("anthropic", "none"),
        ("codex_adapter", "none"),
    ],
)
def test_provider_interfaces(provider, reasoning, monkeypatch):
    envelopes = {
        "openai_compatible": (
            "/v1/chat/completions",
            {
                "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2},
            },
        ),
        "anthropic": (
            "/v1/messages",
            {
                "content": [{"type": "text", "text": "{}"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 4, "output_tokens": 2},
            },
        ),
        "codex_adapter": (
            "/v1/responses",
            {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": "{}"},
                        ],
                    }
                ],
                "usage": {"input_tokens": 4, "output_tokens": 2},
            },
        ),
    }
    spec = ModelSpec(
        provider=provider,
        model="test-model",
        context_tokens=32000,
        credential_env="FIXTURE_TOKEN",
        endpoint="http://127.0.0.1:1234/v1" if provider == "openai_compatible" else None,
        reasoning=reasoning,
    )
    monkeypatch.setenv("FIXTURE_TOKEN", "test-token-value")
    path, response = envelopes[provider]

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == path
        body = json.loads(request.content)
        assert body["model"] == "test-model"
        assert "tools" not in body
        if provider == "openai_compatible":
            assert body["response_format"]["type"] == "json_schema"
            assert body.get("reasoning_effort") == (
                "none" if reasoning == "ollama_disabled" else None
            )
        elif provider == "anthropic":
            assert body["output_config"]["format"]["type"] == "json_schema"
        else:
            assert body["store"] is False and body["text"]["format"]["type"] == "json_schema"
        return httpx.Response(200, json=response)

    adapter = HTTPAdapter(spec, httpx.MockTransport(handle))
    result = asyncio.run(
        adapter.generate(
            ModelRequest(
                instructions="Answer in JSON",
                prompt="Return an object",
                effort="low",
                schema_={"type": "object", "additionalProperties": False},
                max_output_tokens=128,
            )
        )
    )
    assert result.content == "{}"
    assert result.usage.input_tokens == 4
    assert result.usage.reasoning_tokens is None
