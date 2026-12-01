import asyncio
import ipaddress
import json
from time import monotonic
from typing import Any, Protocol
from urllib.parse import urlsplit

import httpx

from factory.config import FactoryError, ModelSpec, Settings, env_value
from factory.persistence import Project, Store, clean, redact
from factory.schemas import ModelRequest, ModelResponse, Usage


class ProviderError(FactoryError):
    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


class Adapter(Protocol):
    async def health(self) -> None: ...

    async def generate(self, request: ModelRequest) -> ModelResponse: ...


def provider_schema(raw: Any) -> Any:
    if isinstance(raw, list):
        return [provider_schema(item) for item in raw]
    if not isinstance(raw, dict):
        return raw
    structural = {"type", "enum", "anyOf", "items", "$ref", "description"}
    converted = {key: provider_schema(value) for key, value in raw.items() if key in structural}
    if "const" in raw:
        converted["enum"] = [raw["const"]]
    for key in ("$defs", "properties"):
        if key in raw:
            converted[key] = {name: provider_schema(value) for name, value in raw[key].items()}
    if raw.get("type") == "object":
        converted["properties"] = converted.get("properties", {})
        converted["required"] = list(converted["properties"])
        converted["additionalProperties"] = False
    return converted


def local_endpoint(endpoint: str | None) -> str:
    address = urlsplit(endpoint or "")
    host = address.hostname
    try:
        loopback = bool(host and (host == "localhost" or ipaddress.ip_address(host).is_loopback))
    except ValueError:
        loopback = False
    if (
        address.scheme not in {"http", "https"}
        or not loopback
        or address.username
        or address.password
        or address.query
        or address.fragment
        or address.path.rstrip("/") != "/v1"
    ):
        raise FactoryError("Local endpoints must use loopback and the /v1 API")
    return (endpoint or "").rstrip("/")


def integer(data: dict[str, Any], key: str) -> int | None:
    value = data.get(key)
    return value if type(value) is int and value >= 0 else None


def model_id(spec: ModelSpec) -> str:
    model = env_value(spec.model)
    if not model:
        raise FactoryError("The assigned model ID is unset")
    return model


def capacity(spec: ModelSpec) -> int:
    try:
        tokens = int(env_value(spec.context_tokens) or "")
    except ValueError as exc:
        raise FactoryError("Set the verified context capacity for the assigned model") from exc
    if tokens < 1024:
        raise FactoryError("Configured context capacity is too small")
    return tokens


class HTTPAdapter:
    def __init__(self, spec: ModelSpec, transport: httpx.AsyncBaseTransport | None = None):
        self.spec = spec
        self.transport = transport

    def connection(self) -> tuple[str, dict[str, str]]:
        token = (
            env_value("${" + self.spec.credential_env + "}") if self.spec.credential_env else None
        )
        if self.spec.commercial and not token:
            raise FactoryError("The assigned provider API credential is unset")
        if self.spec.provider == "anthropic":
            return "https://api.anthropic.com/v1", {
                "x-api-key": token or "",
                "anthropic-version": "2023-06-01",
            }
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        endpoint = (
            local_endpoint(env_value(self.spec.endpoint))
            if self.spec.provider == "openai_compatible"
            else "https://api.openai.com/v1"
        )
        return endpoint, headers

    async def request(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        endpoint, headers = self.connection()
        try:
            async with httpx.AsyncClient(
                headers=headers,
                timeout=self.spec.timeout_seconds,
                trust_env=False,
                follow_redirects=False,
                transport=self.transport,
            ) as client:
                response = await client.request(method, endpoint + path, json=body)
                response.raise_for_status()
                return response.json()
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            raise ProviderError(
                f"Model provider returned HTTP {code}", retryable=code in {429, 500, 502, 503, 504}
            ) from None
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            raise ProviderError(
                f"Model endpoint unavailable ({type(exc).__name__})", retryable=True
            ) from None
        except (httpx.HTTPError, ValueError):
            raise ProviderError("Model endpoint returned an invalid response") from None

    async def health(self) -> None:
        model = model_id(self.spec)
        capacity(self.spec)
        from urllib.parse import quote

        if self.spec.provider == "openai_compatible":
            data = await self.request("GET", "/models")
            if model not in {item.get("id") for item in data.get("data", [])}:
                raise FactoryError("Configured local model ID is absent from /v1/models")
        else:
            data = await self.request("GET", "/models/" + quote(model, safe=""))
            if data.get("id") != model:
                raise FactoryError("Provider did not confirm the configured model ID")

    async def generate(self, request: ModelRequest) -> ModelResponse:
        spec = self.spec
        model = model_id(spec)
        schema = request.schema_
        max_tokens = request.max_output_tokens
        usage: dict[str, Any]
        controls: dict[str, Any] = {"max_output_tokens": max_tokens, "native_tools": False}
        try:
            if spec.provider == "openai_compatible":
                reasoning_control = (
                    {"reasoning_effort": "none"} if spec.reasoning == "ollama_disabled" else {}
                )
                data = await self.request(
                    "POST",
                    "/chat/completions",
                    {
                        "model": model,
                        "stream": False,
                        **reasoning_control,
                        "max_tokens": max_tokens,
                        "messages": [
                            {"role": "system", "content": request.instructions},
                            {"role": "user", "content": request.prompt},
                        ],
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "factory_result",
                                "strict": True,
                                "schema": schema,
                            },
                        },
                    },
                )
                choice = data["choices"][0]
                usage = data.get("usage") or {}
                if choice.get("finish_reason") not in {None, "stop"}:
                    raise ProviderError("Local structured response did not finish")
                return ModelResponse(
                    content=choice["message"]["content"],
                    usage=Usage(
                        input_tokens=integer(usage, "prompt_tokens"),
                        output_tokens=integer(usage, "completion_tokens"),
                        reasoning_tokens=integer(
                            usage.get("completion_tokens_details") or {}, "reasoning_tokens"
                        ),
                        cached_tokens=integer(
                            usage.get("prompt_tokens_details") or {}, "cached_tokens"
                        ),
                    ),
                    effective_controls=controls
                    | {"reasoning": "none" if reasoning_control else "unsupported"},
                )
            if spec.provider == "anthropic":
                effort = {
                    "minimal": "low",
                    "low": "low",
                    "medium": "medium",
                    "high": "high",
                    "maximum": "max",
                }
                output: dict[str, Any] = {"format": {"type": "json_schema", "schema": schema}}
                body: dict[str, Any] = {
                    "model": model,
                    "max_tokens": max_tokens,
                    "system": request.instructions,
                    "messages": [{"role": "user", "content": request.prompt}],
                    "output_config": output,
                }
                if spec.reasoning == "anthropic_adaptive":
                    output["effort"] = effort[request.effort]
                    body["thinking"] = {"type": "adaptive"}
                controls["reasoning"] = output.get("effort", "unsupported")
                data = await self.request("POST", "/messages", body)
                if data.get("stop_reason") != "end_turn":
                    raise ProviderError("Claude structured response did not finish")
                usage = data.get("usage") or {}
                total_input = integer(usage, "input_tokens")
                if total_input is not None:
                    total_input += integer(usage, "cache_creation_input_tokens") or 0
                    total_input += integer(usage, "cache_read_input_tokens") or 0
                content = "".join(
                    item["text"] for item in data["content"] if item["type"] == "text"
                )
                return ModelResponse(
                    content=content,
                    usage=Usage(
                        input_tokens=total_input,
                        output_tokens=integer(usage, "output_tokens"),
                        cached_tokens=integer(usage, "cache_read_input_tokens"),
                    ),
                    effective_controls=controls,
                )
            body = {
                "model": model,
                "max_output_tokens": max_tokens,
                "store": False,
                "instructions": request.instructions,
                "input": request.prompt,
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "factory_result",
                        "strict": True,
                        "schema": schema,
                    }
                },
            }
            effort = {
                "minimal": "minimal",
                "low": "low",
                "medium": "medium",
                "high": "high",
                "maximum": "high",
            }
            if spec.reasoning == "openai":
                body["reasoning"] = {"effort": effort[request.effort]}
            controls["reasoning"] = (body.get("reasoning") or {}).get("effort", "unsupported")
            data = await self.request("POST", "/responses", body)
            if data.get("status") != "completed":
                raise ProviderError("Codex API structured response did not complete")
            usage = data.get("usage") or {}
            content = "".join(
                part["text"]
                for item in data["output"]
                if item["type"] == "message"
                for part in item["content"]
                if part["type"] == "output_text"
            )
            return ModelResponse(
                content=content,
                usage=Usage(
                    input_tokens=integer(usage, "input_tokens"),
                    output_tokens=integer(usage, "output_tokens"),
                    cached_tokens=integer(usage.get("input_tokens_details") or {}, "cached_tokens"),
                    reasoning_tokens=integer(
                        usage.get("output_tokens_details") or {}, "reasoning_tokens"
                    ),
                ),
                effective_controls=controls,
            )
        except (KeyError, IndexError, TypeError, ValueError):
            raise ProviderError("Model provider did not return a structured response") from None


def make_adapter(spec: ModelSpec) -> Adapter:
    if spec.subscription:
        from factory.subscriptions import SubscriptionAdapter

        return SubscriptionAdapter(spec)
    return HTTPAdapter(spec)


class Router:
    def __init__(
        self, settings: Settings, store: Store, adapters: dict[str, Adapter] | None = None
    ):
        self.settings = settings
        self.store = store
        self.adapters = (
            adapters
            if adapters is not None
            else {key: make_adapter(spec) for key, spec in settings.models.models.items()}
        )
        self.slots = {
            key: asyncio.Semaphore(spec.concurrency) for key, spec in settings.models.models.items()
        }

    async def infer(
        self,
        project: Project,
        agent: str,
        instructions: str,
        payload: dict[str, Any],
        schema: dict[str, Any],
        *,
        model_override: str | None = None,
    ) -> ModelResponse:
        config = self.settings.router
        effort = config.agents[agent]
        limits = config.effort_profiles[effort]
        primary = model_override or self.settings.models.agents[agent]
        choices = [primary]
        fallback = config.routing.fallback_models.get(agent)
        if config.routing.allow_commercial_fallback and fallback and fallback != primary:
            fallback_spec = self.settings.models.models[fallback]
            if not (
                self.settings.subscriptions
                and fallback_spec.commercial
                and not fallback_spec.subscription
            ):
                choices.append(fallback)
        safe_instructions = redact(instructions)
        safe_payload = json.dumps(clean(payload), ensure_ascii=False, separators=(",", ":"))
        clean_schema = provider_schema(schema)
        input_bound = (
            sum(
                len(part.encode("utf-8"))
                for part in (
                    safe_instructions,
                    safe_payload,
                    json.dumps(clean_schema, ensure_ascii=False, separators=(",", ":")),
                )
            )
            + 192
        )
        if input_bound > limits.max_input_tokens:
            raise FactoryError(
                f"{agent} context exceeds its configured input profile ({input_bound})"
            )
        agent_spec = self.settings.agents.agents[agent]
        error: ProviderError | None = None
        for key in choices:
            if key not in self.adapters:
                raise FactoryError("Unknown model assignment")
            spec = self.settings.models.models[key]
            if self.settings.subscriptions and spec.commercial and not spec.subscription:
                raise FactoryError("The subscription profile cannot execute usage-billed API calls")
            if not spec.structured:
                raise FactoryError("The assigned model does not support structured output")
            output_limit = min(
                limits.max_output_tokens, capacity(spec) - input_bound - spec.managed_input_tokens
            )
            if output_limit <= 0:
                raise FactoryError("The assigned model context cannot fit the routed request")
            if spec.commercial and not project.external_models:
                raise FactoryError(
                    "Commercial inference and workspace egress require operator opt-in"
                )
            price_in, price_out = spec.input_microusd_per_token, spec.output_microusd_per_token
            if (
                spec.commercial
                and not spec.subscription
                and (price_in is None or price_out is None or not (price_in or price_out))
            ):
                raise FactoryError(
                    "Configure nonzero commercial token rates before running this model"
                )
            for attempt in range(min(config.routing.max_retries, agent_spec.retries) + 1):
                async with self.slots[key]:
                    reservation = None
                    if spec.subscription:
                        self.store.reserve_subscription(project, key)
                    elif spec.commercial:
                        assert price_in is not None and price_out is not None
                        reservation = self.store.reserve(
                            project,
                            input_bound * price_in + output_limit * price_out,
                        )
                    started = monotonic()
                    try:
                        async with asyncio.timeout(
                            min(spec.timeout_seconds, agent_spec.timeout_seconds)
                        ):
                            response = await self.adapters[key].generate(
                                ModelRequest(
                                    instructions=safe_instructions,
                                    prompt=safe_payload,
                                    schema_=clean_schema,
                                    effort=effort,
                                    max_output_tokens=output_limit,
                                )
                            )
                    except TimeoutError:
                        error = ProviderError("Model generation timed out", retryable=True)
                    except ProviderError as exc:
                        error = exc
                    else:
                        usage = response.usage
                        if (
                            reservation is not None
                            and usage.input_tokens is not None
                            and usage.output_tokens is not None
                        ):
                            assert price_in is not None and price_out is not None
                            usage.estimated_cost_microusd = (
                                usage.input_tokens * price_in + usage.output_tokens * price_out
                            )
                            self.store.settle(project, reservation, usage.estimated_cost_microusd)
                        self.store.log(
                            project.id,
                            "model",
                            agent=agent,
                            model=key,
                            model_id=model_id(spec),
                            effort=effort,
                            attempt=attempt + 1,
                            duration_ms=round((monotonic() - started) * 1000),
                            usage=usage.model_dump(),
                            controls=response.effective_controls,
                        )
                        if (
                            usage.input_tokens or 0
                        ) > limits.max_input_tokens + spec.managed_input_tokens or (
                            usage.output_tokens or 0
                        ) > output_limit:
                            raise FactoryError(
                                "Provider reported usage above the requested token limits"
                            )
                        return response
                    self.store.log(
                        project.id,
                        "model_failure",
                        agent=agent,
                        model=key,
                        elapsed_ms=round((monotonic() - started) * 1000),
                        attempt=attempt + 1,
                        error=str(error),
                        effort=effort,
                    )
                    if not error.retryable:
                        raise error
        raise error or FactoryError("No compatible model is available")
