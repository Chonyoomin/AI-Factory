import asyncio
import ipaddress
import json
from time import monotonic
from typing import Any, Literal, Protocol
from urllib.parse import urlsplit
from uuid import uuid4

import httpx

from factory.config import Effort, FactoryError, ModelSpec, Settings, env_value
from factory.execution import RecoverableFailure
from factory.persistence import BudgetExhausted, Project, Store, clean, redact
from factory.subscription_profiles import assigned_model
from factory.schemas import BudgetContext, BudgetMetric, CommercialRoutingPolicy, ModelRequest, ModelResponse, RecoveryRoute, RouteAssessment, RouteDecision, Usage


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


def dispatch_model_id(spec: ModelSpec, agent: str) -> str:
    configured = model_id(spec)
    return assigned_model(agent, configured, spec.agent_models) if spec.subscription else configured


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
                if choice.get("finish_reason") == "length":
                    raise RecoverableFailure("truncated_output", "Local structured response reached its token cap")
                if choice.get("finish_reason") not in {None, "stop"}:
                    raise ProviderError("Local structured response did not finish")
                return ModelResponse(
                    content=choice["message"]["content"],
                    usage=Usage(
                        input_tokens=integer(usage, "prompt_tokens"),
                        actual_cost_microusd=integer(usage, "actual_cost_microusd"),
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
                if data.get("stop_reason") == "max_tokens":
                    raise RecoverableFailure("truncated_output", "Claude structured response reached its token cap")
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
                        actual_cost_microusd=integer(usage, "actual_cost_microusd"),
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
                    actual_cost_microusd=integer(usage, "actual_cost_microusd"),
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

    @staticmethod
    def _budget_context(project: Project, agent: str, payload: dict[str, Any]) -> BudgetContext:
        task = payload.get("task")
        task_id = task.get("task_id") if isinstance(task, dict) else None
        return BudgetContext(project=project.id, agent=agent, task=task_id, request=f"request-{uuid4().hex}")

    def _authorize_commercial(self, project: Project, spec: ModelSpec) -> None:
        if spec.commercial and not project.external_models:
            raise FactoryError("Commercial inference and workspace egress require operator opt-in")
        if (self.settings.subscriptions or project.subscription_mode) and spec.commercial and not spec.subscription:
            raise FactoryError("The subscription profile cannot execute usage-billed API calls")

    @staticmethod
    def _route_price(
        name: str, spec: ModelSpec, policy: CommercialRoutingPolicy,
    ) -> tuple[int, int, bool]:
        if not spec.commercial or spec.subscription:
            return 0, 0, False
        input_rate, output_rate = spec.input_microusd_per_token, spec.output_microusd_per_token
        if input_rate is not None and output_rate is not None and (input_rate or output_rate):
            return input_rate, output_rate, False
        conservative = policy.cost_ceilings.get(name)
        if conservative is None:
            raise FactoryError("Configure nonzero commercial token rates or a conservative bound before running this model")
        return (max(input_rate or 0, conservative.input_microusd_per_token),
                max(output_rate or 0, conservative.output_microusd_per_token), True)

    def _routing_chain(
        self, primary: str, agent: str, policy: CommercialRoutingPolicy,
    ) -> list[str]:
        routing = self.settings.router.routing
        if not routing.allow_commercial_fallback:
            return [primary]
        legacy = routing.fallback_models.get(agent)
        if legacy == primary and self.settings.models.agents[agent] != primary:
            legacy = None  # A caller deliberately selected the configured fallback as its primary.
        ordered: list[str] = []
        seen: set[str] = set()
        name: str | None = primary
        while name is not None:
            if name in seen:
                raise FactoryError("Commercial fallback cycle")
            if name not in self.settings.models.models:
                raise FactoryError("Unknown model in the fallback chain")
            seen.add(name)
            ordered.append(name)
            name = policy.fallback_by_model.get(name) or (legacy if len(ordered) == 1 else None)
        return ordered

    async def _budgeted_generate(
        self, project: Project, context: BudgetContext, key: str, request: ModelRequest,
        *, input_bound: int, timeout: float, retry: bool = False,
        policy: CommercialRoutingPolicy | None = None, decision: str = "direct",
        purpose: str = "generation",
    ) -> ModelResponse:
        spec = self.settings.models.models[key]
        if spec.subscription:
            request = request.model_copy(update={"agent": context.agent})
        policy = policy or self.store.commercial_routing(project.id)
        estimate: dict[BudgetMetric, int] = {
            "tokens": input_bound + spec.managed_input_tokens + request.max_output_tokens,
        }
        if retry:
            estimate["retries"] = 1
        try:
            self._authorize_commercial(project, spec)
            input_rate, output_rate, uncertain = self._route_price(key, spec, policy)
            if spec.commercial:
                estimate["commercial_calls"] = 1
                if not spec.subscription:
                    estimate["commercial_cost_microusd"] = input_bound * input_rate + request.max_output_tokens * output_rate
            else:
                estimate["local_runtime_ms"] = max(1, round(timeout * 1000))
            scoped, charge = self.store.reserve_inference(project, context, key, estimate, subscription=spec.subscription)
        except FactoryError as exc:
            self.store.log(project.id, "routing_dispatch", agent=context.agent, model=key,
                           decision="denied", reason=redact(str(exc)))
            raise

        started = monotonic()
        observed: dict[BudgetMetric, int] = {}
        local_ms = scoped.usage.get("local_runtime_ms")
        response = None
        outcome = "failed"
        try:
            async with asyncio.timeout(local_ms / 1000 if local_ms is not None else timeout):
                response = await self.adapters[key].generate(request)
            usage = response.usage
            if usage.input_tokens is not None and usage.output_tokens is not None:
                observed["tokens"] = usage.input_tokens + usage.output_tokens
                if charge is not None:
                    cost = usage.input_tokens * input_rate + usage.output_tokens * output_rate
                    observed["commercial_cost_microusd"] = cost
                    if not uncertain and usage.estimated_cost_microusd is None:
                        usage.estimated_cost_microusd = cost
            if charge is not None:
                response.effective_controls["cost_uncertain"] = uncertain or "commercial_cost_microusd" not in observed
            outcome = "succeeded"
            return response
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        finally:
            elapsed = round((monotonic() - started) * 1000)
            if local_ms is not None:
                observed["local_runtime_ms"] = elapsed
            try:
                self.store.settle_inference(project, scoped, observed, charge=charge)
            finally:
                self.store.log(
                    project.id, "routing_dispatch", agent=context.agent, model=key,
                    model_id=dispatch_model_id(spec, context.agent) if spec.subscription else env_value(spec.model),
                    task=context.task, request_id=context.request,
                    decision=decision, duration_ms=elapsed, outcome=outcome, purpose=purpose,
                    model_config={
                        "provider": spec.provider, "structured": spec.structured,
                        "reasoning": spec.reasoning, "concurrency": spec.concurrency,
                        "context_tokens": env_value(spec.context_tokens),
                        "timeout_seconds": local_ms / 1000 if local_ms is not None else timeout,
                    },
                    requested_settings={"effort": request.effort, "max_output_tokens": request.max_output_tokens},
                    effective_settings=response.effective_controls if response is not None else {},
                    usage=(response.usage if response is not None else Usage()).model_dump(),
                    reserved_cost_microusd=scoped.usage.get("commercial_cost_microusd"),
                    cost_uncertain=charge is not None and (uncertain or "commercial_cost_microusd" not in observed),
                )

    async def decide_route(
        self, project: Project, agent: str, payload: dict[str, Any], *,
        deterministic: bool = False, model_override: str | None = None, input_bound: int = 0,
        budget: BudgetContext | None = None,
    ) -> RouteDecision:
        if deterministic:
            return RouteDecision(tier=0, risk="low", complexity="low", uncertainty="low", model=None, effort=None)
        assignment = self.settings.models.agents[agent]
        model = model_override or assignment
        if model not in self.settings.models.models:
            raise FactoryError("Unknown model assignment")
        spec = self.settings.models.models[model]
        supervisory = model != assignment and spec.commercial
        if supervisory and not project.external_models:
            raise FactoryError("Supervisory routing requires project authorization")
        task = payload.get("task") or {}
        context = payload.get("evidence", {}).get("routing_context") or payload.get("routing_context") or {}
        paths = task.get("allowed_paths", [])
        dependencies = task.get("dependencies", [])
        criteria = task.get("acceptance_criteria", [])
        risk = "high" if context.get("security_sensitive") or any(
            path.casefold().startswith((".github/", "configs/security", "src/factory/security")) for path in paths
        ) else "low"
        workload = len(paths) + len(dependencies) + max(0, len(criteria) - 1)
        complexity = "high" if context.get("architectural_impact") or workload >= 6 else "medium" if workload >= 3 else "low"
        missing = bool(context.get("missing_context"))
        uncertainty = "high" if missing else "medium" if context.get("prior_failures") else "low"
        tier: Literal[0, 1, 2, 3] = 3 if supervisory else 1
        if missing and not supervisory:
            tier = 2
            budget = budget or self._budget_context(project, agent, payload)
            assessment = await self._local_assessment(project, agent, risk, workload, uncertainty, budget)
            if assessment is not None:
                complexity, uncertainty = assessment.complexity, assessment.uncertainty
        config = self.settings.router
        effort = config.agents[agent]
        adaptive = config.adaptive_effort.get(agent)
        if adaptive and adaptive.enabled:
            names = ["minimal", "low", "medium", "high", "maximum"]
            minimum, maximum = names.index(adaptive.minimum), names.index(adaptive.maximum)
            target = names.index(max((complexity, uncertainty, risk), key=names.index))
            available = [profile for profile in names[minimum:maximum + 1]
                         if profile in config.effort_profiles and config.effort_profiles[profile].max_input_tokens >= input_bound]
            if available:
                effort = min(available, key=lambda profile: abs(names.index(profile) - target))
            else:
                raise FactoryError("No authorized effort profile fits the context")
        limits = config.effort_profiles[effort]
        return RouteDecision(tier=tier, risk=risk, complexity=complexity, uncertainty=uncertainty,
                             model=model, effort=effort, max_input_tokens=limits.max_input_tokens,
                             max_output_tokens=limits.max_output_tokens)

    async def _local_assessment(
        self, project: Project, agent: str, risk: str, workload: int, uncertainty: str,
        budget: BudgetContext,
    ) -> RouteAssessment | None:
        local = next((name for name in self.adapters if not self.settings.models.models[name].commercial
                      and self.settings.models.models[name].structured), None)
        if local is None:
            return None
        spec = self.settings.models.models[local]
        request = ModelRequest(
            instructions="Classify complexity and uncertainty using only the supplied observations. Return JSON.",
            prompt=json.dumps({"risk": risk, "scope_and_dependency_count": workload, "uncertainty": uncertainty}),
            schema_=provider_schema(RouteAssessment.model_json_schema()),
            effort="minimal", max_output_tokens=256,
        )
        try:
            if capacity(spec) < 1536:
                return None
            async with self.slots[local]:
                response = await self._budgeted_generate(project, budget, local, request, input_bound=1280,
                                                         timeout=min(10, spec.timeout_seconds), purpose="classification")
            if ((response.usage.input_tokens or 0) > 1280 or
                    (response.usage.output_tokens or 0) > request.max_output_tokens):
                raise ValueError("Local classification exceeded its token bounds")
            assessment = RouteAssessment.model_validate_json(response.content)
        except BudgetExhausted:
            raise
        except (FactoryError, TimeoutError, ValueError) as exc:
            self.store.log(project.id, "routing_classification_unresolved", agent=agent,
                           model=local, failure=type(exc).__name__)
            return None
        self.store.log(project.id, "routing_classification", agent=agent, model=local,
                       request_id=budget.request, usage=response.usage.model_dump(),
                       assessment=assessment.model_dump())
        return assessment

    def compare_routes(
        self,
        project: Project,
        agent: str,
        input_bound: int,
        *,
        model_override: str | None = None,
        dispatch_effort: str | None = None,
        policy: CommercialRoutingPolicy | None = None,
        denials: dict[str, str] | None = None,
        use_fallback: bool = True,
    ) -> list[dict[str, Any]]:
        config = self.settings.router
        primary = model_override or self.settings.models.agents[agent]
        policy = policy or self.store.commercial_routing(project.id)
        names = self._routing_chain(primary, agent, policy) if use_fallback else [primary]
        history = self.store.routing_statistics(project.id, names)
        remaining = project.budget_microusd - self.store.spent(project.id)
        used_calls = sum(self.store.subscription_calls(project.id).values())
        max_retries = min(self.settings.agents.agents[agent].retries, config.routing.max_retries)
        adaptive = config.adaptive_effort.get(agent)
        order = ("minimal", "low", "medium", "high", "maximum")
        efforts = (config.agents[agent],)
        if dispatch_effort is not None:
            efforts = (dispatch_effort,)
        elif adaptive and adaptive.enabled:
            efforts = order[order.index(adaptive.minimum):order.index(adaptive.maximum) + 1]

        options = []
        for name in names:
            latency, success = history[name]
            for effort in efforts:
                try:
                    spec = self.settings.models.models[name]
                    limits = config.effort_profiles[effort]
                except KeyError as exc:
                    raise FactoryError("Unknown route configuration") from exc
                try:
                    output, context, cost = self._route_capacity(
                        project, name, spec, limits, input_bound, remaining, used_calls, policy
                    )
                except FactoryError as exc:
                    if denials is not None:
                        denials[name] = redact(str(exc))
                    if name == primary and dispatch_effort is not None:
                        raise
                    continue
                options.append({
                    "model": name, "effort": effort, "input_tokens": input_bound,
                    "output_tokens": output, "context_capacity": context, "max_retries": max_retries,
                    "commercial_microusd": cost, "uses_subscription": spec.subscription,
                    "observed_latency_ms": latency, "observed_success_rate": success,
                })
        return options

    def _route_capacity(
        self, project: Project, name: str, spec: ModelSpec, limits: Effort,
        input_bound: int, remaining: int, used_calls: int, policy: CommercialRoutingPolicy,
    ) -> tuple[int, int, int]:
        if name not in self.adapters:
            raise FactoryError("Unknown model assignment")
        self._authorize_commercial(project, spec)
        if not spec.structured:
            raise FactoryError("The assigned model does not support structured output")
        context = capacity(spec)
        output = min(limits.max_output_tokens, context - input_bound - spec.managed_input_tokens)
        if input_bound > limits.max_input_tokens or output <= 0:
            raise FactoryError("The assigned model context cannot fit the routed request")
        if spec.subscription and used_calls >= project.subscription_call_limit:
            raise FactoryError("Subscription call allowance exhausted")
        cost = 0
        if spec.commercial and not spec.subscription:
            price_in, price_out, _ = self._route_price(name, spec, policy)
            cost = input_bound * price_in + output * price_out
            if cost > remaining:
                raise FactoryError("Commercial model budget exhausted")
        return output, context, cost


    async def infer(
        self,
        project: Project,
        agent: str,
        instructions: str,
        payload: dict[str, Any],
        schema: dict[str, Any],
        *,
        model_override: str | None = None,
        recovery: RecoveryRoute | None = None,
    ) -> ModelResponse:
        config = self.settings.router
        if recovery:
            model_override = recovery.model
            provider = self.settings.models.models.get(recovery.model)
            if recovery.step in {"local_qwen", "higher_local_effort"}:
                permitted = recovery.model == "qwen-local" and provider and not provider.commercial
            elif recovery.step == "codex_diagnosis":
                permitted = provider and provider.provider == ("codex_cli" if project.subscription_mode else "codex_adapter")
            elif recovery.step == "claude_intervention":
                permitted = provider and provider.provider == ("claude_cli" if project.subscription_mode else "anthropic")
            else:
                permitted = False
            if not permitted or recovery.evidence.kind in {"infrastructure_failure", "missing_capability", "unresolved_requirement"}:
                raise FactoryError("The model dispatch does not match the recovery policy")
            adaptive = config.adaptive_effort.get(agent)
            order = ("minimal", "low", "medium", "high", "maximum")
            if (adaptive and adaptive.enabled
                    and not order.index(adaptive.minimum) <= order.index(recovery.effort) <= order.index(adaptive.maximum)):
                raise FactoryError("Recovery effort is outside the agent's authorized range")
            if recovery.effort != config.agents[agent]:
                if (recovery.step != "higher_local_effort" or recovery.evidence.kind != "insufficient_reasoning"
                        or not recovery.evidence.reasoning_justification or not adaptive or not adaptive.enabled
                        or order.index(recovery.effort) <= order.index(config.agents[agent])):
                    raise FactoryError("Recovery effort is not permitted by the agent's policy")
            if not project.external_models and recovery.step in {"codex_diagnosis", "claude_intervention"}:
                raise FactoryError("Supervisory routing requires project authorization")
            payload = {**payload, "routing_context": {}, "evidence": {**payload.get("evidence", {}), "routing_context": {}}}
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
        budget = self._budget_context(project, agent, payload)
        try:
            decision = await self.decide_route(project, agent, payload, model_override=model_override,
                                               input_bound=input_bound, budget=budget)
        except FactoryError as exc:
            self.store.log(project.id, "routing_dispatch", agent=agent,
                           model=model_override or self.settings.models.agents[agent],
                           decision="denied", reason=redact(str(exc)))
            raise
        assert decision.model is not None and decision.effort is not None
        effort = recovery.effort if recovery else decision.effort
        limits = config.effort_profiles[effort]
        if recovery:
            decision = decision.model_copy(update={"effort": effort, "max_input_tokens": limits.max_input_tokens,
                                                   "max_output_tokens": limits.max_output_tokens})
        if input_bound > limits.max_input_tokens:
            reason = f"{agent} context exceeds its configured input profile ({input_bound})"
            self.store.log(project.id, "routing_dispatch", agent=agent, model=decision.model,
                           decision="denied", reason=reason)
            raise FactoryError(reason)
        policy = self.store.commercial_routing(project.id)
        denials: dict[str, str] = {}
        try:
            options = self.compare_routes(
                project, agent, input_bound, model_override=decision.model, dispatch_effort=effort,
                policy=policy, denials=denials, use_fallback=recovery is None,
            )
        except FactoryError as exc:
            denials.setdefault(decision.model, redact(str(exc)))
            raise
        finally:
            for model, reason in denials.items():
                self.store.log(project.id, "routing_dispatch", agent=agent, model=model,
                               decision="denied", reason=reason)
        self.store.log(
            project.id, "routing_decision", agent=agent, eligible_options=options, **decision.model_dump()
        )
        agent_spec = self.settings.agents.agents[agent]
        error: ProviderError | None = None
        dispatches = 0
        for option in options:
            key = option["model"]
            spec = self.settings.models.models[key]
            output_limit = option["output_tokens"]
            for attempt in range(1 if recovery else option["max_retries"] + 1):
                async with self.slots[key]:
                    if recovery:
                        self.store.apply_control(project)
                        if project.status != "ready":
                            raise RecoverableFailure("tool_failure", "Recovery dispatch was stopped by operator control")
                    started = monotonic()
                    dispatches += 1
                    try:
                        response = await self._budgeted_generate(
                            project, budget, key,
                            ModelRequest(instructions=safe_instructions, prompt=safe_payload,
                                         schema_=clean_schema, effort=effort, max_output_tokens=output_limit),
                            input_bound=input_bound, timeout=min(spec.timeout_seconds, agent_spec.timeout_seconds),
                            retry=dispatches > 1, policy=policy,
                            decision="direct" if key == decision.model else "fallback",
                        )
                    except TimeoutError:
                        error = ProviderError("Model generation timed out", retryable=True)
                    except ProviderError as exc:
                        error = exc
                    else:
                        usage = response.usage
                        self.store.log(
                            project.id,
                            "model",
                            agent=agent,
                            model=key,
                            request_id=budget.request,
                            model_id=dispatch_model_id(spec, agent),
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
                        request_id=budget.request,
                        elapsed_ms=round((monotonic() - started) * 1000),
                        attempt=attempt + 1,
                        error=str(error),
                        effort=effort,
                    )
                    if not error.retryable:
                        raise error
        raise error or FactoryError("No compatible model is available")
