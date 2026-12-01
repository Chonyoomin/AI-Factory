import asyncio
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from time import monotonic
from typing import Any

import httpx

from factory.config import FactoryError, Settings, env_value
from factory.execution import DockerRunner
from factory.models import HTTPAdapter, capacity, local_endpoint, make_adapter, model_id
from factory.schemas import ModelRequest
from factory.security import Workspace
from factory.skills import Skills


def hardware() -> dict[str, Any]:
    result: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "logical_cpus": os.cpu_count(),
        "cpu": platform.processor() or None,
    }
    if os.name == "nt":
        import ctypes
        import struct

        data = ctypes.create_string_buffer(64)
        struct.pack_into("I", data, 0, 64)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(data):  # type: ignore[attr-defined]
            result["ram_bytes"] = struct.unpack_from("Q", data, 8)[0]
    elif hasattr(os, "sysconf"):
        try:
            result["ram_bytes"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (ValueError, OSError):
            pass
    if shutil.which("nvidia-smi"):
        try:
            probe = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                capture_output=True,
                timeout=5,
                check=False,
                text=True,
            )
            if not probe.returncode:
                result["nvidia_gpu_and_vram"] = probe.stdout.splitlines()
        except (OSError, subprocess.TimeoutExpired):
            pass
    return result


async def _probe_model(
    settings: Settings, name: str, benchmark_local: bool, benchmark_subscriptions: bool
) -> dict[str, Any]:
    spec = settings.models.models[name]
    adapter = make_adapter(spec)
    result: dict[str, Any] = {
        "provider": spec.provider,
        "configured_model": env_value(spec.model),
        "structured_output_configured": spec.structured,
        "reasoning": spec.reasoning,
        "provider_native_tools": False,
        "factory_tools": "permission-controlled JSON requests",
        "billing": "subscription" if spec.subscription else ("api" if spec.commercial else "local"),
    }
    try:
        result["context_tokens"] = capacity(spec)
        async with asyncio.timeout(10):
            await adapter.health()
        result["healthy"] = True
        if isinstance(adapter, HTTPAdapter) and not spec.commercial and benchmark_local:
            definition, headers = adapter.connection()
            async with httpx.AsyncClient(timeout=5, trust_env=False) as client:
                response = await client.get(
                    local_endpoint(definition)[:-3] + "/api/v1/models", headers=headers
                )
                if response.is_success:
                    for item in response.json().get("models", []):
                        if item.get("key") == model_id(spec):
                            result["quantization"] = item.get("quantization")
                            result["format"] = item.get("format")
                            result["loaded_instances"] = item.get("loaded_instances")
        if (not spec.commercial and benchmark_local) or (
            spec.subscription and benchmark_subscriptions
        ):
            started = monotonic()
            async with asyncio.timeout(spec.timeout_seconds):
                benchmark = await adapter.generate(
                    ModelRequest(
                        instructions="Return the requested JSON object.",
                        prompt='Return an object with the value "ok" for "result".',
                        schema_={
                            "type": "object",
                            "properties": {"result": {"type": "string", "enum": ["ok"]}},
                            "required": ["result"],
                            "additionalProperties": False,
                        },
                        effort="minimal",
                        max_output_tokens=1024 if spec.subscription else 512,
                    )
                )

            elapsed = monotonic() - started
            if json.loads(benchmark.content) != {"result": "ok"}:
                raise FactoryError("Model did not satisfy the benchmark contract")
            result["benchmark"] = {
                "duration_ms": round(elapsed * 1_000),
                "usage": benchmark.usage.model_dump(),
                "controls": benchmark.effective_controls,
                "output_tokens_per_second": (
                    round(benchmark.usage.output_tokens / elapsed, 2)
                    if benchmark.usage.output_tokens is not None
                    else None
                ),
            }
    except (FactoryError, TimeoutError, httpx.HTTPError, ValueError) as exc:
        result["healthy"] = False
        result["reason"] = str(exc) if isinstance(exc, FactoryError) else type(exc).__name__
    return result


async def doctor(
    settings: Settings,
    *,
    probe: bool = False,
    benchmark_local: bool = False,
    benchmark_subscriptions: bool = False,
) -> dict[str, Any]:
    Skills(settings).verify()
    result: dict[str, Any] = {
        **hardware(),
        "git": bool(shutil.which("git")),
        "skill_pins_verified": True,
    }
    try:
        result["docker"] = DockerRunner().check(Workspace(Path(settings.root), settings.security))
    except FactoryError as exc:
        result["docker"] = str(exc)
    if probe:
        names = sorted(settings.active_models)
        reports = await asyncio.gather(
            *(
                _probe_model(settings, name, benchmark_local, benchmark_subscriptions)
                for name in names
            )
        )
        result["models"] = dict(zip(names, reports, strict=True))
    return result
