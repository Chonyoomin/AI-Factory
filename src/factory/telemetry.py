"""Summarize local inference audit events without filling in missing provider usage."""

from collections.abc import Iterable
from typing import Any

from factory.schemas import ExecutionRecord, Usage

_USAGE_FIELDS = tuple(Usage.model_fields)
_LEGACY_ATTEMPTS = {"model", "model_failure", "routing_classification"}


def summarize_inference(records: Iterable[ExecutionRecord]) -> dict[str, Any]:
    """Count provider attempts once and sum only metrics with complete reporting."""
    attempts = 0
    counts = dict.fromkeys(_USAGE_FIELDS, 0)
    sums = dict.fromkeys(_USAGE_FIELDS, 0)
    for record in records:
        data = record.data
        observed = record.kind == "routing_dispatch" and "duration_ms" in data
        legacy = record.kind in _LEGACY_ATTEMPTS and "request_id" not in data
        if not (observed or legacy):
            continue
        attempts += 1
        usage = data.get("usage")
        if not isinstance(usage, dict):
            continue
        for name in _USAGE_FIELDS:
            amount = usage.get(name)
            if type(amount) is int and amount >= 0:
                counts[name] += 1
                sums[name] += amount
    return {
        "attempts": attempts,
        "reported_counts": counts,
        "totals": {
            name: sums[name] if attempts and counts[name] == attempts else None
            for name in _USAGE_FIELDS
        },
    }
