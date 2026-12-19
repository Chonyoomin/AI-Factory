"""Translate configured subscription model and reasoning assignments."""

NATIVE_EFFORT = {
    "minimal": "low", "low": "low", "medium": "medium", "high": "high", "maximum": "xhigh",
}


def assigned_model(agent: str, configured_model: str, agent_models: dict[str, str]) -> str:
    if configured_model != "default":
        return configured_model
    return agent_models.get(agent, configured_model)
