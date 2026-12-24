"""Static validation using the same declarations and request mapping as inference."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from src.core.llm_client import _merge_params
from src.core.model_manager import get_model_manager


def validate_model_configuration(model: str, model_params: dict[str, Any]) -> dict:
    """Normalize explicit overrides without constructing a client or calling a model.

    The fingerprint binds both the overrides and their effective request mapping,
    so inherited defaults or a model's adapter changing invalidates probe receipts.
    """
    manager = get_model_manager()
    if model not in manager.get_all_models():
        raise ValueError("Selected model is not configured in Core")
    provider_id, model_name = model.split(":", 1)
    capabilities = manager.get_model_capabilities(model)
    schema = capabilities["model_params"]
    unknown = sorted(set(model_params) - set(schema))
    if unknown:
        raise ValueError("Unsupported model parameters: " + ", ".join(unknown))
    params: dict[str, Any] = {}
    for key, value in model_params.items():
        field = schema[key]
        field_type = field.get("type")
        if value is None:
            if key == "reasoning_effort":
                continue  # Default is inheritance, never an upstream effort value.
            if not field.get("nullable") and field_type != "json_mode":
                raise ValueError(f"Model parameter {key} cannot be null")
        elif field_type == "boolean":
            if not isinstance(value, bool):
                raise ValueError(f"Invalid model parameter: {key}")
        elif field_type == "select":
            if not isinstance(value, str):
                raise ValueError(f"Invalid model parameter: {key}")
            value = field.get("aliases", {}).get(value, value)
            if value not in field.get("options", []):
                raise ValueError(f"Invalid model parameter: {key}")
        elif field_type in {"number", "range"}:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not -1e308 <= value <= 1e308
                or not math.isfinite(value)
                or (field.get("min") is not None and value < field["min"])
                or (field.get("max") is not None and value > field["max"])
            ):
                raise ValueError(f"Invalid model parameter: {key}")
            # Canonical numeric encoding keeps 1 and 1.0 receipts interchangeable.
            if value == int(value):
                value = int(value)
            elif key == "thinking_budget":
                raise ValueError("thinking_budget must be an integer")
        elif field_type == "json_mode":
            if value != {"type": "json_object"}:
                raise ValueError(f"Invalid model parameter: {key}")
        else:
            raise ValueError(f"Unsupported model parameter type: {key}")
        params[key] = value

    # Preserve existing budget-mode configurations; explicitly selecting effort
    # disables an inherited budget, exactly as the runtime merge does.
    effort_field = schema.get("reasoning_effort", {})
    if "thinking_budget" in effort_field.get("exclusive_with", []):
        if params.get("thinking_budget") is not None:
            params.pop("reasoning_effort", None)
        elif params.get("reasoning_effort") is not None:
            params["thinking_budget"] = None

    provider = manager.get_provider(provider_id)
    request: dict[str, Any] = {}
    _merge_params(manager, provider_id, model_name, provider, params, request)
    identity = {
        "version": 1,
        "model": model,
        "provider_type": capabilities["provider_type"],
        "base_url": provider.get("base_url"),
        "model_params": params,
        "request": request,
    }
    fingerprint = hashlib.sha256(
        json.dumps(
            identity, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    return {
        "model": model,
        "provider_type": capabilities["provider_type"],
        "model_params": params,
        "fingerprint": fingerprint,
    }
