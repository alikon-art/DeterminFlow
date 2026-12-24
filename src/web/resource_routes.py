"""Plugin resource policy errors and read-only release inspection."""

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

from src.resources.policy import ResourceReadOnlyError, resource_access


class ResourcePolicyRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def guarded(request: Request):
            try:
                return await handler(request)
            except ResourceReadOnlyError as error:
                return JSONResponse(status_code=403, content={"detail": error.detail})

        return guarded


router = APIRouter()


def _public_model_fields(values: dict) -> dict:
    """Expose scalar model controls only; arbitrary provider data may hold keys."""
    result = dict(values)
    params = result.get("model_params")
    if isinstance(params, dict):
        numbers = {"temperature", "top_p", "presence_penalty", "frequency_penalty",
                   "max_tokens", "max_output_tokens", "thinking_budget", "stream_chunk_timeout"}
        efforts = {"minimal", "low", "medium", "high", "xhigh", "max", "ultra", "none"}
        result["model_params"] = {
            key: value if (
                key in numbers and isinstance(value, (int, float)) and not isinstance(value, bool)
                or key == "thinking_enabled" and isinstance(value, bool)
                or key == "reasoning_effort" and isinstance(value, str) and value in efforts
                or value is None
            ) else "[redacted]"
            for key, value in params.items()
        }
    elif params is not None:
        result["model_params"] = "[redacted]"
    if "model" in result and not isinstance(result["model"], (str, type(None))):
        result["model"] = "[redacted]"
    return result


@router.get("/extension-resource-overrides")
async def list_extension_resource_overrides(request: Request):
    """List current plugin field differences without writing or returning secrets."""
    resources = []
    for store in request.app.state.extension_resource_stores.values():
        for item in store.modified_resources():
            resources.append({**item,
                              **resource_access(item["resource_owner"], item["resource_type"], item["section"]),
                              "defaults": _public_model_fields(item["defaults"]),
                              "effective": _public_model_fields(item["effective"])})
    return {"resources": resources}
