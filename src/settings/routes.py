"""HTTP routes for settings sections."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from src.settings.catalog import collect_plugin_sections, list_settings_sections

router = APIRouter(prefix="/api")


def _plugin_management(request: Request):
    manager = getattr(request.app.state, "extension_manager", None)
    return getattr(manager, "plugin_management", None)


@router.get("/settings/sections")
async def get_settings_sections(request: Request) -> dict[str, Any]:
    plugin_sections = collect_plugin_sections(_plugin_management(request))
    return {"sections": list_settings_sections(plugin_sections)}


class GlobalInstructionsUpdate(BaseModel):
    content: str


class GlobalInstructionsReference(BaseModel):
    prompt_type: str = Field(min_length=1)


def _prompt_manager(request: Request):
    manager = getattr(request.app.state, "prompt_manager", None)
    if manager is None:
        raise HTTPException(status_code=503, detail="提示词管理器不可用")
    return manager


def _agent_configs(request: Request) -> dict[str, Any]:
    manager = getattr(request.app.state, "agent_config_manager", None)
    if manager is None:
        return {}
    configs = manager.get_all_agents()
    return configs if isinstance(configs, dict) else {}


def _global_instructions_payload(request: Request) -> dict[str, Any]:
    from src.prompts.global_instructions import build_global_instructions_payload

    return build_global_instructions_payload(_prompt_manager(request), _agent_configs(request))


@router.get("/settings/global-instructions")
async def get_global_instructions(request: Request) -> dict[str, Any]:
    return _global_instructions_payload(request)


@router.put("/settings/global-instructions")
async def put_global_instructions(
    payload: GlobalInstructionsUpdate,
    request: Request,
) -> dict[str, Any]:
    from src.prompts.global_instructions import write_global_instructions_text

    _prompt_manager(request)
    try:
        write_global_instructions_text(payload.content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _global_instructions_payload(request)


@router.post("/settings/global-instructions/references")
async def post_global_instructions_reference(
    payload: GlobalInstructionsReference,
    request: Request,
) -> dict[str, Any]:
    from src.prompts.global_instructions import add_global_instructions_reference
    from src.resources.policy import ResourceReadOnlyError

    manager = _prompt_manager(request)
    try:
        add_global_instructions_reference(manager, payload.prompt_type)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="提示词模板不存在") from exc
    except ResourceReadOnlyError as exc:
        raise HTTPException(status_code=403, detail=exc.detail) from exc
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail="模板已有同名分段，未覆盖现有正文") from exc
    return _global_instructions_payload(request)


@router.get("/settings/about")
async def get_settings_about() -> dict[str, Any]:
    from src.settings.about import about_payload

    return about_payload()
