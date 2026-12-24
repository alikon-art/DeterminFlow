"""Storage settings, the archive listing and its restore and delete actions."""
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel

from src.extension_host.plugin_routes import require_plugin_write_access
from src.storage_retention.archive import ArchiveCorrupt
from src.storage_retention.settings import parse_storage_settings

router = APIRouter(prefix="/api/storage")


def service_for(request: Request):
    service = getattr(request.app.state, "storage_retention", None)
    if service is None:
        raise HTTPException(503, "存储管理不可用")
    return service


def settings_payload(service) -> dict:
    return {"settings": service.settings().to_dict(), "read_error": service.settings_store.read_error}


@router.get("/settings")
async def get_settings(request: Request):
    return settings_payload(service_for(request))


class SettingsUpdate(BaseModel):
    settings: dict


@router.put("/settings", dependencies=[Depends(require_plugin_write_access)])
async def put_settings(payload: SettingsUpdate, request: Request):
    service = service_for(request)
    try:
        settings = parse_storage_settings({**service.settings().to_dict(), **payload.settings})
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    await service.replace_settings(settings)
    return settings_payload(service)


@router.get("/archives")
async def list_archived_units(request: Request, offset: int = Query(0, ge=0),
                              limit: int = Query(50, ge=1, le=200)):
    return await service_for(request).archives_page(offset=offset, limit=limit)


@router.post("/archives/{unit_id}/restore", dependencies=[Depends(require_plugin_write_access)])
async def restore_archived_unit(unit_id: str, request: Request):
    try:
        manifest = await service_for(request).restore(unit_id)
    except LookupError as error:
        raise HTTPException(404, "归档不存在") from error
    except FileExistsError as error:
        raise HTTPException(409, "同名的会话或任务已存在，无法恢复") from error
    except ArchiveCorrupt as error:
        raise HTTPException(422, "归档包无法读取") from error
    return {"unit_id": manifest.get("unit_id"), "session_count": manifest.get("session_count")}


@router.delete("/archives/{unit_id}", dependencies=[Depends(require_plugin_write_access)])
async def delete_archived(unit_id: str, request: Request):
    try:
        await service_for(request).delete(unit_id)
    except LookupError as error:
        raise HTTPException(404, "归档不存在") from error
    return {"unit_id": unit_id}


@router.post("/run", dependencies=[Depends(require_plugin_write_access)])
async def run_now(request: Request):
    return await service_for(request).run_once(trigger="manual")
