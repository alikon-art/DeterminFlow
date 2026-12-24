"""api_routes 各路由模块共用的辅助函数，函数体从原文件原样搬出。"""

from fastapi import HTTPException, Request

from src.agent import turn_activity


def _get_session_manager(request: Request):

    return request.app.state.session_manager


def _runtime_draining_response(error: turn_activity.RuntimeDraining) -> HTTPException:
    return HTTPException(
        status_code=503,
        detail={"code": error.code, "message": str(error)},
        headers={"Retry-After": str(error.retry_after_seconds)},
    )

def _get_mcp_client(request: Request):

    return request.app.state.mcp_client

def _get_prompt_manager(request: Request):

    return request.app.state.prompt_manager



def _get_prompt_manager_by_type(request: Request, prompt_type: str = "main"):
    """获取指定 prompt_type 的提示词管理器（委托给 _get_prompt_manager）。"""
    return _get_prompt_manager(request)

def _get_runtime_registry(request: Request):
    from src.session_runtime.availability import registry_for_manager

    extensions = getattr(request.app.state, "extension_manager", None)
    if extensions is not None and hasattr(extensions, "session_runtime_registry"):
        return extensions.session_runtime_registry
    return registry_for_manager(getattr(request.app.state, "session_manager", None))

def _get_agent_config_manager(request: Request):
    return getattr(request.app.state, "agent_config_manager", None)

def _validate_requested_agent_type(agent_type: str | None) -> None:
    from src.agent.definition import unknown_agent_type_error

    error = unknown_agent_type_error(agent_type)
    if error:
        raise HTTPException(status_code=400, detail=error)


def web_principal(request):
    # 调用时再读取 api_routes.web_principal，测试打桩原模块属性后仍然作用到这些路由。
    from src.web.api_routes import web_principal as current
    return current(request)
