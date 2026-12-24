"""HTTP API 主路由对象。各路由模块往这个对象上注册，注册顺序由 api_routes 的导入顺序决定。"""

from fastapi import APIRouter, Depends

from src.web.checkpoint_branch_routes import guard_generic_session_entry
from src.web.resource_routes import ResourcePolicyRoute

router = APIRouter(prefix="/api", dependencies=[Depends(guard_generic_session_entry)], route_class=ResourcePolicyRoute)
