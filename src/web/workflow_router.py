"""工作流主路由对象。脚本库路由注册到同一个对象上，避免打乱原有注册顺序。"""

from fastapi import APIRouter

router = APIRouter(prefix="/api/workflows", tags=["workflows"])
