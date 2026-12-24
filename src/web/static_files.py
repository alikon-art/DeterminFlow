"""前端构建产物的静态返回。"""

from pathlib import Path

from starlette.responses import Response
from starlette.staticfiles import StaticFiles
from starlette.types import Scope


class WebAppFiles(StaticFiles):
    """让浏览器每次打开都向服务器核对首页等固定名称的文件。

    不带 Cache-Control 时浏览器会自行推算有效期，更新后仍可能直接显示缓存里的旧首页。
    ``assets/`` 下的文件名带内容哈希，内容变化时名称随之变化，不需要核对。
    """

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        if Path(path).parts[:1] != ("assets",):
            response.headers["Cache-Control"] = "no-cache"
        return response
