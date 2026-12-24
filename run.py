"""DeterminFlow entry point for running the backend from source."""
import os
import sys
from pathlib import Path

# 将项目根目录加入 sys.path
sys.path.insert(0, str(Path(__file__).parent))


if __name__ == "__main__":
    import uvicorn
    from dotenv import load_dotenv
    load_dotenv()

    from src.core.event_loop import configure_standard_asyncio
    configure_standard_asyncio()

    # 日志级别唯一入口：需要诊断日志时设置 LOG_LEVEL=DEBUG
    os.environ.setdefault("LOG_LEVEL", "INFO")

    from src.web_server import app
    from src.config import WEB_HOST

    # 与本机主机名检查读同一个值，检查才反映实际的监听地址。
    host = WEB_HOST
    port = int(os.getenv("WEB_PORT", "8020"))

    print("\n  🚀 DeterminFlow")
    print("  当前只启动本机接口，没有界面；界面随桌面安装包提供。")
    print(f"  接口地址: http://{f'[{host}]' if ':' in host else host}:{port}\n", flush=True)

    # 并发限制：防止事件循环被过载（百级 Agent 并发时数千 coroutine 竞争）
    limit_concurrency = int(os.getenv("UVICORN_LIMIT_CONCURRENCY", "200"))
    backlog = int(os.getenv("UVICORN_BACKLOG", "2048"))

    uvicorn.run(
        "src.web_server:app",
        loop="asyncio",
        host=host,
        port=port,
        reload=False,
        log_level="info",
        limit_concurrency=limit_concurrency,
        backlog=backlog,
    )
