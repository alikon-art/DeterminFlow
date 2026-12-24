"""配置关闭自动化调度时，启动路径不构造 CronScheduler。"""
from types import SimpleNamespace

from src import web_server


def test_disabled_cron_scheduler_config_does_not_create_scheduler(monkeypatch):
    monkeypatch.setattr(web_server, "CRON_SCHEDULER_ENABLED", False)
    constructed = []

    class RecordingScheduler:
        def __init__(self, *args, **kwargs):
            constructed.append((args, kwargs))

    monkeypatch.setattr("src.cron.scheduler.CronScheduler", RecordingScheduler)

    created = web_server.create_cron_scheduler(SimpleNamespace(), object())

    assert created is None
    assert constructed == []
