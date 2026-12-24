"""读取入模检查可展示的系统提示。"""
from typing import Any


def inspected_system_prompt(session: Any) -> tuple[str, dict]:
    if getattr(session, "runtime_kind", "native") == "native":
        return session.system_prompt, {}
    # 外部运行时持有真实入模历史，Core 只保存交给它的追加提示。
    snapshot = session.delegate_append_prompt
    if snapshot is None:
        return "", {
            "system_prompt_available": False,
            "system_prompt_unavailable_reason": "旧会话未保存追加提示，无法还原",
        }
    return snapshot, {"system_prompt_available": True}
