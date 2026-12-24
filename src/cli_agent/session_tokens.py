"""会话令牌：回答"是哪个会话在经桥调用"。只存散列，进程内有效。

会话以 CLI 运行时拉起时签发；会话结束或冷卸载时吊销；恢复时换新。
"""
from __future__ import annotations

import hashlib
import secrets
import threading


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class SessionTokenRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_hash: dict[str, str] = {}
        self._by_session: dict[str, str] = {}

    def issue(self, session_id: str) -> str:
        token = secrets.token_urlsafe(32)
        digest = _digest(token)
        with self._lock:
            previous = self._by_session.pop(session_id, None)
            if previous is not None:
                self._by_hash.pop(previous, None)
            self._by_hash[digest] = session_id
            self._by_session[session_id] = digest
        return token

    def resolve(self, token: str | None) -> str | None:
        if not isinstance(token, str) or not token:
            return None
        with self._lock:
            return self._by_hash.get(_digest(token))

    def revoke(self, session_id: str) -> None:
        with self._lock:
            digest = self._by_session.pop(session_id, None)
            if digest is not None:
                self._by_hash.pop(digest, None)

    def has(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._by_session


session_tokens = SessionTokenRegistry()
