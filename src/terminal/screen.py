"""Agent-facing screen rendering."""
from __future__ import annotations

from inspect import Parameter, signature

import pyte


def _accepts_private(callback) -> bool:
    return any(
        parameter.kind == Parameter.VAR_KEYWORD or (
            parameter.name == "private" and parameter.kind in (Parameter.KEYWORD_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
        )
        for parameter in signature(callback).parameters.values()
    )


# Stream can pass private=True for any CSI event. HistoryScreen's bound
# wrappers accept **kwargs even when the underlying callback cannot.
_PRIVATE_CALLBACKS = frozenset(
    name for name in {*pyte.Stream.csi.values(), "debug"}
    if name != "select_graphic_rendition"
    and all(_accepts_private(getattr(cls, name)) for cls in (pyte.Screen, pyte.HistoryScreen))
)


class _Screens:
    def __init__(self, cols: int, rows: int):
        self.main = pyte.HistoryScreen(cols, rows, history=5000)
        self.alternate: pyte.Screen | None = None

    @property
    def active(self) -> pyte.Screen:
        return self.alternate if self.alternate is not None else self.main

    def __getattr__(self, name):
        # pyte caches event callbacks when attaching a screen. Resolve the
        # active buffer at dispatch time so its parser survives a mode switch.
        def dispatch(*args, **kwargs):
            if name not in _PRIVATE_CALLBACKS and kwargs.pop("private", False):
                return None
            return getattr(self.active, name)(*args, **kwargs)
        return dispatch

    def set_mode(self, *modes: int, private: bool = False) -> None:
        for mode in modes:
            if private and mode in {47, 1047, 1049}:
                if self.alternate is None:
                    self.alternate = pyte.Screen(self.main.columns, self.main.lines)
            else:
                self.active.set_mode(mode, private=private)

    def reset_mode(self, *modes: int, private: bool = False) -> None:
        for mode in modes:
            if private and mode in {47, 1047, 1049}:
                self.alternate = None
            else:
                self.active.reset_mode(mode, private=private)


class TerminalScreen:
    def __init__(self, cols: int, rows: int):
        self._screens = _Screens(cols, rows)
        self._stream = pyte.Stream(self._screens)

    @property
    def alternate(self) -> bool:
        return self._screens.alternate is not None

    def reset_parser(self, *, reset_alternate: bool = False) -> None:
        if reset_alternate:
            self._screens.alternate = None
        self._stream = pyte.Stream(self._screens)

    def resize(self, cols: int, rows: int) -> None:
        self._screens.main.resize(lines=rows, columns=cols)
        if self._screens.alternate is not None:
            self._screens.alternate.resize(lines=rows, columns=cols)

    def feed_text(self, text: str) -> None:
        self._stream.feed(text)

    def feed_control(self, kind: str, data: bytes) -> None:
        if kind == "csi":
            # Some pyte versions treat xterm private SGR (such as Vim's
            # modifyOtherKeys) as an ordinary rendition. Keep it wire-only.
            if data[2:3] in (b"<", b"=", b">", b"?") and data.endswith(b"m"):
                return
            # Overlong CSI parameters can overflow pyte's numeric parser.
            if len(data) > 256 or data[-1] in (0x18, 0x1A):
                return
        self._stream.feed(data.decode("ascii", "replace"))

    def lines(self) -> list[str]:
        active = self._screens.active
        lines = []
        if isinstance(active, pyte.HistoryScreen):
            lines.extend(
                "".join(line[col].data for col in range(active.columns)).rstrip()
                for line in active.history.top
            )
        screen = [line.rstrip() for line in active.display]
        while len(screen) > active.cursor.y + 1 and not screen[-1]:
            screen.pop()
        return lines + screen
