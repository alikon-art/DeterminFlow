import json


class _CaptureConnection:
    def __init__(self):
        self.events: list[dict] = []

    def enqueue(self, message: str, _event_type: str) -> bool:
        self.events.append(json.loads(message))
        return True


class _EventGraph:
    def __init__(self, events: list[dict], error: Exception | None = None):
        self.events = events
        self.error = error
        self.called = False

    async def astream_events(self, *_args, **_kwargs):
        self.called = True
        for event in self.events:
            yield event
        if self.error is not None:
            raise self.error
