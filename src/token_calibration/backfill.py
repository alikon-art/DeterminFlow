"""Compute starting coefficients from saved single-call sessions.

Run once before calibration has live samples:

    python -m src.token_calibration.backfill --data-dir /app/data [--dry-run]

Only sessions that made exactly one model call are used, because only then is
the saved context the exact input of the recorded call. Their input is the
saved context up to the final assistant reply. Provider input comes from the
session's own call ledger, or from the call ledger of the Workflow Task that
owns the session. Tool definitions are not saved with the session, so a
session that had tools bound counts low. A single sample whose ratio falls
outside the allowed coefficient range is dropped and reported as
``ratio_out_of_range`` instead of skewing the median.

Rows are written with source ``backfill``. A model whose table row already
comes from live samples is left unchanged.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from .aggregator import coefficient_row
from .settings import CalibrationSettings, load_settings
from .store import SOURCE_BACKFILL, SOURCE_SAMPLES, STATUS_ACTIVE, CalibrationStore, CoefficientRow, now_us

logger = logging.getLogger(__name__)


@dataclass
class BackfillReport:
    sessions_seen: int = 0
    sessions_used: int = 0
    skipped: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    ratios: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    first_call_us: int | None = None
    last_call_us: int | None = None

    def skip(self, reason: str) -> None:
        self.skipped[reason] += 1


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _walk_call_ledgers(value: Any) -> Iterator[dict]:
    if isinstance(value, dict):
        calls = value.get("token_usage_calls")
        if isinstance(calls, list):
            for call in calls:
                if isinstance(call, dict):
                    yield call
        for child in value.values():
            if isinstance(child, (dict, list)):
                yield from _walk_call_ledgers(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_call_ledgers(child)


def task_call_index(workflows_dir: Path) -> dict[str, list[dict]]:
    """session_id -> call rows found in any Workflow Task file."""
    index: dict[str, dict[str, dict]] = defaultdict(dict)
    for path in sorted(workflows_dir.glob("*/tasks/*.json")):
        data = _read_json(path)
        if data is None:
            continue
        for call in _walk_call_ledgers(data.get("node_states") or {}):
            session_id = call.get("session_id")
            call_id = call.get("call_id")
            if isinstance(session_id, str) and session_id and isinstance(call_id, str):
                index[session_id][call_id] = call
    return {session_id: list(calls.values()) for session_id, calls in index.items()}


def _timestamp_us(value: Any) -> int | None:
    from src.storage_retention.units import parse_timestamp

    parsed = parse_timestamp(value)
    if parsed is None:
        return None
    return int(parsed.timestamp() * 1_000_000)


def single_call_input(session: dict) -> list[dict] | None:
    """The saved request of a one-call session: its context up to the final reply."""
    from src.agent.input_receipt import unaccepted_input
    from src.agent.message_context import compose_user_model_content

    context = session.get("context")
    raw = context.get("messages") if isinstance(context, dict) else None
    if not isinstance(raw, list) or not raw:
        return None
    entries = [entry for entry in raw if isinstance(entry, dict) and not unaccepted_input(entry)]
    last_reply = max(
        (index for index, entry in enumerate(entries) if entry.get("role") == "assistant"),
        default=None,
    )
    if last_reply is None:
        return None
    request = entries[:last_reply]
    if any(entry.get("role") in {"assistant", "tool"} for entry in request):
        # A tool round or earlier reply means more than one call fed this context.
        return None
    messages: list[dict] = []
    system_prompt = session.get("system_prompt")
    if not any(entry.get("role") == "system" for entry in request) and isinstance(system_prompt, str):
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
    for entry in request:
        role = entry.get("role")
        content = entry.get("content", "")
        if role == "user":
            content = compose_user_model_content(
                content if isinstance(content, str) else json.dumps(content, ensure_ascii=False),
                injection_meta=entry.get("injection_meta"),
            )
        message = {"role": role, "content": content}
        if entry.get("name"):
            message["name"] = entry["name"]
        messages.append(message)
    return messages or None


def _provider_input(call: dict) -> int | None:
    if call.get("usage_status") not in (None, "complete"):
        return None
    value = call.get("prompt_tokens")
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def collect(data_dir: Path, settings: CalibrationSettings) -> BackfillReport:
    from src.core.token_count import count_messages

    report = BackfillReport()
    tasks = task_call_index(data_dir / "workflows")
    for path in sorted((data_dir / "sessions").glob("*.json")):
        session = _read_json(path)
        if session is None:
            report.skip("unreadable")
            continue
        report.sessions_seen += 1
        session_id = str(session.get("session_id") or path.stem)
        calls = [call for call in session.get("token_usage_calls") or [] if isinstance(call, dict)]
        if not calls:
            calls = tasks.get(session_id, [])
        if len(calls) != 1:
            report.skip("not_single_call")
            continue
        call = calls[0]
        provider_input = _provider_input(call)
        if provider_input is None:
            report.skip("no_provider_input")
            continue
        model = call.get("model_id") or session.get("model_id")
        if not isinstance(model, str) or ":" not in model:
            report.skip("no_model")
            continue
        messages = single_call_input(session)
        if messages is None:
            report.skip("no_request_context")
            continue
        local = count_messages(messages)
        if local < settings.min_local_tokens:
            report.skip("below_min_tokens")
            continue
        ratio = provider_input / local
        if not settings.in_range(ratio):
            report.skip("ratio_out_of_range")
            continue
        report.sessions_used += 1
        report.ratios[model].append(ratio)
        stamp = _timestamp_us(call.get("completed_at") or call.get("timestamp"))
        if stamp is not None:
            report.first_call_us = stamp if report.first_call_us is None else min(report.first_call_us, stamp)
            report.last_call_us = stamp if report.last_call_us is None else max(report.last_call_us, stamp)
    return report


def build_rows(report: BackfillReport, settings: CalibrationSettings) -> list[CoefficientRow]:
    computed = now_us()
    start = report.first_call_us or computed
    end = report.last_call_us or computed
    return [
        coefficient_row(
            model, ratios, settings,
            window_start_us=start, window_end_us=end, computed_at_us=computed,
            source=SOURCE_BACKFILL,
        )
        for model, ratios in sorted(report.ratios.items())
    ]


def write_rows(store: CalibrationStore, rows: list[CoefficientRow]) -> list[CoefficientRow]:
    existing = {row.model: row for row in store.list_coefficients()}
    written = []
    for row in rows:
        previous = existing.get(row.model)
        if previous is not None and previous.source == SOURCE_SAMPLES and previous.status == STATUS_ACTIVE:
            continue
        store.upsert_coefficient(row)
        written.append(row)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="Core data directory (default: the configured DATA_DIR)")
    parser.add_argument("--dry-run", action="store_true", help="print the result, write nothing")
    arguments = parser.parse_args(argv)

    import src.config as config

    data_dir = (arguments.data_dir or Path(config.DATA_DIR)).expanduser().resolve()
    settings = load_settings()
    report = collect(data_dir, settings)
    rows = build_rows(report, settings)
    written: list[CoefficientRow] = []
    if not arguments.dry_run:
        from .service import build_default_store

        store = build_default_store()
        if store is None:
            print("token calibration storage is unavailable", file=sys.stderr)
            return 1
        written = write_rows(store, rows)
    print(json.dumps({
        "data_dir": str(data_dir),
        "dry_run": arguments.dry_run,
        "sessions_seen": report.sessions_seen,
        "sessions_used": report.sessions_used,
        "skipped": dict(sorted(report.skipped.items())),
        "rows": [row.to_dict() for row in rows],
        "written": [row.model for row in written],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
