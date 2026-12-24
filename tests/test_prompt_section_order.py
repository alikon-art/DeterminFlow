"""D-11：空 order 和非法 order 不得让共享提示词 sections 的 sorted 抛错。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.prompts.compressor_prompts import build_compressor_prompt
from src.prompts.manager import PromptManager
from src.prompts.orchestrator import PromptOrchestrator
from src.prompts.sections import SectionOrderError, dump_sections
from src.prompts.sub_agent_prompts import build_sub_agent_sections
from src.web.api_routes import router

ILLEGAL_ORDERS = ["2", [1], {"n": 1}, 1.5, True, ("tuple",)]


def _section(name: str, content: str, order: object | None = 0, *, include_order: bool = True) -> dict:
    item = {"name": name, "content": content, "enabled": True}
    if include_order:
        item["order"] = order
    return item


def _agents(
    main: list[dict] | None = None,
    subagent: list[dict] | None = None,
    compressor: list[dict] | None = None,
) -> dict:
    return {
        "main": {"description": "main", "sections": main if main is not None else [
            _section("intro", "INTRO", 0),
            _section("body", "BODY", 1),
        ]},
        "subagent": {"description": "subagent", "sections": subagent if subagent is not None else [
            _section("sub", "SUB", 0),
        ]},
        "compressor": {"description": "compressor", "sections": compressor if compressor is not None else [
            _section("cmp", "CMP", 0),
        ]},
    }


def _write_config(path: Path, agents: dict) -> None:
    path.write_text(json.dumps({"agents": agents}, ensure_ascii=False, indent=2), encoding="utf-8")


def _open_manager(tmp_path: Path, agents: dict | None = None, store=None) -> tuple[PromptManager, Path]:
    config_path = tmp_path / "prompts_config.json"
    _write_config(config_path, agents or _agents())
    manager = PromptManager(
        config_file=config_path,
        cache_file=tmp_path / "system_prompt.json",
        history_file=tmp_path / "prompt_history.json",
        config_store=store,
    )
    return manager, config_path


def _stored(path: Path, agent_type: str = "main") -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["agents"][agent_type]["sections"]


def _names(manager: PromptManager, agent_type: str = "main") -> list[str]:
    return [section["name"] for section in manager.get_sections(agent_type)]


def _client(manager: PromptManager) -> TestClient:
    app = FastAPI()
    app.state.prompt_manager = manager
    app.include_router(router)
    return TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))


class _Store:
    def assert_writable(self, section, item_id, fields=(), *, operation="update"):
        """This fixture contains only Core-owned prompt templates."""

    def __init__(self, data: dict):
        self.data = data
        self.saves = 0

    def load(self) -> dict:
        return self.data

    def save(self, config: dict) -> None:
        self.saves += 1
        self.data = config


def test_legacy_none_sorts_with_integers_and_stays_on_disk(tmp_path: Path) -> None:
    main = [
        _section("late", "LATE", 5),
        _section("blank", "BLANK", None),
        _section("zero", "ZERO", 0),
        _section("mid", "MID", 2),
    ]
    manager, path = _open_manager(tmp_path, _agents(main=main))
    before = path.read_bytes()

    sections = manager.get_sections()

    assert [section["name"] for section in sections] == ["blank", "zero", "mid", "late"]
    assert [section["order"] for section in sections] == [0, 0, 2, 5]
    assert path.read_bytes() == before
    assert _stored(path)[1]["order"] is None
    cache = json.loads((tmp_path / "system_prompt.json").read_text(encoding="utf-8"))
    assert cache["prompt"] == "BLANK\n\nZERO\n\nMID\n\nLATE"


def test_legacy_string_and_container_sort_as_default_without_rewrite(tmp_path: Path) -> None:
    main = [
        _section("text", "TEXT", "9"),
        _section("box", "BOX", ["x"]),
        _section("num", "NUM", 1),
    ]
    manager, path = _open_manager(tmp_path, _agents(main=main))
    before = path.read_bytes()

    sections = manager.get_sections()

    assert [section["name"] for section in sections] == ["text", "box", "num"]
    assert [section["order"] for section in sections] == [0, 0, 1]
    assert path.read_bytes() == before
    assert _stored(path)[0]["order"] == "9"
    assert _stored(path)[1]["order"] == ["x"]


def test_dump_sections_reads_legacy_none_without_error() -> None:
    rows = dump_sections([
        _section("late", "LATE", 5),
        _section("blank", "BLANK", None),
        _section("no-key", "NOKEY", include_order=False),
        _section("mid", "MID", 2),
    ])

    assert [row["name"] for row in rows] == ["blank", "no-key", "mid", "late"]
    assert all(isinstance(row["order"], int) for row in rows)
    assert rows[0]["order"] == 0
    assert rows[1]["order"] == 1


def test_shared_readers_tolerate_legacy_orders(tmp_path: Path) -> None:
    manager, path = _open_manager(tmp_path, _agents(
        main=[
            _section("late", "LATE", 5),
            _section("blank", "BLANK", None),
            _section("zero", "ZERO", 0),
            _section("mid", "MID", 2),
        ],
        subagent=[
            _section("s-late", "SLATE", 4),
            _section("s-box", "SBOX", {"bad": True}),
        ],
        compressor=[
            _section("c-late", "CLATE", 3),
            _section("c-blank", "CBLANK", None),
        ],
    ))
    before = path.read_bytes()

    assembled = PromptOrchestrator(manager)._assemble_default_sections()
    sub_sections = build_sub_agent_sections(manager.get_sections("subagent"))
    compressor_prompt = build_compressor_prompt(manager.get_sections("compressor"))

    assert assembled == "BLANK\n\nZERO\n\nMID\n\nLATE"
    assert [section.name for section in sub_sections] == ["s-box", "s-late"]
    assert compressor_prompt == "CBLANK\n\nCLATE"
    assert path.read_bytes() == before


def test_read_does_not_mutate_shared_store(tmp_path: Path) -> None:
    agents = _agents(main=[_section("blank", "BLANK", None), _section("num", "NUM", 2)])
    store = _Store({"agents": agents})
    manager, _path = _open_manager(tmp_path, agents, store=store)

    manager.get_sections()

    assert store.saves == 0
    assert store.data["agents"]["main"]["sections"][0]["order"] is None


@pytest.mark.parametrize("order", [None])
def test_add_empty_order_uses_current_length(tmp_path: Path, order: object) -> None:
    manager, path = _open_manager(tmp_path)
    payload = {"name": "tail", "content": "TAIL"}
    if order is None:
        payload["order"] = None

    assert manager.add_section(payload) is True

    stored = _stored(path)
    assert [section["name"] for section in stored] == ["intro", "body", "tail"]
    assert stored[2]["order"] == 2
    assert _names(manager) == ["intro", "body", "tail"]


def test_add_omitted_order_uses_current_length(tmp_path: Path) -> None:
    manager, path = _open_manager(tmp_path)

    assert manager.add_section({"name": "tail", "content": "TAIL"}) is True

    assert _stored(path)[2]["order"] == 2


def test_add_keeps_legal_integers(tmp_path: Path) -> None:
    manager, path = _open_manager(tmp_path, _agents(main=[_section("one", "ONE", 1)]))

    assert manager.add_section({"name": "zero", "content": "ZERO", "order": 0}) is True
    assert manager.add_section({"name": "neg", "content": "NEG", "order": -3}) is True

    assert [section["order"] for section in _stored(path)] == [1, 0, -3]
    assert _names(manager) == ["neg", "zero", "one"]


@pytest.mark.parametrize("order", ILLEGAL_ORDERS)
def test_add_rejects_illegal_order_without_appending(tmp_path: Path, order: object) -> None:
    manager, path = _open_manager(tmp_path)
    before = path.read_bytes()
    history_before = (tmp_path / "prompt_history.json").read_bytes()
    payload = {"name": "extra", "content": "EXTRA", "order": order}

    with pytest.raises(SectionOrderError, match="order 必须是整数"):
        manager.add_section(payload)

    assert payload["order"] == order
    assert path.read_bytes() == before
    assert (tmp_path / "prompt_history.json").read_bytes() == history_before
    assert _names(manager) == ["intro", "body"]


def test_update_empty_order_keeps_existing_value(tmp_path: Path) -> None:
    manager, path = _open_manager(tmp_path)

    assert manager.update_section("body", {"content": "NEW", "order": None}) is True

    stored = _stored(path)
    assert stored[1]["content"] == "NEW"
    assert stored[1]["order"] == 1


def test_update_omitted_order_keeps_existing_value(tmp_path: Path) -> None:
    manager, path = _open_manager(tmp_path)

    assert manager.update_section("body", {"content": "NEW"}) is True

    assert _stored(path)[1]["order"] == 1
    assert _stored(path)[1]["content"] == "NEW"


def test_update_keeps_legal_integer(tmp_path: Path) -> None:
    manager, path = _open_manager(tmp_path)

    assert manager.update_section("intro", {"order": 8}) is True

    assert _stored(path)[0]["order"] == 8
    assert _names(manager) == ["body", "intro"]


def test_update_missing_section_empty_order_uses_length(tmp_path: Path) -> None:
    manager, path = _open_manager(tmp_path)

    assert manager.update_section("created", {"content": "CREATED", "order": None}) is True

    created = _stored(path)[2]
    assert created["name"] == "created"
    assert created["order"] == 2


@pytest.mark.parametrize("order", ["", False])
def test_update_rejects_illegal_order_without_partial_write(tmp_path: Path, order: object) -> None:
    manager, path = _open_manager(tmp_path)
    before = path.read_bytes()
    history_before = (tmp_path / "prompt_history.json").read_bytes()
    cache_before = (tmp_path / "system_prompt.json").read_bytes()

    with pytest.raises(SectionOrderError, match="order 必须是整数"):
        manager.update_section("intro", {"content": "CHANGED", "order": order})

    assert path.read_bytes() == before
    assert (tmp_path / "prompt_history.json").read_bytes() == history_before
    assert (tmp_path / "system_prompt.json").read_bytes() == cache_before
    assert _stored(path)[0]["content"] == "INTRO"


def test_update_missing_section_illegal_order_does_not_create(tmp_path: Path) -> None:
    manager, path = _open_manager(tmp_path)
    before = path.read_bytes()

    with pytest.raises(SectionOrderError):
        manager.update_section("created", {"content": "CREATED", "order": "bad"})

    assert path.read_bytes() == before
    assert [section["name"] for section in _stored(path)] == ["intro", "body"]


def test_bulk_empty_order_is_stored_as_sort_default(tmp_path: Path) -> None:
    manager, path = _open_manager(tmp_path)

    assert manager.update_sections([
        {"name": "a", "content": "A", "order": None},
        {"name": "b", "content": "B", "order": 4},
        {"name": "c", "content": "C"},
    ]) is True

    stored = _stored(path)
    assert stored[0]["order"] == 0
    assert stored[1]["order"] == 4
    assert "order" not in stored[2]
    assert _names(manager) == ["a", "c", "b"]


def test_bulk_keeps_legal_integers(tmp_path: Path) -> None:
    manager, _path = _open_manager(tmp_path)

    assert manager.update_sections([
        {"name": "a", "content": "A", "order": 10},
        {"name": "b", "content": "B", "order": -1},
        {"name": "c", "content": "C", "order": 0},
    ]) is True

    assert _names(manager) == ["b", "c", "a"]


@pytest.mark.parametrize("order", [" 3", [1]])
def test_bulk_rejects_whole_payload_before_write(tmp_path: Path, order: object) -> None:
    manager, path = _open_manager(tmp_path)
    before = path.read_bytes()
    history_before = (tmp_path / "prompt_history.json").read_bytes()
    cache_before = (tmp_path / "system_prompt.json").read_bytes()
    payload = [
        {"name": "intro", "content": "CHANGED", "order": None},
        {"name": "body", "content": "BODY", "order": order},
    ]

    with pytest.raises(SectionOrderError, match="order 必须是整数"):
        manager.update_sections(payload)

    assert payload[0]["order"] is None
    assert payload[0]["content"] == "CHANGED"
    assert path.read_bytes() == before
    assert (tmp_path / "prompt_history.json").read_bytes() == history_before
    assert (tmp_path / "system_prompt.json").read_bytes() == cache_before


def test_failed_write_does_not_change_other_session_read(tmp_path: Path) -> None:
    manager, path = _open_manager(tmp_path)
    other = PromptManager(
        config_file=path,
        cache_file=tmp_path / "system_prompt.json",
        history_file=tmp_path / "prompt_history.json",
    )
    before = path.read_bytes()

    with pytest.raises(SectionOrderError):
        manager.update_sections([
            {"name": "intro", "content": "CHANGED", "order": 3},
            {"name": "bad", "content": "BAD", "order": {"n": 1}},
        ])

    assert path.read_bytes() == before
    assert _names(other) == ["intro", "body"]
    fresh = PromptManager(
        config_file=path,
        cache_file=tmp_path / "other-cache.json",
        history_file=tmp_path / "other-history.json",
    )
    assert _names(fresh) == ["intro", "body"]
    assert [section["order"] for section in fresh.get_sections()] == [0, 1]


def test_failed_subagent_write_leaves_main_readable(tmp_path: Path) -> None:
    manager, path = _open_manager(tmp_path)
    before_main = json.dumps(_stored(path, "main"), ensure_ascii=False)
    before_sub = json.dumps(_stored(path, "subagent"), ensure_ascii=False)

    with pytest.raises(SectionOrderError):
        manager.update_sections(
            [{"name": "sub", "content": "CHANGED", "order": "no"}],
            agent_type="subagent",
        )

    assert json.dumps(_stored(path, "main"), ensure_ascii=False) == before_main
    assert json.dumps(_stored(path, "subagent"), ensure_ascii=False) == before_sub
    assert _names(manager, "main") == ["intro", "body"]
    assert _names(manager, "subagent") == ["sub"]


def test_failed_store_save_is_not_called(tmp_path: Path) -> None:
    agents = _agents()
    store = _Store({"agents": agents})
    manager, _path = _open_manager(tmp_path, agents, store=store)
    assert store.saves == 0

    with pytest.raises(SectionOrderError):
        manager.add_section({"name": "extra", "content": "EXTRA", "order": [1]})

    assert store.saves == 0
    assert [section["name"] for section in store.data["agents"]["main"]["sections"]] == ["intro", "body"]


def test_http_get_legacy_mix_returns_sorted_integers(tmp_path: Path) -> None:
    main = [
        _section("late", "LATE", 5),
        _section("blank", "BLANK", None),
        _section("zero", "ZERO", 0),
        _section("mid", "MID", 2),
    ]
    manager, path = _open_manager(tmp_path, _agents(main=main))
    before = path.read_bytes()

    with _client(manager) as client:
        plain = client.get("/api/prompt-sections")
        detailed = client.get("/api/prompt-sections", params={"include_content": "true"})

    assert plain.status_code == 200
    assert [section["name"] for section in plain.json()["sections"]] == ["blank", "zero", "mid", "late"]
    assert detailed.status_code == 200
    assert [section["order"] for section in detailed.json()["sections"]] == [0, 0, 2, 5]
    assert path.read_bytes() == before


def test_http_create_omitted_and_null_order_use_length(tmp_path: Path) -> None:
    manager, path = _open_manager(tmp_path)

    with _client(manager) as client:
        omitted = client.post("/api/prompt-sections", json={"name": "third", "content": "THIRD"})
        explicit_null = client.post(
            "/api/prompt-sections",
            json={"name": "fourth", "content": "FOURTH", "order": None},
        )
        zero = client.post("/api/prompt-sections", json={"name": "pinned", "content": "PIN", "order": 0})

    assert omitted.status_code == 200
    assert explicit_null.status_code == 200
    assert zero.status_code == 200
    stored = {section["name"]: section["order"] for section in _stored(path)}
    assert stored["third"] == 2
    assert stored["fourth"] == 3
    assert stored["pinned"] == 0


@pytest.mark.parametrize("order", ["2", True])
def test_http_create_rejects_illegal_order(tmp_path: Path, order: object) -> None:
    manager, path = _open_manager(tmp_path)
    before = path.read_bytes()

    with _client(manager) as client:
        response = client.post(
            "/api/prompt-sections",
            json={"name": "extra", "content": "EXTRA", "order": order},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "order 必须是整数"
    assert path.read_bytes() == before


def test_http_update_null_keeps_order_and_illegal_does_not_partial_write(tmp_path: Path) -> None:
    manager, path = _open_manager(tmp_path)

    with _client(manager) as client:
        kept = client.put(
            "/api/prompt-sections/body",
            json={"content": "NEW", "order": None},
        )
        rejected = client.put(
            "/api/prompt-sections/intro",
            json={"content": "CHANGED", "order": "bad"},
        )

    assert kept.status_code == 200
    assert _stored(path)[1]["content"] == "NEW"
    assert _stored(path)[1]["order"] == 1
    assert rejected.status_code == 400
    assert _stored(path)[0]["content"] == "INTRO"
    assert _stored(path)[0]["order"] == 0


@pytest.mark.parametrize("order", [1.5, {"n": 1}])
def test_http_bulk_rejects_then_other_reader_still_sorts(tmp_path: Path, order: object) -> None:
    manager, path = _open_manager(tmp_path)
    before = path.read_bytes()
    other = PromptManager(
        config_file=path,
        cache_file=tmp_path / "reader-cache.json",
        history_file=tmp_path / "reader-history.json",
    )

    with _client(manager) as client:
        response = client.put(
            "/api/prompt-sections",
            json={"sections": [
                {"name": "intro", "content": "CHANGED", "order": 1},
                {"name": "body", "content": "BODY", "order": order},
            ]},
        )
        follow = client.get("/api/prompt-sections", params={"include_content": "true"})

    assert response.status_code == 400
    assert response.json()["detail"] == "order 必须是整数"
    assert path.read_bytes() == before
    assert follow.status_code == 200
    assert [section["name"] for section in follow.json()["sections"]] == ["intro", "body"]
    assert _names(other) == ["intro", "body"]


def test_http_bulk_null_order_is_stored_as_zero(tmp_path: Path) -> None:
    manager, path = _open_manager(tmp_path)

    with _client(manager) as client:
        response = client.put(
            "/api/prompt-sections",
            json={"sections": [
                {"name": "a", "content": "A", "order": None},
                {"name": "b", "content": "B", "order": 4},
            ]},
        )
        follow = client.get("/api/prompt-sections", params={"include_content": "true"})

    assert response.status_code == 200
    assert [section["order"] for section in _stored(path)] == [0, 4]
    assert follow.status_code == 200
    assert [section["name"] for section in follow.json()["sections"]] == ["a", "b"]
