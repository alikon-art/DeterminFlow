"""会话间消息并入当前回合与留存送达。用例名里的 aNN 对应方案附录 A 的编号。"""
from __future__ import annotations

import asyncio
import json

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool

from src.agent import checkpoint_turns
from src.agent.checkpoint_storage import CheckpointUnavailableError
from src.agent.session import AgentSession
from src.agent.session_follow_ups import follow_ups_available
from src.agent.session_held import held_entry
from src.agent.session_merge import merge_available
from src.agent.session_turn_notice import handoff_targets
from src.core.model_step_retry import ModelStepRetryPolicy, override_model_retry_runtime
from src.core.turn_inputs import is_steer_entry
from src.tools.communication_tools import create_send_message_tool
from tests._agent_tools_p3_uc_support import AIMessage, eventually, uc_env
from tests.test_agent_tools_p3_uc_restart import _attach_cli
from tests.test_agent_tools_p3_uc_stop import BACKENDS, run
from tests.test_agent_tools_p3_uf import _settle, _spy_routes
from tests.test_session_checkpoint import no_op
from tests.test_session_follow_ups import before_model_request, load_marked, send

pytestmark = pytest.mark.storage


def step_call(*ids):
    return AIMessage(content="", tool_calls=[{"id": item, "name": "step", "args": {}} for item in ids])


def gated_step():
    """第一次执行卡住，之后直接返回。"""
    entered, gate = asyncio.Event(), asyncio.Event()

    async def step() -> str:
        """执行一步。"""
        entered.set()
        await gate.wait()
        return "step done"

    tool = StructuredTool.from_function(coroutine=step, name="step", description="执行一步")
    return tool, entered, gate


def family(env, *responses, tools=()):
    manager = env.manager()
    parent = env.session(manager, "parent01", custom_title="总控")
    model = type(env.model)(responses=[*responses, AIMessage(content="完成")])
    sub = env.session(
        manager, "sub00001", session_type="sub", parent_id="parent01", agent_type="subagent",
        model=model, tools=tools, start=True, status="completed",
    )
    return manager, parent, sub, model


def main_target(env, *responses, tools=()):
    """能接收用户追加的主会话，由子代理给它发消息。"""
    manager = env.manager()
    model = type(env.model)(responses=[*responses, AIMessage(content="完成")])
    main = env.session(manager, "main0001", model=model, tools=tools, start=True, custom_title="总控")
    env.session(manager, "sub00001", session_type="sub", parent_id="main0001", custom_title="甲")
    return manager, main, model


def bodies(messages):
    """模型看到的用户消息正文，去掉标头。"""
    return [str(item.content).split("非用户输入]\n\n")[-1] for item in messages if isinstance(item, HumanMessage)]


def user_rows(session):
    return [str(row["content"]).split("非用户输入]\n\n")[-1] for row in session.record if row.get("type") == "user"]


async def wait(event):
    await asyncio.wait_for(event.wait(), 5)


async def finish(task):
    return await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10)


async def user_turn_with_waiting(manager, session, texts, *, sender="sub00001", callback=None):
    """用户轮次排在锁上，会话间消息排在它后面：第一条在消费者手里，其余在收件箱。"""
    await session._invoke_lock.acquire()
    task = asyncio.create_task(session.send_message("用户问", callback))
    await eventually(lambda: session._invoke_waiters == 1)
    for text in texts:
        assert (await manager.route_message(sender, session.session_id, text))["success"]
    await eventually(lambda: session._inbox_waiting_message is not None)
    session._invoke_lock.release()
    return task


async def resume_if_pending(session):
    """检查点模式下失败的一轮要由用户显式恢复，之前收件箱不动。"""
    if session._inbox_block_reason() == "checkpoint_pending":
        await session.resume_checkpoint()


def clean(session):
    return (session.merged_taken == [] and session.follow_ups == [] and session.follow_ups_taken == []
            and session.follow_ups_paused is False)


@BACKENDS
def test_a01_message_during_tools_joins_after_the_whole_batch(monkeypatch, tmp_path, backend):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            tool, entered, gate = gated_step()
            manager, _, sub, model = family(env, step_call("a", "b"), tools=[tool])
            events = []

            async def capture(event):
                events.append(event)

            sub._default_event_callback = capture
            monkeypatch.setattr(manager, "_make_sub_auto_callback", lambda *_a, **_k: capture, raising=False)
            assert (await manager.route_message("parent01", "sub00001", "开工"))["delivery"] == "started"
            await wait(entered)
            assert (await manager.route_message("parent01", "sub00001", "补充"))["delivery"] == "merged"
            gate.set()
            await _settle(sub)
            assert model.position == 2
            tail = model.received_messages[1][-3:]
            assert isinstance(tail[0], ToolMessage) and isinstance(tail[1], ToolMessage)
            assert tail[2].content == "[来自父会话「总控」(parent01) 的消息 · 非用户输入]\n\n补充"
            [entry] = [row for row in sub.record if is_steer_entry(row)]
            assert entry["source"] == "agent:parent01" and entry["agent_source"]["title"] == "总控"
            assert entry["id"] == tail[2].id and clean(sub)
            rows = [row["type"] for row in AgentSession.load("sub00001").record]
            assert rows.count("user") == 2 and rows[-1] == "assistant"
            delivered = [event for event in events if event["type"] == "steer_delivered"]
            assert all(event["follow_up_id"] is None for event in delivered)
    run(scenario)


@BACKENDS
def test_a02_waiting_message_joins_a_user_turn_once(monkeypatch, tmp_path, backend):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            manager, _, sub, model = family(env)
            task = await user_turn_with_waiting(manager, sub, ["甲"], sender="parent01")
            assert await finish(task) == ["完成"]
            await _settle(sub)
            assert model.position == 1 and bodies(model.received_messages[0]) == ["用户问", "甲"]
            assert user_rows(sub) == ["用户问", "甲"] and clean(sub)
            assert sub.inbox.empty() and sub.inbox._unfinished_tasks == 0
    run(scenario)


@BACKENDS
def test_a02_message_joins_the_first_turn_of_a_new_sub(monkeypatch, tmp_path, backend):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            entered, gate = asyncio.Event(), asyncio.Event()

            async def hold_first():
                entered.set()
                await gate.wait()

            manager = env.manager()
            env.session(manager, "parent01", custom_title="总控")
            # 图里没有 step 工具，工具节点返回错误结果，随后再调用一次模型。
            env.model = type(env.model)(responses=[step_call("a"), AIMessage(content="完成")])
            before_model_request(monkeypatch, hold_first)
            sub_id = (await manager.create_sub_session("整理接口", parent_id="parent01"))["session_id"]
            await wait(entered)
            sub = manager.sessions[sub_id]
            assert (await manager.route_message("parent01", sub_id, "补充"))["delivery"] == "merged"
            gate.set()
            await eventually(lambda: not sub.invocation_active and sub.status == "completed")
            await _settle(sub)
            assert env.model.position == 2
            assert bodies(env.model.received_messages[1]) == ["整理接口", "补充"] and clean(sub)
    run(scenario)


@BACKENDS
def test_a03_message_after_the_last_model_call_starts_the_next_turn(monkeypatch, tmp_path, backend):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            env.manager()
            model = env.gated()
            manager, _, sub, _ = family(env)
            sub.setup_graph(model, [])
            await manager.route_message("parent01", "sub00001", "开工")
            await wait(model.control.entered)
            await manager.route_message("parent01", "sub00001", "晚到")
            model.control.gate.set()
            await _settle(sub)
            assert [bodies(call) for call in model.received_messages] == [["开工"], ["开工", "晚到"]]
            assert [row for row in sub.record if is_steer_entry(row)] == [] and clean(sub)
    run(scenario)


@BACKENDS
@pytest.mark.parametrize("failure", ["error", "abort", "invalid"])
def test_a04_unsettled_messages_return_once_without_pausing_the_user_queue(monkeypatch, tmp_path, backend, failure):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            manager, main, model = main_target(env)
            calls = 0
            taken_at_failure = []

            async def fail_first():
                nonlocal calls
                calls += 1
                if calls > 1:
                    return
                taken_at_failure.extend(item["content"] for item in main.merged_taken)
                if failure == "abort":
                    await main.abort()
                elif failure == "invalid":
                    raise ValueError("invalid model output")
                else:
                    raise RuntimeError("synthetic model failure")

            before_model_request(monkeypatch, fail_first)
            with override_model_retry_runtime(policy=ModelStepRetryPolicy(budget_seconds=0)):
                task = await user_turn_with_waiting(manager, main, ["甲"])
                await finish(task)
                await resume_if_pending(main)
                await eventually(lambda: main.get_last_assistant_message() == "完成")
                await _settle(main)
            assert len(taken_at_failure) == 1
            assert bodies(model.received_messages[-1]).count("甲") == 1
            assert user_rows(main).count("甲") == 1
            # 检查点模式下恢复的还是原来那一轮，退回的消息在恢复时再次并入；其他情况自成下一轮。
            resumed = backend == "sqlite" and failure != "abort"
            assert len([row for row in main.record if is_steer_entry(row)]) == int(resumed)
            assert clean(main) and main.held_messages == []
    run(scenario)


@BACKENDS
def test_a05_failure_after_settlement_keeps_source_and_retry_does_not_duplicate(monkeypatch, tmp_path, backend):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            tool, entered, gate = gated_step()
            manager, main, model = main_target(env, step_call("a"), step_call("b"), tools=[tool])
            calls = 0

            async def fail_third():
                nonlocal calls
                calls += 1
                if calls == 3:
                    assert main.merged_taken == []
                    raise RuntimeError("synthetic model failure")

            before_model_request(monkeypatch, fail_third)
            with override_model_retry_runtime(policy=ModelStepRetryPolicy(budget_seconds=0)):
                task = asyncio.create_task(main.send_message("用户问"))
                await wait(entered)
                assert (await manager.route_message("sub00001", "main0001", "甲"))["delivery"] == "merged"
                gate.set()
                await finish(task)
            assert main.inbox.empty() and main.held_messages == [] and clean(main)
            if backend == "sqlite":
                assert user_rows(main) == ["用户问", "甲"]
                [entry] = [row for row in main.record if is_steer_entry(row)]
                assert entry["source"] == "agent:sub00001"
            else:
                # 没有检查点时整轮撤回，已落定的消息随失败轮次保存，与用户追加一致。
                [steer] = main.failed_turn["steers"]
                assert steer["source"] == "agent:sub00001" and steer["agent_source"]["kind"] == "message"
                loaded = AgentSession.from_dict(json.loads(json.dumps(main.to_dict())))
                assert loaded.failed_turn["steers"] == main.failed_turn["steers"]
    run(scenario)


def test_a05_retry_restores_agent_message_with_its_source(monkeypatch, tmp_path):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, "off") as env:
            _, main, model = main_target(env)
            source = {"session_id": "sub00001", "relation": "子代理", "title": "甲", "kind": "message"}
            main._failed_steer_follow_up_ids = {}
            main.failed_turn = {
                "failure_id": "failure-1", "retryable": True, "retry_block_reason": None,
                "message_id": "msg_00001", "content": "用户问", "attachments": [], "source": "human",
                "source_name": "", "retry_attempt_count": 1, "error": {"message": "x", "code": "session_failed"},
                "steers": [{"message_id": "msg_00002", "content": "甲", "attachments": [],
                            "source": "agent:sub00001", "name": "agent_sub00001", "agent_source": source}],
            }
            main.last_error = {"message": "x", "code": "session_failed"}
            main.status = "error"
            await main.retry_failed_turn("failure-1")
            assert bodies(model.received_messages[0]) == ["用户问", "甲"]
            [entry] = [row for row in main.record if is_steer_entry(row)]
            assert entry["id"] == "msg_00002" and entry["source"] == "agent:sub00001"
            assert entry["agent_source"] == source and clean(main)
    run(scenario)


@BACKENDS
def test_a06_user_appends_and_agent_messages_keep_arrival_order(monkeypatch, tmp_path, backend):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            tool, entered, gate = gated_step()
            manager, main, model = main_target(env, step_call("a"), tools=[tool])
            snapshots = []

            async def observe():
                snapshots.append((
                    [item["content"] for item in main.follow_ups_taken],
                    [item["content"].split("\n\n")[-1] for item in main.merged_taken],
                    [item["content"] for item in main.follow_up_snapshot()["follow_ups"]],
                ))

            before_model_request(monkeypatch, observe)
            task = asyncio.create_task(main.send_message("用户问"))
            await wait(entered)
            await send(main, "追加一", mode="steer", turn_id=main.active_turn_id)
            await manager.route_message("sub00001", "main0001", "甲")
            await send(main, "追加二", mode="steer", turn_id=main.active_turn_id)
            assert [item["content"] for item in main.follow_up_snapshot()["follow_ups"]] == ["追加一", "追加二"]
            gate.set()
            await finish(task)
            expected = ["用户问", "追加一", "甲", "追加二"]
            assert bodies(model.received_messages[1]) == expected and user_rows(main) == expected
            assert snapshots[1] == (["追加一", "追加二"], ["甲"], []) and clean(main)
            assert [row["type"] for row in main.record][-1] == "assistant"
            assert sum(row.get("content") == "完成" for row in main.record) == 1
    run(scenario)


@BACKENDS
def test_a07_five_messages_keep_order_through_a_return(monkeypatch, tmp_path, backend):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            manager, main, model = main_target(env)
            texts = ["一", "二", "三", "四", "五"]
            seen = []

            async def fail_first():
                seen.append([item["content"].split("\n\n")[-1] for item in main.merged_taken])
                if len(seen) == 1:
                    raise RuntimeError("synthetic model failure")

            before_model_request(monkeypatch, fail_first)
            with override_model_retry_runtime(policy=ModelStepRetryPolicy(budget_seconds=0)):
                await finish(await user_turn_with_waiting(manager, main, texts))
                await resume_if_pending(main)
                await _settle(main)
            assert seen[0] == texts and seen[1] == (texts if backend == "sqlite" else texts[1:])
            assert bodies(model.received_messages[-1])[-5:] == texts and user_rows(main)[-5:] == texts
            assert clean(main)
    run(scenario)


@BACKENDS
def test_a08_stopped_turn_does_not_revive_messages_or_drop_held_ones(monkeypatch, tmp_path, backend):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            manager, _, sub, model = family(env)
            sub.held_messages = [held_entry("留存", agent_source=None, kind="message", reason="turn_rolled_back")]
            entered = asyncio.Event()

            async def hold():
                entered.set()
                await asyncio.Event().wait()

            before_model_request(monkeypatch, hold)
            task = await user_turn_with_waiting(manager, sub, ["甲", "乙"], sender="parent01")
            await wait(entered)
            assert len(sub.merged_taken) == 3
            result = await manager.stop_session("sub00001", caller_session_id="parent01")
            await finish(task)
            assert result["cleared_inbox_count"] == 2
            await _settle(sub)
            assert model.position == 0 and sub.inbox.empty() and clean(sub)
            assert [item["content"] for item in sub.held_messages] == ["留存"]
            assert "甲" not in user_rows(sub) and "留存" not in user_rows(sub)
    run(scenario)


@BACKENDS
def test_a09_origin_is_told_when_its_message_joined_a_user_turn(monkeypatch, tmp_path, backend):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            tool, entered, gate = gated_step()
            manager = env.manager()
            env.session(manager, "main000R", custom_title="发起方")
            started = env.session(
                manager, "main000S", origin_session_id="main000R", origin_depth=1, tools=[tool], start=True,
                model=type(env.model)(responses=[step_call("a"), AIMessage(content="完成")]),
            )
            routes = _spy_routes(manager)
            task = asyncio.create_task(started.send_message("用户问"))
            await wait(entered)
            await manager.route_message("main000R", "main000S", "补充")
            gate.set()
            await finish(task)
            assert routes == [("main000R", "main000S", "message"), ("main000S", "main000R", "turn_end")]
    run(scenario)


def test_a10_committed_message_without_record_is_restored_once(monkeypatch, tmp_path):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, "sqlite") as env:
            manager, main, _ = main_target(env)
            # 图已提交，会话文件还停在取件那一刻。
            monkeypatch.setattr(main, "_settle_checkpoint_merged", no_op)
            monkeypatch.setattr(main, "_finish_taken_merged", no_op)
            monkeypatch.setattr(main, "_prepare_merge_turn", lambda: no_op_true())
            monkeypatch.setattr(checkpoint_turns, "acknowledge_turn_result", no_op)
            await finish(await user_turn_with_waiting(manager, main, ["甲"]))
            assert len(main.merged_taken) == 1
            main.record = [row for row in main.record if not is_steer_entry(row)]
            await main.async_save(force=True, strict=True)

            cold = load_marked("main0001")
            assert len(cold.merged_taken) == 1
            with monkeypatch.context() as outage:
                async def unavailable(*_args, **_kwargs):
                    raise CheckpointUnavailableError()
                outage.setattr("src.agent.checkpoint_native_turns.read_native_turn", unavailable)
                await cold.reconcile_merged_messages()
                assert len(cold.merged_taken) == 1 and cold._inbox_block_reason() is not None
            await cold.reconcile_merged_messages()
            await cold.reconcile_merged_messages()
            assert [row["type"] for row in cold.record] == ["user", "user", "assistant"]
            assert user_rows(cold) == ["用户问", "甲"] and clean(cold) and cold.held_messages == []
    run(scenario)


async def ready_entry(session, **_kwargs):
    return session


async def no_op_true():
    return True


@BACKENDS
def test_a10_unsettled_message_is_held_after_a_crash(monkeypatch, tmp_path, backend):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            manager, main, _ = main_target(env)
            entered, gate = asyncio.Event(), asyncio.Event()

            async def hold():
                entered.set()
                await gate.wait()

            before_model_request(monkeypatch, hold)
            task = await user_turn_with_waiting(manager, main, ["甲"])
            await wait(entered)
            cold = load_marked("main0001")
            assert len(cold.merged_taken) == 1
            await cold.reconcile_merged_messages()
            await cold.reconcile_merged_messages()
            assert [(item["content"], item["reason"]) for item in cold.held_messages] == [
                ("甲", "interrupted_by_restart"),
            ]
            assert clean(cold) and "甲" not in user_rows(cold)
            gate.set()
            await finish(task)
    run(scenario)


def bare(**fields):
    names = ("session_type", "parent_id", "runtime_scope", "workflow_id")
    session = AgentSession(session_id="kind0001", **{key: fields.pop(key) for key in names if key in fields})
    for key, value in fields.items():
        setattr(session, key, value)
    return session


@pytest.mark.parametrize("fields", [
    {"session_type": "sub"},
    {"session_type": "main", "runtime_kind": "cli_claude"},
    {"session_type": "sub", "parent_id": "p", "runtime_scope": "workflow"},
    {"session_type": "sub", "parent_id": "p", "workflow_id": "w"},
])
def test_a11_other_sessions_are_not_mergeable(fields):
    session = bare(**fields)
    assert not merge_available(session)
    if fields != {"session_type": "sub"}:
        session._begin_follow_up_turn()
        assert not session.merge_turn_open


def test_a11_cron_is_not_mergeable_and_native_interactive_sessions_are(monkeypatch):
    main, sub = bare(session_type="main"), bare(session_type="sub", parent_id="parent01")
    assert merge_available(main) and merge_available(sub)
    assert follow_ups_available(main) and not follow_ups_available(sub)
    monkeypatch.setattr("src.agent.session_checkpoint.checkpoint_kind", lambda _session: "cron")
    assert not merge_available(main)


def test_a11_sub_rejects_user_appends_during_a_turn(monkeypatch, tmp_path):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, "off") as env:
            tool, entered, gate = gated_step()
            manager, _, sub, _ = family(env, step_call("a"), tools=[tool])
            await manager.route_message("parent01", "sub00001", "开工")
            await wait(entered)
            result = await send(sub, "追加", mode="steer", turn_id=sub.active_turn_id)
            assert result["outcome"] not in {"steer", "queue", "started"} and sub.follow_ups == []
            gate.set()
            await _settle(sub)
            assert sub.active_turn_id is None
    run(scenario)


def cli_main(env, manager, run_turn):
    env.monkeypatch.setattr("src.session_runtime.activation.prepare_turn_entry", ready_entry)
    session = AgentSession(session_id="climain1", session_type="main")
    _attach_cli(env, manager, session, run_turn)
    session.start_consumer()
    return session


def test_a11_cli_session_always_queues(monkeypatch, tmp_path):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, "off") as env:
            manager = env.manager()
            entered, gate, turns = asyncio.Event(), asyncio.Event(), []

            async def run_turn(content):
                turns.append(content.split("\n\n")[-1])
                entered.set()
                await gate.wait()
                return "好"

            session = cli_main(env, manager, run_turn)
            env.session(manager, "sub00001", session_type="sub", parent_id="climain1")
            first = await manager.route_message("sub00001", "climain1", "一")
            assert first["success"], first
            await wait(entered)
            assert (await manager.route_message("sub00001", "climain1", "二"))["delivery"] == "queued"
            gate.set()
            await _settle(session)
            assert turns == ["一", "二"]
    run(scenario)


@BACKENDS
def test_a12_stopped_first_task_is_delivered_with_the_next_message(monkeypatch, tmp_path, backend):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            manager = env.manager()
            env.session(manager, "parent01", custom_title="总控")
            env.model = model = env.gated()
            sub_id = (await manager.create_sub_session("整理接口", parent_id="parent01"))["session_id"]
            await wait(model.control.entered)
            await manager.stop_session(sub_id, caller_session_id="parent01")
            sub = manager.sessions[sub_id]
            [held] = sub.held_messages
            assert held["kind"] == "task" and user_rows(sub) == []
            model.control.gate.set()
            before = len(model.received_messages)
            assert (await manager.route_message("parent01", sub_id, "接着做"))["success"]
            await _settle(sub)
            assert len(model.received_messages) == before + 1
            received = [str(item.content) for item in model.received_messages[-1] if isinstance(item, HumanMessage)]
            assert received == [
                "[来自父会话「总控」(parent01) 的消息 · 非用户输入]\n\n接着做",
                "[来自父会话「总控」(parent01) 的原始任务 · 非用户输入]\n\n整理接口",
            ]
            assert user_rows(sub) == ["接着做", "整理接口"] and sub.held_messages == [] and clean(sub)
            assert "held_messages" not in AgentSession.load(sub_id).to_dict()
    run(scenario)


@BACKENDS
def test_a12_restart_notice_reaches_the_parent_once(monkeypatch, tmp_path, backend):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            manager = env.manager()
            env.session(manager, "parent01", custom_title="总控")
            env.model = model = env.gated()
            await manager.create_sub_session("整理接口", parent_id="parent01", title="接口")
            await wait(model.control.entered)
            await manager.shutdown()
            env.model = type(model).__mro__[1](responses=[AIMessage(content="知道了")])
            manager = env.restart()
            parent = manager.sessions["parent01"]
            assert len(parent.held_messages) == 1
            parent.setup_graph(env.model, [])
            await parent.send_message("怎么样了")
            await parent.send_message("继续")
            notice = "在上次运行中被重启打断，任务未完成；可用 send_message 续接"
            assert bodies(env.model.received_messages[0]) == ["怎么样了", notice]
            assert bodies(env.model.received_messages[1]).count(notice) == 1
            assert parent.held_messages == [] and user_rows(parent).count(notice) == 1
    run(scenario)


@BACKENDS
def test_a12_failed_delivery_returns_to_held(monkeypatch, tmp_path, backend):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            _, main, model = main_target(env)
            entry = held_entry("留存", agent_source=None, kind="message", reason="interrupted_by_restart")
            main.held_messages = [entry]
            calls = 0

            async def fail_first():
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise RuntimeError("synthetic model failure")

            before_model_request(monkeypatch, fail_first)
            with override_model_retry_runtime(policy=ModelStepRetryPolicy(budget_seconds=0)):
                await finish(asyncio.create_task(main.send_message("一")))
                assert main.held_messages == [entry] and "留存" not in user_rows(main)
                await resume_if_pending(main)
                await main.send_message("二")
            assert bodies(model.received_messages[-1]).count("留存") == 1
            assert main.held_messages == [] and clean(main)
    run(scenario)


@BACKENDS
def test_a12_held_messages_are_delivered_in_arrival_order(monkeypatch, tmp_path, backend):
    """留存的存放顺序可能与到达时间相反；到达时间相同的保持原有先后，并与收件箱里的消息一起排。"""
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            manager, main, model = main_target(env)
            main.held_messages = [
                held_entry(text, agent_source=None, kind="message", reason="turn_rolled_back", created_at=created_at)
                for text, created_at in (
                    ("最晚", "2999-01-01T00:00:00+00:00"),
                    ("较晚", "2026-01-02T00:00:00+00:00"),
                    ("较早一", "2026-01-01T00:00:00+00:00"),
                    ("较早二", "2026-01-01T00:00:00+00:00"),
                )
            ]
            await finish(await user_turn_with_waiting(manager, main, ["收件箱"]))
            await _settle(main)
            expected = ["用户问", "较早一", "较早二", "较晚", "收件箱", "最晚"]
            assert model.position == 1 and bodies(model.received_messages[0]) == expected
            assert user_rows(main) == expected and main.held_messages == [] and clean(main)
    run(scenario)


@BACKENDS
def test_a12_stop_after_compression_does_not_leave_two_copies(monkeypatch, tmp_path, backend):
    """压缩之后、调用模型之前被停：原输入条目后面跟着分隔条，不在 record 末尾。"""
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            manager, _, sub, model = family(env)
            entered, stops = asyncio.Event(), []

            async def compress(*_args, **_kwargs):
                if stops:
                    return None
                stops.append(True)
                sub.record = [*sub.record, {"id": sub._next_message_id(), "type": "compression", "content": "已压缩"}]
                entered.set()
                await sub._abort_event.wait()

            monkeypatch.setattr(sub, "_check_and_compress_messages", compress)
            await manager.route_message("parent01", "sub00001", "改接口")
            await wait(entered)
            await manager.stop_session("sub00001", caller_session_id="parent01")
            assert [item["content"] for item in sub.held_messages] == ["改接口"]
            await manager.route_message("parent01", "sub00001", "接着做")
            await _settle(sub)
            assert bodies(model.received_messages[-1]) == ["接着做", "改接口"]
            assert user_rows(sub) == ["接着做", "改接口"] and sub.held_messages == []
    run(scenario)


def test_held_messages_run_as_their_own_turns_on_a_cli_session(monkeypatch, tmp_path):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, "off") as env:
            manager, turns = env.manager(), []

            async def run_turn(content):
                turns.append(content)
                if len(turns) == 1:
                    raise RuntimeError("cli failed")
                return "好"

            session = cli_main(env, manager, run_turn)
            source = {"session_id": "sub00001", "relation": "子代理", "title": "甲", "kind": "failure"}
            env.session(manager, "sub00001", session_type="sub", parent_id="climain1", custom_title="甲")
            session.held_messages = [
                held_entry(text, agent_source=source, kind="failure", reason="interrupted_by_restart")
                for text in ("一", "二")
            ]
            await finish(asyncio.create_task(session.send_message("用户一")))
            # 投递失败的留到下一轮，不丢也不挡住触发这一轮的消息。
            assert [text.split("\n\n")[-1] for text in turns] == ["一", "用户一"]
            assert [item["content"] for item in session.held_messages] == ["一", "二"]
            await manager.route_message("sub00001", "climain1", "新消息")
            await _settle(session)
            assert [text.split("\n\n")[-1] for text in turns[2:]] == ["一", "二", "新消息"]
            assert turns[2].startswith("[来自子代理「甲」(sub00001) 的失败 · 非用户输入]")
            assert session.held_messages == []
    run(scenario)


@pytest.mark.parametrize(("when_busy", "expected"), [(None, "merged"), ("queue", "queued"), ("later", None)])
def test_when_busy_values(monkeypatch, tmp_path, when_busy, expected):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, "off") as env:
            tool, entered, gate = gated_step()
            manager, _, sub, model = family(env, step_call("a"), tools=[tool])
            await manager.route_message("parent01", "sub00001", "开工")
            await wait(entered)
            args = {"session_id": "sub00001", "content": "补充", **({"when_busy": when_busy} if when_busy else {})}
            with monkeypatch.context() as caller:
                caller.setattr("src.tools.communication_tools.get_session_context", lambda: {"session_id": "parent01"})
                result = json.loads(await create_send_message_tool(manager).ainvoke(args))
            gate.set()
            await _settle(sub)
            calls = [bodies(call) for call in model.received_messages]
            if expected is None:
                assert result["success"] is False and result["code"] == "invalid_when_busy"
                assert calls == [["开工"], ["开工"]]
            else:
                assert result["delivery"] == expected
                assert calls == [["开工"], ["开工", "补充"]] if expected == "merged" else [
                    ["开工"], ["开工"], ["开工", "补充"]]
    run(scenario)


@pytest.mark.parametrize(("senders", "targets"), [
    (["sub00002"], ["parent01", "sub00002"]),
    ([], ["parent01"]),
])
def test_handoff_goes_to_every_message_sender_of_the_turn(monkeypatch, tmp_path, senders, targets):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, "off") as env:
            tool, entered, gate = gated_step()
            manager, _, sub, _ = family(env, step_call("a"), tools=[tool])
            env.session(manager, "sub00002", session_type="sub", parent_id="parent01", custom_title="乙")
            routes = _spy_routes(manager)
            await manager.route_message("parent01", "sub00001", "开工")
            await wait(entered)
            for sender in senders:
                await manager.route_message(sender, "sub00001", "补充")
            gate.set()
            await _settle(sub)
            assert [to for source, to, kind in routes if source == "sub00001" and kind == "turn_end"] == targets
    run(scenario)


def test_handoff_goes_only_to_the_sibling_without_a_parent_message():
    session = bare(session_type="sub", parent_id="parent01")
    session._turn_agent_sources = [
        {"session_id": "sub00002", "relation": "同级子代理", "title": "乙", "kind": "message", "merged": True},
        {"session_id": "parent01", "relation": "父会话", "title": "总控", "kind": "task"},
    ]
    assert handoff_targets(session, "human") == ["parent01", "sub00002"]
    session._turn_agent_sources.pop()
    assert handoff_targets(session, "human") == ["sub00002"]


@BACKENDS
def test_shutdown_holds_queued_agent_messages(monkeypatch, tmp_path, backend):
    async def scenario():
        async with uc_env(monkeypatch, tmp_path, backend) as env:
            manager, main, model = main_target(env)
            await main._invoke_lock.acquire()
            for text in ("甲", "乙"):
                await manager.route_message("sub00001", "main0001", text)
            await eventually(lambda: main._inbox_waiting_message is not None)
            assert main.hold_queued_messages() == 2
            main._invoke_lock.release()
            await _settle(main)
            await manager.shutdown()
            assert model.position == 0
            loaded = AgentSession.load("main0001")
            assert [(item["content"], item["reason"]) for item in loaded.held_messages] == [
                ("甲", "interrupted_by_restart"), ("乙", "interrupted_by_restart"),
            ]
    run(scenario)
