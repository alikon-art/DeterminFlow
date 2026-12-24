# 输入接收状态

仅当前会话启用检查点时生效。输入先在现有 user record（用户记录）添加可选 `input_receipt`，强制保存成功后才开始 context 准备、附件处理或压缩。原文仍在该 record 的 `content`，消息标识沿用 `record.id`；不改变已有 `failed_turn`、用量或计费语义，不增加顶层输入账本、表或自动重发。

```json
{"id":"msg_00001","type":"user","content":"原输入","input_receipt":{"state":"preparing","turn_id":"既有轮次UUID"}}
```

turn_id 在准备前生成，同一身份用于本轮 thread_id=session_id:turn_id 和原生输入；不是第二个运行 ID。新回执不写 branch_id 或 after_message_id，线性 record 自身保留消息顺序；旧回执字段可读。

| 状态 | 依据 | 是否进入重建的模型历史 |
| --- | --- | --- |
| `preparing` | 已保存原输入，尚未核验原生接收 | 否；不能据此重发 |
| `received` | 原生 input 或后续持久状态的 Session ID 与 turn UUID 都匹配 | 是 |
| `not_received` | 本调用确定尚未进入图就停止/失败，或冷加载核验原生存储后没有本轮输入 | 否；需要用户重新发送 |

`_prepare_checkpoint_input()` 先保存 JSON 引用，它本身不证明接收。冷核验通过公开 `saver.aget_tuple()` 读取最新原生状态；`source=input` 时只核验 `__start__` 的身份，仍由 `input=None` 原生恢复应用该输入。原生输入已提交而 JSON 标记未更新时必须校正为 `received`，不能提示重发。

已存在的 native 输入若 Session/turn 身份不符，或当前 thread 与 Session/turn 引用不符，返回 409 `checkpoint_not_resumable` 并保持 JSON 不变；身份冲突不等于没有接收。精确 `result_saved_turn_id` 可证明该轮输入已经接收，即使 native 已删除，也可修复旧 preparing 标记并重建本地模型历史。

live stop/error（在线停止/失败）会在本次终态事件之前发 `input_receipt` 事件，包含 `session_id`、`message_id`、状态和安全错误码。明确未接收时为 `input_not_received`，提示“本次输入未被接收，需要重新发送”。新增回执事件与日志不带异常细节或原输入；原文可按消息 ID 在现有 record 查询，既有 error/chain_end 的可见 record 契约不变。已产生的压缩模型调用与用量照常保留。

SIGKILL 当刻无法保证事件送达。重启后的 checkpoint-status、显式恢复拒绝响应，以及 WS snapshot/resync（快照/重同步）会先核验并提供 `input_receipts`。交接窗口存储不可用返回 503 `checkpoint_unavailable`，保留 `preparing`，明确尚未确认；禁止盲目重发。

明确 `input_not_received` 的 Workflow 失败不自动 retry 或 skip（重试或跳过）。启动恢复也先核验仍 running 的原 Session：未接收则沿既有 attempt 收尾为 failed，保留 Session/消息 ID；只有本次新拒绝的运行中子状态才会阻止父级自动推进，已终态兄弟不参与判断。存储不可用时不改 Task 或派发。普通手动 retry 保留原有新建 Session 语义；此输入没有本轮原生检查点，不冒充 native resume（原生继续）。

本次新拒绝导致的 failed 子树在启动恢复时保留兄弟审批与已终态兄弟的快照。进程退出后，保留的 `waiting_approval` 不代表仍有有效等待器，直接批准会由既有运行时拒绝。只有对此失败子树显式 retry 时，才复用既有中断重签规则，随后由原执行路径注册新的审批等待器；其他失败与普通手动重试保持原规则。

record/context 到 LangChain 消息的所有重建路径统一排除 `not_received` 和未经核验的 `preparing`；无标记旧记录保持原规则。直接重发是一条有新消息 ID 的新输入，旧记录保留未接收标记，原输入只进入新模型请求一次。关闭总/类型开关不创建新标记、不启用此接收流程。

[新 SID 分叉](session-checkpoint-branches.md)保留目标输入前普通 record 中的未接收事实及消息 ID；它们始终不进入模型历史。
