# 会话检查点存储

检查点让一轮对话在中途中断后，可以从最近完成的位置继续。v2 默认打开，数据保存在本机的 SQLite 中。
停止、查询和恢复见[停止与查询契约](session-checkpoint-control.md)。

## 配置

环境变量优先；同名非机密项也可以写在 `config/settings.json` 的分组对象里。修改后需要重启。

| 环境变量 | 默认值 | 含义 |
| --- | --- | --- |
| `SESSION_CHECKPOINT_ENABLED` | `true` | 总开关。`false` 时不打开检查点存储 |
| `SESSION_CHECKPOINT_STANDALONE_ENABLED` | `true` | 普通会话及其子会话 |
| `SESSION_CHECKPOINT_WORKFLOW_ENABLED` | `true` | Workflow 会话 |
| `SESSION_CHECKPOINT_CRON_ENABLED` | `true` | Cron 创建的会话 |
| `DF_DATABASE_SQLITE_PATH` | 数据目录下的 `df.sqlite` | SQLite 文件路径。相对路径拼在数据目录后 |
| `SESSION_CHECKPOINT_SYNC_TOOL_TIMEOUT_SECONDS` | `60` | Core 受管同步工作的等待阈值；不能强杀线程 |
| `SESSION_CHECKPOINT_SYNC_TOOL_TIMEOUT_OVERRIDES` | `{}` | 工具名到正有限秒数的 JSON 对象；同一 tool_call_id 多个同步阶段共用 deadline |

类型开关只在总开关打开时生效，不建立多套存储。关闭某类型后，其新运行走无检查点路径，不能恢复该类型的检查点；
已有数据保留。

下面的情况直接拒绝启动：

- 打开检查点的同时选择多进程执行器
- 设置了 PostgreSQL 后端或连接串
- SQLite 路径为空或为 `:memory:`
- 没有显式指定路径，而数据目录同时存在 `df.sqlite` 和 `checkpoints.sqlite`

## SQLite

打开任何 SQLite 连接之前，先检查运行时是否包含 WAL-reset 修复。可用版本是 3.51.3 及以上、3.50 系列中的
3.50.7 及以上，或 3.44 系列中的 3.44.6 及以上。其他版本直接失败，错误里写明应更换的版本，并且不创建、不打开
数据库文件。安装合适 Python 的办法见 [README](../README.md#从源码运行)。

运行时使用 LangGraph 原生的 `AsyncSqliteSaver`，日志模式为 WAL，并执行 `PRAGMA synchronous=FULL`。WAL 会在
同目录产生 `-wal` 和 `-shm` 附属文件，它们属于同一个数据库，备份时要一起复制。一个数据库文件只供一个
DeterminFlow 进程使用。

原生表只有两张，程序不为检查点另建业务表：

| 表 | 字段 |
| --- | --- |
| `checkpoints` | `thread_id`、`checkpoint_ns`、`checkpoint_id`、`parent_checkpoint_id`、`type`、`checkpoint`、`metadata` |
| `writes` | `thread_id`、`checkpoint_ns`、`checkpoint_id`、`task_id`、`idx`、`channel`、`type`、`value` |

第一次打开时自动建表，不需要单独初始化。

## 保存与清理

每轮使用独立的 `thread_id=session_id:turn_id`。只有未完成、或结果尚未被接收方确认的轮次保留原生历史；结果可靠
保存后删除该轮。删除失败不改变业务结果。接收方的判定见[逐轮接收](session-checkpoint-recipient-rules.md)。

存储不可用时返回 503 `checkpoint_unavailable`，不会改用内存或其他数据库。错误文本不包含路径或底层异常。
活动会话仍可以通过内存取消和查询。

分叉只复制完整 record 到新会话，不复制检查点。见[历史分叉](session-checkpoint-branches.md)。

## 关闭检查点

把 `SESSION_CHECKPOINT_ENABLED` 设为 `false` 并重启。已写入的数据保留，程序不删除；再次打开后继续使用。
