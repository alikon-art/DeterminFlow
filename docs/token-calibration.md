# Token 计数与校准

Core 里所有需要 token 数的判断用同一个口径：OpenAI `o200k_base` 本地计数 × 按模型的校准系数。
入口是 `src/core/token_count.py`，校准的存储、汇总和回算在 `src/token_calibration/`。

## 计数

- 分词表随 Core 内置（`src/core/tokenizers/o200k_base.tiktoken`），固定 tiktoken 0.13.0 与分词表 SHA-256。
- 按实际发送的内容数：消息正文、工具调用、工具结果 ID，每条消息加 4、每次请求加 3 的结构开销；
  请求级估算再加工具定义与 `extra_body`。图片块按固定 1024 计，不对图片字节分词。
- 按内容摘要缓存计数结果，压缩检查反复计算同一段历史时不重复分词。

## 用哪个系数

| 用途 | 系数 |
|---|---|
| 压缩判断、截断、会话上下文用量统计 | 中位系数 |
| 单次输入上限 | P95 系数 |
| 提示词分段的 `token_estimate`（与模型无关的展示值） | 不乘系数，本地原始计数 |

取值顺序：模型配置里的手工系数 `tokenCoefficient`（模型级优先，其次 Provider 级）
→ 系数表里状态为有效的系数 → 供应商类型默认值（qwen 0.81，其他 1.0）→ 1.0。
手工值和默认值同时作为中位与 P95 系数。超出 0.5–1.5 的手工值被忽略。

## 样本与系数表

两张表在 Core 数据库里（本机 SQLite），首次使用时自动建表。

| 表 | 内容 |
|---|---|
| `df_token_calibration_samples` | 调用 ID、模型、本地计数、供应商报的输入 token（含命中缓存的部分）、工作流、节点、时间 |
| `df_token_calibration_coefficients` | 模型、中位系数、P95 系数、样本数、统计时间窗、计算时间、状态、来源 |

- 只记请求成功、供应商明确报了输入用量、本地计数不少于 2000 的调用。
  计数和写入都在后台线程完成，失败只记日志，不影响模型调用。
- 样本保留 30 天，由存储自动管理的每轮执行清理，不受归档/删除开关影响。
- Core 启动时汇总一次，之后每 6 小时一次，取最近 14 天样本。少于 50 条为 `insufficient_samples`，
  中位或 P95 不在 0.5–1.5 之间为 `out_of_range`，两者都不启用。来源为 `backfill` 的有效行在实时样本
  不足 50 条前保持不变。
- 每 5 分钟在后台刷新一次内存里的系数表副本，模型调用不等数据库。

参数默认值写在 `src/token_calibration/settings.py`，可用配置目录下的 `token_calibration.json` 覆盖其中任意字段。

## 只读查看

`GET /api/token-calibration/coefficients` 返回各模型的系数、样本数、状态和来源，以及生效的汇总参数。
存储未启用时返回 503。

## 用已有会话回算

先停止 DeterminFlow，再运行：

```bash
python -m src.token_calibration.backfill --data-dir ./data --dry-run
python -m src.token_calibration.backfill --data-dir ./data
```

只用恰好一次模型调用的会话：输入是保存的上下文到最后一条回复之前，供应商输入取会话自己的调用账本，
没有时取所属 Workflow Task 的节点调用账本。会话文件不保存工具定义，绑定了工具的会话本地计数偏低，
单条比值超出 0.5–1.5 的样本被剔除并计入 `ratio_out_of_range`。结果以 `backfill` 来源写入系数表，
已经由实时样本学到的有效行不会被覆盖。先用 `--dry-run` 看输出，再正式写入。
