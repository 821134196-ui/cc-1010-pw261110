# specdrill — 投机解码演练台

一个本地文本生成服务的演练台：轻量执行器（draft）先提议若干 token，
主执行器（main/target）一次调用验证整块草稿，但**只接受开头一段**，
并给出一个纠正 token。对外只发布已经由主执行器验证过的前缀。

全部是确定性的假执行器：没有真实模型、没有随机数、没有 wall-clock，
同一个配置跑两次得到逐字节相同的报告。

## 快速开始

```bash
python3 -m unittest discover -s tests        # 41 个测试
python3 -m specdrill.demo                    # 纯主执行 vs 投机执行对比
python3 -m specdrill.server --port 8765      # 本地服务
```

只依赖 Python 3.11 标准库。

## 核心不变量

| 不变量 | 由谁保证 | 测试 |
| --- | --- | --- |
| 只有已验证前缀能对外发布 | `VerifiedSink.publish` 对照 watermark 和 已验证 token 双重检查 | `test_sink.py` |
| 主执行器只接受开头一段 | `FakeMainExecutor.verify` 在第一个不匹配处截断 | `test_equivalence.py` |
| 被拒绝的后缀永不进入输出 | 只 commit `accepted + correction`，rejected 只进 trace | `test_no_rejected_suffix_is_ever_published` |
| 会话长度不同互不影响 | 每个 session 独立 watermark | `test_watermarks_are_per_session`、`test_mixed_lengths_in_one_batch` |
| 取消能终止仍在执行的分支 | 协作式 `CancellationToken` 检查点 + 每分支 `cancelled_at` | `test_cancellation.py` |
| 错误批次资源可核算 | 失败前已花费的 `Usage` 全部保留 | `test_resources.py` |

## 一轮投机解码

```
verified prefix ──► draft 提议 k 个 token
                    │
                    ▼
              主执行器一次调用（len(draft)+1 个位置）
                    │
        ┌───────────┴───────────┐
        ▼                       ▼
   accepted 前缀            rejected 后缀
   + 纠正 token             （不发布，只记录）
        │
        ▼
   commit 到 verified prefix ──► publish ──► 外部
        │
        ▼
   下一轮从“纠正 token 之后”重新开始
```

`RoundRecord` 里两个位置要分清楚：

* `rejected_start` — 第一个被拒绝的草稿 token 的绝对位置；
* `restart_at` — 下一轮实际的起始位置，也就是纠正 token 之后
  （全盘接受时为 `None`）。

`restart_at` 总是等于下一轮的 `start_position`，这是测试断言的一部分。

## 一个批次

```bash
curl -s localhost:8765/generate -d '{
  "sessions": [
    {"session_id": "short", "length": 2},
    {"session_id": "long",  "length": 60}
  ],
  "k": 2,
  "cancel_on_session": "short"
}'
# -> 202 {"batch_id": "...", "state": "running"}
```

`cancel_on_session` 让短会话完成后立刻取消整批：长会话在**它自己的**
watermark 处停下，报告里是 `cancelled` 且 `cancelled_at == len(output)`。

远程取消一个还在跑的批次：

```bash
curl -X DELETE localhost:8765/batch/<batch_id>
```

流式模式：加 `"stream": true`，响应是 `application/x-ndjson`，
每个已验证 token 一行，最后一行是完整报告。取消时已经流出的 token
仍然是已验证前缀，不会回滚，也不会出现未验证 token。

## 错误批次

```bash
curl -s localhost:8765/generate -d '{
  "sessions": [{"session_id": "bad", "length": 20},
               {"session_id": "ok",  "length": 5}],
  "k": 3, "fail_session": "bad", "fail_at_round": 2
}'
```

* `bad` 的状态是 `error`，`usage` 保留失败前已经花掉的 draft/target 计数；
* 失败的那次主执行器调用**不计费**（它在扣费前抛出）；
* `ok` 继续跑完——`halt_on_error: true` 时才会取消剩余分支。

## 两种执行方式对比

`python3 -m specdrill.demo` 输出（k=3，故意让部分草稿在已知位置出错）：

```
=== pure main ===
  batch usage: draft_calls=0 draft_tokens=0 target_calls=42 target_positions=42
  cost: 4620.0
=== speculative ===
  batch usage: draft_calls=14 draft_tokens=41 target_calls=14 target_positions=42
  cost: 1931.0
same outputs: [True, True, True]
```

输出完全一致，主执行器调用次数从 42 降到 14。成本模型
`CostModel(target_call=100, target_position=10, draft_call=5, draft_position=1)`
编码了“主执行器调用远贵于位置”的实际情况；`Usage` 和成本都是精确整数。

## 代码地图

| 文件 | 内容 |
| --- | --- |
| `specdrill/metrics.py` | `Usage`、`CostModel`、`RoundRecord`、`SessionResult`、`BatchReport` |
| `specdrill/executors.py` | `World`（确定性参考序列）、`FakeDraftExecutor`、`FakeMainExecutor`、`CancellationToken` |
| `specdrill/sink.py` | `VerifiedSink`：对外唯一的门 |
| `specdrill/session.py` | `MainOnlyDriver` / `SpeculativeDriver`，可单步推进 |
| `specdrill/batch.py` | 轮转调度、混合长度、取消、错误注入 |
| `specdrill/server.py` | 本地 HTTP 服务（`/generate`、`/report/<id>`、`/batch/<id>`） |
| `specdrill/demo.py` | 命令行对比 |

## 设计取舍

* **轮转单步而不是真线程**：取消是协作式的，调度顺序决定轨迹。
  这样“取消发生在提议到一半”这种边界可以稳定复现，而不是靠 race。
* **`restart_at` 定义在纠正 token 之后**：纠正 token 占据第一个被拒绝
  草稿 token 的位置，所以下一轮从它后面开始。全盘接受没有纠正需求，
  用 `None` 表达。
* **发布在 commit 之后**：`_publish_current` 只遍历 watermark 以内的位置，
  从结构上排除了“先发后验”的可能。服务器用子类 `StreamingSink`
  在每次 publish 时推送事件，而不是在别处另开一条输出通道。
