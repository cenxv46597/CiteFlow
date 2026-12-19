# CiteFlow 架构与工程设计

**CiteFlow**（*Grounded Agent Runtime & Evaluation Harness*）采用脱离黑盒编排框架的模块化单体架构：FastAPI 执行权限隔离、有界 Agent 状态机、确定性引用核验与 SSE `TraceEvent` 流编排；PostgreSQL + `pgvector` 同时承载资源元数据、乐观锁状态机检查点、**HNSW 稠密向量索引**与 **GIN 全文倒排索引**；外部模型通过协议适配器在**数据库事务之外**调用。

```mermaid
flowchart TB
  UI["React / TypeScript 控制台 & SSE 客户端"] --> HTTP["FastAPI HTTP & SSE API"]
  CLI["离线评测与 Replay Harness"] --> Core["检索 / 核验 / Replay 核心层"]
  HTTP --> Access["认证 + Workspace 成员边界校验"]
  Access --> Docs["文档入库 / structure-v2 面包屑切块 / 生命周期管理"]
  Access --> RAG["pgvector HNSW + PG GIN 双路下推 / RRF / 引用防伪核验"]
  Access --> Runtime["有界 Agent Runtime / 工具白名单 / MCP + 受控 Fallback"]
  Access --> Workflow["租约检查点工作流 / 乐观锁与幂等回放"]
  Docs --> Files["原文件存储 + SHA-256 对账"]
  Docs --> DB[("PostgreSQL + pgvector HNSW + GIN tsvector")]
  RAG --> DB
  RAG --> Models["外部模型适配器（事务外 RPC / Stream TTFT）"]
  Runtime --> RAG
  Runtime --> DB
  Workflow --> RAG
  Workflow --> DB
  Core --> DB
```

## 1. 结构感知切块与精确偏移解耦（`structure-v2`）

- **痛点**：固定字数切块（`character-v1`）会劈碎多维 Markdown 表格，并使子条款丢失上级章节主语；若直接将章节标题拼入 `chunks.content`，则会破坏数据库 `char_length(content) = end_char - start_char` 约束和前端原文高亮区间。
- **方案**：`structure-v2` 解析标题层级树提取 `section_path`（独立列存储），对表格按完整行保护、对正文按段落/句读软边界切分；**向量编码与 PostgreSQL `tsvector` 联合编码 `section_path`（权重 A）与 `content`（权重 B）**，而 `content` 与 `[start_char, end_char)` 始终 1:1 对应纯净原文切片。

## 2. 存储层双路索引下推与文档过期兜底（`pg_hybrid`）

- **双路索引下推**：消除旧版 `hybrid` 将全库块拉入 Python 内存算 BM25 的 2,000 块容量瓶颈。`pg_hybrid` 通过 `ix_chunks_embedding_hnsw`（`vector_cosine_ops`）召回稠密 Top-20，同时通过 `ix_chunks_search_tsv`（`GIN` 倒排索引 + `ts_rank_cd`）召回稀疏词项 Top-20，在服务层执行 `1 / (60 + rank)` RRF 融合，单次检索仅跨进程传输 ≤ 40 行候选。
- **文档版本替代与过期隔离**：`documents` 表维护 `expires_at` 与 `superseded_by_id`；检索作用域默认自动剔除已过期或已被新版替代的文档，若候选均因过期被剔除则在响应与 Trace 中显式标记 `empty_reason="expired_or_superseded"`。
- **引文防伪核验**：服务端 `_validate_citations` 不仅校验 `source_id` 归属与原文子串存在性，还拦截孤立纯数字（如仅引用 `"650"`）与超短泛词伪匹配，并通过空白索引映射表自动还原 PDF 跨行换行符导致的合法引文区间。

## 3. 受控 Agent Runtime、流式可观测与幂等状态机

- **事务外 RPC 与并发一致性**：所有外部 Embedding / LLM / MCP 调用均在数据库事务外执行；多轮会话（`conversations`）与固定工作流（`answer_workflows`）通过**乐观锁 `version` + `request_id` SHA-256 摘要幂等回放 + `lease_expires_at` 租约超时领取**防止并发覆盖与长事务锁表。
- **有界 ToolLoop 与安全 Fallback**：Agent 循环强制约束 `max_steps`、`MAX_AGENT_CHARACTERS`、重复动作指纹熔断与来源绑定算术沙箱（`sourced_calculator`）。当 `search_backend="mcp"` 发生超时或连接异常时，`FallbackSearchTool` 自动降级至本地 PostgreSQL 检索并记录 `fallback_triggered`，但对 `mcp_evidence_invalid` 等安全校验失败严禁静默降级。
- **SSE `TraceEvent` 流与 TTFT 拆解**：`/answers/stream` 与 `/agent-runs/stream` 实时推送 `run_started -> retrieval_completed -> planner_decided / tool_* / fallback_triggered -> token_delta -> citation_verified -> run_completed`，精确度量 `embedding_ms`、`retrieval_ms`、`planner_ms`、`ttft_ms`（首 Token 延迟）、`generation_ms` 与 `verification_ms`。

## 4. 评测与确定性回放套件（Evaluation & Replay Harness）

- **离线确定性回放（Replay）**：每次流式执行产出带 SHA-256 签名的 `ReplayTraceBundle`，`app/evaluation/replay.py` 支持篡改检测、历史录制草稿在新版核验规则下的回归重放及分位数 Scorecard 统计。
- **分层消融与规模压测**：内置 160 条分层黄金评测集（表格矩阵、跨层省略、精确错误码、强干扰项、过期/无据拒答）与 12,000 块规模延迟基准脚本（`backend/scripts/run_citeflow_benchmark.py`），详见[评测报告](../evaluation/citeflow-ablation-benchmark-2026-12.md)与 [ADR 0033](../adr/0033-structure-chunking-pg-hybrid-and-trace-replay.md)。
