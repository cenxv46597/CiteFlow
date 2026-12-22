<div align="center">

# CiteFlow

**可溯源 Agent 任务执行与评测系统 · Grounded Agent Runtime & Evaluation Harness**

[![Frontend CI](https://github.com/cenxv46597/CiteFlow/actions/workflows/frontend-ci.yml/badge.svg)](https://github.com/cenxv46597/CiteFlow/actions/workflows/frontend-ci.yml)
[![Backend contracts](https://github.com/cenxv46597/CiteFlow/actions/workflows/backend-contract-ci.yml/badge.svg)](https://github.com/cenxv46597/CiteFlow/actions/workflows/backend-contract-ci.yml)
[![PostgreSQL CI](https://github.com/cenxv46597/CiteFlow/actions/workflows/backend-postgres-ci.yml/badge.svg)](https://github.com/cenxv46597/CiteFlow/actions/workflows/backend-postgres-ci.yml)

[架构设计](docs/product/architecture.md) · [真实外部基准报告](docs/evaluation/bank-rag-benchmark-live-2026-12.md) · [离线消融与压测](docs/evaluation/citeflow-ablation-benchmark-2026-12.md) · [快速开始](docs/product/getting-started.md) · [验证与回放](docs/product/verification.md)

</div>

**CiteFlow** 是一个面向高合规制度查询与规则核算场景的**受控 Agent 运行时（Runtime）与可核验混合检索底座**。项目不依赖黑盒 Agent 编排框架，围绕**确定性状态机、存储层双路索引下推、字符偏移级引文防伪核验、SSE `TraceEvent` 可观测流以及离线 Trace 回放评测（Eval & Replay）**构建全栈闭环。

Built with **Python 3.13 · FastAPI · PostgreSQL 17 · pgvector (HNSW + GIN) · MCP · SSE · React 19 · TypeScript**.

---

## 核心工程特性

- **受控 Agent Runtime 与幂等状态机**：
  - 外部 Embedding / LLM / MCP RPC **严格置于数据库事务之外**，消除慢模型调用导致的长事务锁表与连接池耗尽。
  - 多轮会话与检查点工作流采用 **乐观锁 `version` + `request_id` SHA-256 摘要幂等回放 + `lease_expires_at` 租约超时恢复**，支持步数/上下文硬预算熔断、重复动作指纹拦截与来源绑定算术沙箱（`sourced_calculator`）。
  - 内置白名单 `stdio` MCP 工具协议接入及 **`FallbackSearchTool` 受控降级**（仅对 `mcp_timeout` / 通道故障降级至本地索引，严禁静默掩盖 `mcp_evidence_invalid` 等越权错误）。
- **结构感知切块（`structure-v2`）与原文偏移解耦**：
  - 解析标题层级树注入独立 `section_path` 章节面包屑列，对多维 Markdown 表格按完整行保护，对正文按句读软边界切分。
  - 向量化与倒排索引对 `section_path`（权重 A）与 `content`（权重 B）联合编码，同时保持 `chunks.content` 与原文 `[start_char, end_char)` 1:1 严格对齐（满足数据库级 `char_length(content) = end_char - start_char` 约束）。
- **PostgreSQL 双路索引下推（`pg_hybrid`）与文档过期兜底**：
  - 将稠密检索（`pgvector` **HNSW** 索引）与稀疏词项检索（PostgreSQL 原生 **GIN `tsvector`** 倒排索引 + `ts_rank_cd`）双路下推至存储层，仅拉取双路 Top-20 进行 RRF（`k=60`）融合，突破旧版内存 BM25 的 2,000 块容量上限。
  - 支持文档有效期（`expires_at`）与新版替代指针（`superseded_by_id`），检索作用域自动隔离过期旧制度并在空命中时输出 `expired_or_superseded` 诊断。
- **异步 SSE `TraceEvent` 流与引文防伪加固**：
  - `/answers/stream` 与 `/agent-runs/stream` 实时推送检索、决策、工具调度、Fallback、增量 Token 与核验回执，精确统计 **TTFT（首 Token 响应时间）** 与各阶段耗时拆解。
  - 服务端 `_validate_citations` 实施越界拦截、**孤立纯数字/双字短词伪匹配拦截**，以及 PDF 跨行换行符空白归一后的精确原文区间还原。
- **Trace 离线回放与分层消融评测套件（Eval & Replay Harness）**：
  - 每次流式执行可导出带 SHA-256 完整性签名的 `ReplayTraceBundle`，支持篡改检测、确定性离线重放与周期回归 Scorecard（`backend/scripts/replay_traces.py`）。

---

## 真实外部基准实测（Bank RAG Benchmark · CC BY 4.0）

在公开第三方基准 [`Bank RAG Benchmark`](https://github.com/sjtu-suzhou-ai-zhiwei-tech/bank-rag-benchmark)（**100 份**中文银行对公账户制度 PDF、**265 页**、**450 条**官方测试题）上的 **PostgreSQL 17 + `pgvector` HNSW/GIN + `text-embedding-v4` + `deepseek-flash`** 全链路实测与排障结果，详见 [bank-rag-benchmark-live-2026-12.md](docs/evaluation/bank-rag-benchmark-live-2026-12.md)。

- **450 题检索消融**（`structure-v2` + `pg_hybrid` + `max_chunks_per_doc=2` vs 基线 `character-v1` + `pgvector` HNSW）：
  - `Doc Coverage@5`：**`66.7%` → `74.4%`（+7.7 pp）**
  - `All-Docs Recall@5`：**`34.9%` → `46.0%`（+11.1 pp）** · `All-Docs Recall@10`：**`55.8%` → `60.0%`（+4.2 pp）**
  - `Any-Doc Hit@5`：**`96.2%`** · `MRR@5`：**`0.803` → `0.862`** · PG 查询 P95：**`326.4 ms`**
- **50 题分层抽样线上 `deepseek-flash` SSE 流式问答（排障优化前后对照）**：
  - 成功回答并通过引文核验：**`7 / 50 (14.0%)` → `43 / 50 (86.0%)`（6.1×）**
  - 引文命中官方目标 PDF 率：**`97.7%`（42 / 43）** · `ReplayTraceBundle` 回放校验通过率：**`100.0%`（44 / 44）**
  - 首字响应 **TTFT**：P50 **`2,264 ms` → `669 ms`** / P95 **`3,180 ms` → `742 ms`**（较同步整包阻塞 P95 `8,975 ms` 快 **12.1×**）
- **实测抓出的 4 个真实根因修复**：`to_tsquery` 冒号二次分词导致 GIN 零命中（改为 `CAST AS tsquery`）、细粒度切块多文档挤占 Top-K（新增 `max_chunks_per_doc`）、`deepseek-flash` 流式默认思考模式耗尽 `max_tokens`（显式关闭 `thinking`）、`pypdf` 中文词内硬换行误杀合法引文（去空白+标点归一并行索引定位）。

---

## 离线消融评测与规模压测基线（可复现）

完整口径、样本分布与复现命令见 [160 题分层消融与 12,000 块压测报告](docs/evaluation/citeflow-ablation-benchmark-2026-12.md)（评测集：`examples/evaluation/citeflow-ablation-160-cases.json`，命中判定要求原文区间 `[start_char, end_char)` 覆盖率 ≥ 75%）。

### 1. 切块策略 × 检索架构消融对照（分母 `N = 160`：134 条有据样本 + 26 条拒答/过期制度样本）

| 实验组 | 切块策略 | 检索与排序架构 | Recall@3 | Recall@5 | MRR@5 | 表格矩阵 R@5 (n=36) | 跨层省略 R@5 (n=36) | 精确编号 R@5 (n=36) | 强干扰项 R@5 (n=26) | 过期制度泄漏 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A (Baseline)** | `character-v1` | Dense Vector Only | 19.4% | **23.1%** | 0.143 | 8.3% | 30.6% | 0.0% | 65.4% | 0/26 |
| **B** | `character-v1` | Hybrid (Vector + BM25 RRF) | 38.8% | **41.8%** | 0.290 | 8.3% | 44.4% | 41.7% | 84.6% | 0/26 |
| **C** | `structure-v2` | PG-Hybrid (Breadcrumb + HNSW/GIN RRF) | 87.3% | **93.3%** | 0.720 | 75.0% | 100.0% | 100.0% | 100.0% | 0/26 |
| **D (Full)** | `structure-v2` | PG-Hybrid + Cross-Feature Rerank | 86.6% | **100.0%** | 0.766 | 100.0% | 100.0% | 100.0% | 100.0% | 0/26 |

### 2. 词项通道规模化延迟压测（全表内存分词扫描 vs 倒排索引下推）

| 知识库规模 (Chunks) | 旧版内存 `hybrid` 限制 | 全表内存扫描 P50 / P95 | 倒排索引下推 P50 / P95 | P95 加速比 |
| :---: | :---: | :---: | :---: | :---: |
| **2,000** | 临界上限 | 179.35 / 187.50 ms | **3.40 / 4.23 ms** | **44.3x** |
| **5,000** | 触发 422 拒绝 | 453.32 / 488.98 ms | **9.31 / 16.26 ms** | **30.1x** |
| **12,000** | 触发 422 拒绝 | 1113.52 / 1194.53 ms | **24.08 / 39.40 ms** | **30.3x** |

---

## 目录结构

```text
backend/app/
  agents/             有界 Agent 循环、工具注册表、算术沙箱与 MCP 受控 Fallback
  api/                HTTP 与 SSE (/answers/stream, /agent-runs/stream) 路由契约
  auth/               Cookie/JWT 身份与 Workspace 成员权限边界
  conversations/      乐观锁多轮状态机、结构化待补条件与 request_id 幂等回放
  db/ & alembic/      SQLAlchemy 2.0 强约束模型、HNSW + GIN 索引迁移 (0001..0011)
  evaluation/         字符区间检索评测、答案 Rubric 核验与 Trace 确定性 Replay
  knowledge/          入库、structure-v2 切块、pg_hybrid 双路检索与引文防伪核验
  mcp_tools/          白名单本地 stdio MCP 客户端与服务端证据二次回验
  observability/      HTTP Trace 中间件、SSE TraceEvent 流编排与 TTFT 耗时拆解
  workflows/          租约检查点问答工作流与有限错误恢复
frontend/src/         React 19 + TypeScript 控制台与 SSE TraceEvent 流式解析器
examples/             企业制度/排障评测语料与 160 题分层基准集
docs/                 架构设计、ADR 决策记录 (0001..0033) 与评测报告
```

---

## 快速验证与复现

```cmd
:: 1. 运行后端 274 项隔离 HTTP/安全契约测试（零外部网络与数据库依赖）
.venv\Scripts\python.exe -I backend\scripts\run_contract_tests.py

:: 2. 运行 CiteFlow 新增核心模块单元测试（结构切块、引文防伪、PG 倒排编码、SSE 流、Fallback、Trace Replay）
.venv\Scripts\python.exe -m pytest backend/tests/test_chunking.py backend/tests/test_structure_chunking_and_grounding.py backend/tests/test_hybrid.py backend/tests/test_pg_hybrid_and_lifecycle.py backend/tests/test_sse_trace_and_fallback.py backend/tests/test_trace_replay.py -q

:: 3. 一键复现 160 题分层消融评测与 12,000 块规模压测报告
.venv\Scripts\python.exe backend\scripts\run_citeflow_benchmark.py

:: 4. 运行前端全套单测（39 文件 1387 项）与 TypeScript 生产构建检查
cd frontend
..\.venv\Scripts\python.exe -I scripts\check.py all
```

本地完整环境准备、PostgreSQL (`pgvector`) 启动与配置详见 [本地快速开始](docs/product/getting-started.md)。
