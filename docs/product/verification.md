# CiteFlow 测试、回放与评测验证说明

测试体系分为四层：**隔离契约与安全门禁**、**核心机制单元测试**、**独立 `eaap_test` PostgreSQL 迁移与检索集成测试**、以及**可复现离线消融与 Trace 回放评测**。各层各司其职，不以单测通过数冒充模型准确率。

## 1. 隔离检查与核心机制单测

### 前端全量单测与生产构建（前端目录执行）

```cmd
..\.venv\Scripts\python.exe -I scripts\check.py all
```

清理继承环境变量并在隔离临时目录执行 **39 个测试文件（1,387 项用例，含 SSE 半包分片流式解析测试）** 及 `tsc --noEmit && vite build` 生产构建验证。

### 后端固定 HTTP 契约门禁（仓库根目录执行）

```cmd
.venv\Scripts\python.exe -I backend\scripts\run_contract_tests.py
```

在 `ResourceGuard` 下阻断一切套接字、HTTP 传输与数据库连接，验证 **274 项** HTTP 状态码、权限边界、`X-Trace-Id` 排错头与错误脱敏契约。

### CiteFlow 核心模块专项单测（仓库根目录执行）

```cmd
.venv\Scripts\python.exe -m pytest backend/tests/test_chunking.py backend/tests/test_structure_chunking_and_grounding.py backend/tests/test_hybrid.py backend/tests/test_pg_hybrid_and_lifecycle.py backend/tests/test_sse_trace_and_fallback.py backend/tests/test_trace_replay.py -q
```

覆盖：
- `structure-v2` 标题层级面包屑提取、Markdown 表格行边界保护与 `[start_char, end_char)` 原文切片不变式；
- `_validate_citations` 对孤立纯数字/双字短词伪造引用的拦截，以及 PDF 跨行换行符空白归一后的精确偏移还原；
- PostgreSQL `tsvector` A/B 权重字面量编码、`tsquery` 归一化与文档生命周期契约校验；
- OpenAI 兼容协议 `stream=True` 首 Token 响应耗时（TTFT）测量、`/answers/stream` 流尾核验拦截、`FallbackSearchTool` 对 MCP 超时降级与安全错误阻断；
- `ReplayTraceBundle` SHA-256 篡改检测与历史草稿离线回归 Scorecard。

## 2. 离线 Trace 回放（Replay）与 160 题分层消融基准

```cmd
:: 复现 160 题四组切块×检索消融对照与 12,000 块规模延迟压测
.venv\Scripts\python.exe backend\scripts\run_citeflow_benchmark.py

:: 对导出的 ReplayTraceBundle JSON/JSONL 执行离线完整性校验与回归记分卡评估
.venv\Scripts\python.exe backend\scripts\replay_traces.py <path-to-traces.jsonl>
```

最新离线基准报告见 [citeflow-ablation-benchmark-2026-12.md](../evaluation/citeflow-ablation-benchmark-2026-12.md)。
注意边界：离线评测采用确定性主题语义编码器以保证无 API 密钥环境下 100% 可复现地验证**切块结构保留、章节面包屑注入、双路 RRF 融合与倒排索引下推**的工程收益；真实线上问答质量仍取决于所接入的向量模型（如 `text-embedding-v4`）与生成模型（如 `deepseek-flash`）。
