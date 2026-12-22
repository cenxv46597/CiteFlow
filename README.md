<div align="center">

# CiteFlow

**可溯源知识库与 Agent 任务工作台 · Grounded RAG & Agent Runtime Workbench**

[![Frontend CI](https://github.com/cenxv46597/CiteFlow/actions/workflows/frontend-ci.yml/badge.svg)](https://github.com/cenxv46597/CiteFlow/actions/workflows/frontend-ci.yml)
[![Backend contracts](https://github.com/cenxv46597/CiteFlow/actions/workflows/backend-contract-ci.yml/badge.svg)](https://github.com/cenxv46597/CiteFlow/actions/workflows/backend-contract-ci.yml)
[![PostgreSQL CI](https://github.com/cenxv46597/CiteFlow/actions/workflows/backend-postgres-ci.yml/badge.svg)](https://github.com/cenxv46597/CiteFlow/actions/workflows/backend-postgres-ci.yml)

[界面预览](#界面预览) · [5 分钟快速启动](#5-分钟快速启动) · [核心亮点](#核心亮点) · [真实基准评测](#真实基准评测) · [架构设计](docs/product/architecture.md)

</div>

**CiteFlow** 是一个面向企业制度与技术文档的**可溯源知识库问答工作台**，围绕**“不漏检、不编造、并发不写乱、结果可复盘”**构建全栈闭环：从文档结构化切块、PostgreSQL 双路混合检索、逐句原文核验与主动弃答，到受控多轮状态机、持久化向量缓存和离线回放评测。

Built with **Python 3.13 · FastAPI · PostgreSQL 17 · pgvector (HNSW + GIN) · SQLAlchemy 2.0 · SSE · React 19 · TypeScript**.

---

## 界面预览

### 1. 引用问答（左回答 + 右引文双栏对照 + 原文高亮）
左侧固定展示回答，右侧独立展示可溯源引文卡片（精确到文档名、文本块序号与原文 `[start_char, end_char)` 字符范围），支持一键勾选 **「开启重排（Top-20 → 精选）」**，点击即可展开完整来源段落并用暖黄高亮标出引文位置。

![引用问答双栏对照与原文高亮](docs/images/citeflow-answer-split.png)

### 2. 检索知识库（纯召回调试台，含双路融合得分与通道名次）
支持一键切换**向量检索**与**混合检索（向量＋词项）**，实时展示 RRF 融合得分、向量通道名次、词项通道名次与余弦距离，快速排查“到底是没找着资料，还是模型没答好”。

![检索知识库真实命中结果](docs/images/citeflow-search.png)

### 3. 文档管理（3 步引导 + 上传 + 筛选 + 索引状态）
直观展示「上传资料 → 切块与向量化 → 引用问答与检索」全流程；列表行清晰呈现每份 PDF / Markdown 的可检索状态徽章与切块入口。

![文档管理工作台](docs/images/citeflow-documents.png)

### 4. 更多工作台视图

| 登录工作空间 | 知识库管理 |
| :---: | :---: |
| ![登录页](docs/images/citeflow-login.png) | ![知识库列表](docs/images/citeflow-knowledge-bases.png) |

| 问答工作流（可断点恢复状态机） | 防幻觉主动弃答 |
| :---: | :---: |
| ![问答工作流](docs/images/citeflow-workflow.png) | ![防幻觉主动弃答](docs/images/citeflow-abstention.png) |

---

## 5 分钟快速启动

> **环境要求**：`Python 3.13` · `Node.js 24`（或 20+）· `Docker`（用于启动 PostgreSQL 17 + `pgvector`）· 可选：任意 OpenAI 兼容的 Embedding / Chat API Key（仅浏览/解析/跑契约测试时不需要）。

### 第 1 步：克隆仓库并安装依赖

**Windows (PowerShell)：**
```powershell
git clone https://github.com/cenxv46597/CiteFlow.git
cd CiteFlow

# 后端依赖
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --constraint backend\constraints-ci.txt -e .\backend[dev]

# 前端依赖
Set-Location frontend
npm ci --no-audit --no-fund
Set-Location ..
```

**macOS / Linux (Bash)：**
```bash
git clone https://github.com/cenxv46597/CiteFlow.git
cd CiteFlow

python3 -m venv .venv
.venv/bin/python -m pip install --constraint backend/constraints-ci.txt -e './backend[dev]'

(cd frontend && npm ci --no-audit --no-fund)
```

### 第 2 步：配置环境变量 `.env`

复制模板文件：
```powershell
# Windows PowerShell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }

# macOS / Linux
# cp -n .env.example .env
```

用编辑器打开 `.env`，按模板说明填写以下必填项（**请勿将 `.env` 提交到 Git**）：
- `EAAP_POSTGRES_PASSWORD`：自定义数据库口令（需与 `EAAP_DATABASE_URL` 中的口令保持一致）；
- `EAAP_DATABASE_URL`：PostgreSQL 连接串（指向 `127.0.0.1:5432/eaap`）；
- `EAAP_JWT_SECRET`：至少 32 字符的随机字符串；
- 如需体验**向量化 / 检索 / 问答**，再填入对应的 `EMBEDDING_*` 与 `GENERATION_*`（支持 DashScope、DeepSeek 等 OpenAI 兼容 HTTPS 接口）。

### 第 3 步：启动数据库、执行迁移并注册本地账号

仅在**全新环境**执行一次初始化：

```powershell
# 1. 启动 PostgreSQL 17 + pgvector 容器
docker compose -f compose.yaml up -d --wait db

# 2. 执行全部数据库迁移（含 HNSW + GIN 索引）
.\.venv\Scripts\python.exe -m alembic -c backend\alembic.ini upgrade head

# 3. 交互式注册本地登录账号（终端隐藏输入密码）
.\.venv\Scripts\python.exe -m app.auth.register_local --username demo_user
```

### 第 4 步：启动后端与前端

打开 **两个终端窗口**：

**窗口 1（后端 FastAPI）：**
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --no-access-log
```

**窗口 2（前端 Vite）：**
```powershell
Set-Location frontend
npm run dev
```

启动完成后访问：
- **工作台首页**：`http://127.0.0.1:5173`
- **API 文档**：`http://127.0.0.1:8000/docs`
- **健康检查**：`http://127.0.0.1:8000/health`（进程） / `http://127.0.0.1:8000/ready`（数据库）

### 第 5 步：跑通第一条完整流程

1. 使用第 3 步注册的账号登录 `http://127.0.0.1:5173`；
2. 创建 **工作空间** → 创建 **知识库**；
3. 在 **文档管理** 中上传示例文档 [demo-policy.md](docs/delivery/demo-policy.md)（或你自己的 `.txt` / `.md` / `.pdf`）；
4. 点开文档依次执行 **切块 → 向量化**，状态变为 **可检索**；
5. 从左侧栏进入 **检索知识库** 对比纯向量 vs 混合检索，再进入 **引用问答** 提问（复杂多文档题可勾选「开启重排（Top-20 → 精选）」），体验双栏回答与原文高亮。

### 常见问题排查（FAQ）

| 现象 | 原因与解决方法 |
| :--- | :--- |
| `docker compose up -d` 提示 `unknown shorthand flag: 'd'` | 本机 Docker CLI 版本较旧，先确认 Docker Desktop 已启动，或用 `docker start <容器名>` 启动已创建的数据库容器。 |
| `/ready` 返回 500 或连接失败 | 检查 `.env` 中 `EAAP_POSTGRES_PASSWORD` 与 `EAAP_DATABASE_URL` 口令是否一致，以及 `5432` 端口是否被本机其他 PostgreSQL 占用。 |
| 重复运行评测脚本怕浪费 Embedding 费用 | 项目内置 SQLite WAL 持久化向量缓存（默认 `.cache/embeddings.sqlite3`，已在 `.gitignore` 中），中断重跑自动命中缓存，零重复付费。 |
| 使用 `api.deepseek.com` 时生成被截断或重排降级 | DeepSeek 默认开启思考模式会占满 `max_tokens`；本项目已在流式与非流式通道中对官方域名显式关闭 `thinking`。 |

---

## 核心亮点

- **结构化切块与表格表头保持（`structure-v2`）**：识别章节标题树写入独立 `section_path`（面包屑）；遇到 Markdown 表格强制与标题分离成段、仅在整行换行处切分，大表跨块切分时自动将表头列名注入后续子块上下文，同时保持数据库正文切片 `[start_char, end_char)` 与原文 1:1 严格对齐。
- **PostgreSQL 双路混合检索（`pg_hybrid`）**：将 `pgvector` HNSW 向量索引与原生 GIN `tsvector` 倒排索引双路下推至存储层，使用 RRF（`k=60`）融合排序，并支持单文档多样性上限（`max_chunks_per_doc=2`）与文档有效期/替代版本隔离；另提供可选两阶段重排（`Top-20 → Rerank → Top-5`，故障时自动降级回原始排序）。
- **防幻觉引文核验与主动弃答**：服务端要求输出严格 JSON，并对每条引文做位置映射校验（兼容中文 PDF 词内硬换行与全半角标点差异，但改字/改数、孤立短词和纯数字伪造均严格拦截）；无足够依据时主动弃答。
- **受控 Agent 状态机与并发保护**：不依赖黑盒框架自研确定性任务流（`检索 → 检查点 → 生成 → 完成`），将大模型 / Embedding / MCP 调用严格置于数据库事务之外避免锁表；通过乐观锁 `version`、请求幂等回放与检查点恢复保障并发一致，并提供白名单 `stdio` MCP 工具受控降级。
- **流式观测与零重复付费缓存**：`/answers/stream` 与 `/agent-runs/stream` 通过 SSE 实时推送轨迹事件与 **TTFT** 耗时拆解；支持导出 SHA-256 签名 `ReplayTraceBundle` 离线回放验证，并内置 SQLite WAL 持久化向量缓存避免中断重复计费。

---

## 真实基准评测

全部评测基于 **上海交大苏州人工智能研究院开源 [`Bank RAG Benchmark`](https://github.com/sjtu-suzhou-ai-zhiwei-tech/bank-rag-benchmark)**（CC BY 4.0，**100 份**真实中文银行对公制度 PDF、**265 页**、**450 道**官方测试题），运行栈为 **PostgreSQL 17 + `pgvector` HNSW/GIN + `text-embedding-v4` + `deepseek-flash`**：

| 评测维度 | 核心结果 | 详细报告 |
| :--- | :--- | :--- |
| **450 题检索消融**（`structure-v2` + `pg_hybrid` + 单文档限 2 段 vs 基线粗切纯向量） | `Doc Coverage@5`：**`66.7% → 74.4%`** · `All-Docs R@5`：**`34.9% → 46.0%`** · PG P95：**`326.4 ms`** | [检索与问答排障报告](docs/evaluation/bank-rag-benchmark-live-2026-12.md) |
| **50 题线上 SSE 流式问答排障**（关闭默认思考模式 + 修复 PDF 词内硬换行误杀） | 有效核验回答率：**`7/50 (14.0%) → 43/50 (86.0%)`** · 首字 **TTFT P95**：**`3,180 ms → 742 ms`** · 误杀率 **`68% → 4%`** | [检索与问答排障报告](docs/evaluation/bank-rag-benchmark-live-2026-12.md) |
| **50 题对照官方参考答案三档核对**（严口径独立 LLM-as-a-Judge） | **完全正确 `33/50 (66.0%，占已作答 71.7%)`** · 部分正确 `9/50 (18.0%)` · 错误仅 **`4/50 (8.0%)`** | [端到端正确率报告](docs/evaluation/bank-rag-answer-correctness-2026-12.md) |
| **50 题两阶段重排消融**（`Top-20 → deepseek-flash Rerank → Top-5`） | `Doc Coverage@5`：**`69.7% → 74.2% (+4.5 pp)`** · `All-Docs R@5`：**`44.0% → 50.0% (+6.0 pp)`** · 延迟约 `+0.9s` | [重排消融报告](docs/evaluation/bank-rag-rerank-ablation-2026-12.md) |
| **450 题固定 K 曲线 vs 动态截断**（零费用复用缓存） | 确认 **`K=5` 为性价比拐点**（`Any-Doc 98.0%` / `Coverage 72.8%`），`K=8→10` 每段仅增 `+0.8 pp` | [动态截断与 K 曲线报告](docs/evaluation/bank-rag-adaptive-k-450-2026-12.md) |

> 另有仓库内置 **160 题分层消融与 12,000 块规模压测**（[报告](docs/evaluation/citeflow-ablation-benchmark-2026-12.md)），可零外部 API 费用一键复现。

---

## 目录结构

```text
backend/app/
  agents/             有界 Agent 循环、工具注册表、算术沙箱与 MCP 受控 Fallback
  api/                HTTP 与 SSE (/answers/stream, /agent-runs/stream) 路由契约
  auth/               Cookie/JWT 身份认证与 Workspace 权限隔离
  conversations/      乐观锁多轮状态机、结构化待补条件与幂等回放
  db/ & alembic/      SQLAlchemy 2.0 模型与 HNSW + GIN 索引迁移
  evaluation/         字符区间检索评测、答案核验与 Trace 离线回放
  knowledge/          文档入库、structure-v2 切块、pg_hybrid、动态截断与引文核验
  mcp_tools/          白名单本地 stdio MCP 客户端与服务端证据校验
  observability/      HTTP Trace 中间件、SSE 流编排与 TTFT 耗时拆解
  providers/          兼容 OpenAI 的向量/生成/重排适配器与 SQLite WAL 持久缓存
  workflows/          租约检查点问答工作流与有限恢复
frontend/src/         React 19 + TypeScript 工作台与 SSE 流解析器
docs/
  images/             README 界面截图
  evaluation/         所有真实基准评测与消融报告（含 JSON 明细）
  product/            架构设计、快速开始与验证说明
  adr/                架构决策记录 (0001..0033)
```

---

## 自动化测试与复现

无需配置外部模型或数据库，即可运行全部核心测试：

```powershell
# 1. 后端 274 项隔离 HTTP / 安全契约测试
.\.venv\Scripts\python.exe -I backend\scripts\run_contract_tests.py

# 2. 核心算法单元测试（结构切块与跨块表头、引文防伪、混合检索、动态截断、SSE、回放、持久缓存）
.\.venv\Scripts\python.exe -m pytest backend/tests/test_chunking.py backend/tests/test_structure_chunking_and_grounding.py backend/tests/test_hybrid.py backend/tests/test_pg_hybrid_and_lifecycle.py backend/tests/test_adaptive_selection.py backend/tests/test_sse_trace_and_fallback.py backend/tests/test_trace_replay.py backend/tests/test_embedding_cache.py -q

# 3. 零费用复现 160 题分层消融与 12,000 块规模压测
.\.venv\Scripts\python.exe backend\scripts\run_citeflow_benchmark.py

# 4. 前端全套单测（39 文件 1,387 项）与 TypeScript 生产构建检查
Set-Location frontend
.\.venv\Scripts\python.exe -I scripts\check.py all
```

更多说明请参阅：[本地快速开始](docs/product/getting-started.md) · [架构设计](docs/product/architecture.md) · [验证与回放](docs/product/verification.md)。
