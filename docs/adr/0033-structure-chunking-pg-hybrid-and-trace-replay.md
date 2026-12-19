# ADR 0033：结构感知面包屑切块、PostgreSQL 双路索引下推与 SSE Trace 回放底座

## 背景与工程痛点

1. **固定字符切块（`character-v1`）语义断裂**：无差别按固定长度切分文档会劈碎多维 Markdown 核销表格，且使子条款丢失上级章节标题（如仅剩“上述标准上浮 20%”而丢失“华东一区差旅标准”），若直接往 `content` 拼接标题字符串又会破坏数据库 `char_length(content) = end_char - start_char` 约束及原文偏移高亮。
2. **内存 BM25 检索容量瓶颈**：旧版 `hybrid` 将知识库全部文本块流式拉入 Python 进程分词计算 BM25，硬编码 `MAX_HYBRID_CHUNKS = 2000`，知识库增长至万级块时既触发 `422` 容量拒绝，又产生线性增长的分词 CPU 与内存开销。
3. **同步整包阻塞与缺少回放回归**：多步 Agent 调用与回答生成缺乏首 Token 延迟（TTFT）可观测性、MCP 进程异常降级策略及离线确定性回放校验。

## 决策

1. **原文切片与章节面包屑解耦（`structure-v2`）**：
   - 在 `chunks` 表新增独立 `section_path` 列保存解析出的标题层级树（如 `差旅制度 > 第三章 住宿标准 > 3.2 一线城市`），同时对表格行与代码块实施边界保护；
   - `chunks.content` 严格保持原始解析文本的精确切片 `text[start_char:end_char]`，而向量编码与全文倒排索引对 `section_path + content` 联合编码（`tsvector` 中面包屑赋 `A` 权重，正文赋 `B` 权重）。
2. **PostgreSQL 双路索引下推（`pg_hybrid`）与文档生命周期隔离**：
   - 新增 `pgvector` **HNSW 索引**（`ix_chunks_embedding_hnsw`）与原生 PostgreSQL **GIN 全文倒排索引**（`ix_chunks_search_tsv`，无需额外第三方中文分词 C 扩展即可索引确定性二元组与技术标识符）；
   - `pg_hybrid` 在数据库内独立召回稠密 Top-20 与稀疏 `ts_rank_cd` Top-20 后在服务层做 RRF（`k=60`）融合，单次请求传输行数恒定 ≤ 40 行，解除 2,000 块容量上限；
   - `documents` 表新增 `expires_at` 与 `superseded_by_id`，检索作用域默认自动隔离过期或已被替代的旧版制度，并在空命中时显式标记 `expired_or_superseded`。
3. **流式 `TraceEvent`、受控 Fallback 与离线 Replay**：
   - 新增 `/answers/stream` 与 `/agent-runs/stream` SSE 接口，逐帧输出检索、决策、工具调用、增量 Token、流尾确定性引文核验（拦截孤立数字/双字短词伪匹配，还原跨行 PDF 偏移）及含 `ttft_ms` 的分段延迟；
   - `FallbackSearchTool` 仅对 `mcp_timeout` / `mcp_service_error` 等通道故障降级至本地索引，严禁对 `mcp_evidence_invalid` 等安全/契约错误静默降级；
   - 每次流式执行可生成带 SHA-256 完整性签名的 `ReplayTraceBundle`，由 `app/evaluation/replay.py` 离线重放并输出回归 Scorecard。
