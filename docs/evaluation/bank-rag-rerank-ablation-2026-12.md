# Bank RAG Benchmark 两阶段重排（Top-20 → Rerank → Top-5）消融报告

- **数据集**：上海交大苏州人工智能研究院开源 `Bank RAG Benchmark`（100 份真实银行制度 PDF，分层抽样 `n = 50` 题，5 类各 10 题）
- **运行栈**：PostgreSQL 17 (`pgvector` HNSW + GIN) · `text-embedding-v4`（缓存命中 100，新增付费向量 0） · `deepseek-flash` 重排（调用 50 次）

| 方案 | Any-Doc Hit@5 | Doc Coverage@5 | All-Docs R@5 | MRR@5 | P50 / P95 耗时 | 重排状态 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline（`pg_hybrid` + `div=2`，无重排）** | 96.0% | 69.7% | 44.0% | 0.837 | 1469.3 / 1672.6 ms | disabled |
| **Two-Stage（`Top-20` → Rerank → `Top-5`）** | **98.0%** | **74.2%** | **50.0%** | **0.874** | 2395.4 / 2542.7 ms | `{'applied': 50}` |
| **变化（Δ）** | **+2.0 pp** | **+4.5 pp** | **+6.0 pp** | **+0.037** | — | — |
