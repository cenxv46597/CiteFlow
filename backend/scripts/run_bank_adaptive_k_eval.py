"""零 API 费用（100% 复用本地向量缓存）在 450 道 Bank RAG 官方题上评测：
1. 固定 K 曲线（K = 1, 2, 3, 5, 8, 10）
2. 动态相关性分数截断（Score Ratio + Score Gap）
3. 问句复杂度路由 + 动态分数截断（全策略组合）
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

BACKEND = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND.parent
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.core.config import Settings
from app.db.models import KnowledgeBase
from app.knowledge.adaptive_selection import select_dynamic_cutoff
from app.knowledge.retrieval import SearchHit, search_knowledge_base
from app.providers.compatible_embeddings import OpenAICompatibleEmbeddingProvider
from scripts.run_bank_rag_benchmark import DEFAULT_DATASET_DIR, doc_code_of, load_bank_test_cases
from scripts.run_bank_rerank_ablation import BudgetedCacheOnlyEmbeddingProvider, KB_NAME

REPORT_JSON = REPO_ROOT / "docs" / "evaluation" / "bank-rag-adaptive-k-450-2026-12.json"
REPORT_MD = REPO_ROOT / "docs" / "evaluation" / "bank-rag-adaptive-k-450-2026-12.md"


def score_selection(selected: list[SearchHit], target_codes: tuple[str, ...]) -> tuple[float, float, float]:
    target_set = set(target_codes)
    codes: list[str] = []
    for h in selected:
        c = doc_code_of(h.document_name)
        if c not in codes:
            codes.append(c)
    hit_set = set(codes) & target_set
    any_hit = 1.0 if hit_set else 0.0
    cov = len(hit_set) / len(target_set)
    all_hit = 1.0 if len(hit_set) == len(target_set) else 0.0
    return any_hit, cov, all_hit


def summarize(name: str, rows: list[tuple[int, float, float, float]], reasons: dict[str, int] | None = None) -> dict:
    n = len(rows)
    avg_k = statistics.mean(r[0] for r in rows)
    any_h = statistics.mean(r[1] for r in rows)
    cov = statistics.mean(r[2] for r in rows)
    all_h = statistics.mean(r[3] for r in rows)
    return {
        "strategy": name,
        "cases": n,
        "avg_k": round(avg_k, 2),
        "any_doc_hit": round(any_h, 4),
        "doc_coverage": round(cov, 4),
        "all_docs_recall": round(all_h, 4),
        "cov_per_chunk": round(cov / avg_k, 4) if avg_k > 0 else 0.0,
        "cutoff_reasons": reasons or {},
    }


def main() -> int:
    s = Settings()
    cases = load_bank_test_cases(DEFAULT_DATASET_DIR / "bank-rag-benchmark-test-cases.xlsx")
    raw_emb = OpenAICompatibleEmbeddingProvider(
        base_url=s.embedding_base_url,
        api_key=s.embedding_api_key,
        model=s.embedding_model,
        dimensions=s.embedding_dimensions,
        batch_size=s.embedding_batch_size,
        timeout_seconds=s.embedding_timeout_seconds,
        total_timeout_seconds=s.embedding_total_timeout_seconds,
    )
    emb = BudgetedCacheOnlyEmbeddingProvider(raw_emb, REPO_ROOT / ".cache" / "embeddings.sqlite3", max_paid=0)

    eng = create_engine(s.database_url)
    pools: list[tuple[str, tuple[str, ...], list[SearchHit]]] = []
    with Session(eng) as sess:
        kb = sess.scalar(select(KnowledgeBase).where(KnowledgeBase.name == KB_NAME))
        if kb is None:
            raise RuntimeError(f"未找到知识库：{KB_NAME}")
        ws_id, kb_id = kb.workspace_id, kb.id
        sess.rollback()
        for i, case in enumerate(cases, 1):
            res = search_knowledge_base(
                sess, emb, ws_id, kb_id, case.question,
                top_k=10, strategy="hybrid", max_chunks_per_doc=2,
            )
            pools.append((case.question, case.target_codes, list(res.results)))
            if i % 150 == 0 or i == len(cases):
                print(f"已检索 {i}/{len(cases)} 题（paid_embeddings={emb.paid_texts}）")

    results: list[dict] = []
    for k in (1, 2, 3, 5, 8, 10):
        rows = [(min(k, len(hits)), *score_selection(hits[:k], targets)) for _, targets, hits in pools]
        results.append(summarize(f"固定 Top-{k}", rows))

    configs = [
        ("动态截断 (ratio=0.75, max=8)", dict(min_k=2, max_k=8, score_ratio=0.75, max_gap_drop=0.25, query=None)),
        ("动态截断 (ratio=0.65, max=8)", dict(min_k=2, max_k=8, score_ratio=0.65, max_gap_drop=0.25, query=None)),
        ("动态截断 (ratio=0.55, max=8)", dict(min_k=2, max_k=8, score_ratio=0.55, max_gap_drop=0.25, query=None)),
        ("动态路由+截断 (ratio=0.65)", dict(min_k=2, max_k=8, score_ratio=0.65, max_gap_drop=0.25, query="__USE__")),
        ("动态路由+截断 (ratio=0.55)", dict(min_k=2, max_k=8, score_ratio=0.55, max_gap_drop=0.25, query="__USE__")),
    ]
    for label, cfg in configs:
        rows = []
        reasons: dict[str, int] = defaultdict(int)
        for q, targets, hits in pools:
            kw = dict(cfg)
            kw["query"] = q if kw["query"] == "__USE__" else None
            sel, tr = select_dynamic_cutoff(hits, **kw)
            reasons[tr.cutoff_reason] += 1
            rows.append((len(sel), *score_selection(sel, targets)))
        results.append(summarize(label, rows, dict(reasons)))

    REPORT_JSON.write_text(json.dumps({
        "dataset": "Bank RAG Benchmark (100 PDFs, n=450)",
        "paid_embeddings": emb.paid_texts,
        "cache_hits": emb.cache_hits,
        "results": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Bank RAG Benchmark（n = 450）固定 K 曲线 vs 动态分数截断评测",
        "",
        f"- **语料**：`银行制度真实测试库（100份）`（`structure-v2` + `pg_hybrid` + `max_chunks_per_doc=2`）",
        f"- **费用**：本地向量缓存命中 `{emb.cache_hits}/450`，**`paid_embeddings = {emb.paid_texts}`（0 费用）**",
        "",
        "| 策略 | 平均段数 (Avg K) | Any-Doc Hit | Doc Coverage | All-Docs Recall | **每段覆盖率 (Cov/K)** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| {r['strategy']} | **{r['avg_k']:.2f}** | {r['any_doc_hit']:.1%} | "
            f"**{r['doc_coverage']:.1%}** | {r['all_docs_recall']:.1%} | {r['cov_per_chunk']:.1%} |"
        )
    md = "\n".join(lines) + "\n"
    REPORT_MD.write_text(md, encoding="utf-8")
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
