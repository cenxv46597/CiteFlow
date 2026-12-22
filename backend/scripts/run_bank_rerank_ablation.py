"""在真实 PostgreSQL 17 (银行制度真实测试库 100 份 PDF) 上运行两阶段重排（Top-20 → Rerank → Top-5）消融实测。

严格边界：
1. 只读查询已入库的 `银行制度真实测试库（100份）`（绝不修改或删除业务数据）；
2. 复用本地 `.cache/embeddings.sqlite3` 向量缓存，严格限制付费向量调用上限；
3. 内置重排模型调用熔断上限，绝不打印任何 API Key、口令或私有地址。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter
from uuid import UUID

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

BACKEND = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND.parent
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.core.config import Settings
from app.db.models import KnowledgeBase
from app.knowledge.retrieval import search_knowledge_base
from app.knowledge.search_pipeline import search_with_reranking
from app.providers.compatible_embeddings import OpenAICompatibleEmbeddingProvider
from app.providers.compatible_reranking import CompatibleRerankProvider
from app.providers.embedding_cache import PersistentEmbeddingCache
from app.providers.reranking import RerankInputError
from scripts.run_bank_rag_benchmark import (
    BankTestCase,
    DEFAULT_DATASET_DIR,
    doc_code_of,
    load_bank_test_cases,
    percentile,
    select_stratified_qa_cases,
)

KB_NAME = "银行制度真实测试库（100份）"
REPORT_JSON = REPO_ROOT / "docs" / "evaluation" / "bank-rag-rerank-ablation-2026-12.json"
REPORT_MD = REPO_ROOT / "docs" / "evaluation" / "bank-rag-rerank-ablation-2026-12.md"


class BudgetedCacheOnlyEmbeddingProvider:
    def __init__(self, raw: OpenAICompatibleEmbeddingProvider, cache_path: Path, max_paid: int = 50):
        self._raw = raw
        self.profile = raw.profile
        self._cache = PersistentEmbeddingCache(cache_path)
        self._max_paid = max_paid
        self.cache_hits = 0
        self.paid_texts = 0

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        cached = self._cache.get_many(self.profile, texts)
        missing = [t for t in dict.fromkeys(texts) if t not in cached]
        if missing:
            if self.paid_texts + len(missing) > self._max_paid:
                raise RuntimeError(f"超出向量调用预算：{self.paid_texts + len(missing)} > {self._max_paid}")
            vectors = self._raw.embed_texts(missing)
            self._cache.put_many(self.profile, dict(zip(missing, vectors, strict=True)))
            self.paid_texts += len(missing)
            cached = self._cache.get_many(self.profile, texts)
        out = []
        for t in texts:
            vec = cached.get(t)
            if vec is None:
                raise RuntimeError("向量缓存未命中")
            self.cache_hits += 1
            out.append(vec)
        return out


class BudgetedRerankProvider:
    def __init__(self, raw: CompatibleRerankProvider, max_calls: int):
        self._raw = raw
        self._max_calls = max_calls
        self.calls = 0

    def rerank(self, question: str, candidates):
        if self.calls >= self._max_calls:
            raise RuntimeError(f"超出重排调用预算：{self._max_calls}")
        self.calls += 1
        return self._raw.rerank(question, candidates)


def evaluate_arm(
    session: Session,
    emb_provider: BudgetedCacheOnlyEmbeddingProvider,
    rerank_provider: BudgetedRerankProvider | None,
    ws_id: UUID,
    kb_id: UUID,
    cases: list[BankTestCase],
    *,
    label: str,
    rerank: bool,
    candidate_k: int,
    max_chunks_per_doc: int | None,
) -> dict:
    any_hit_5 = 0
    full_recall_5 = 0
    coverage_5_sum = 0.0
    mrr_5_sum = 0.0
    latencies_ms: list[float] = []
    status_counts: dict[str, int] = defaultdict(int)
    degraded_reasons: dict[str, int] = defaultdict(int)
    cat_totals: dict[str, int] = defaultdict(int)
    cat_cov_5: dict[str, float] = defaultdict(float)

    for idx, case in enumerate(cases, 1):
        t0 = perf_counter()
        try:
            if rerank:
                assert rerank_provider is not None
                res = search_with_reranking(
                    session,
                    emb_provider,
                    ws_id,
                    kb_id,
                    case.question,
                    top_k=5,
                    strategy="hybrid",
                    rerank=True,
                    candidate_k=candidate_k,
                    rerank_provider=rerank_provider,
                    max_chunks_per_doc=max_chunks_per_doc,
                )
                trace = res.reranking
                if trace is not None:
                    status_counts[trace.status] += 1
                    if trace.reason:
                        degraded_reasons[trace.reason] += 1
                else:
                    status_counts["none"] += 1
            else:
                res = search_knowledge_base(
                    session,
                    emb_provider,
                    ws_id,
                    kb_id,
                    case.question,
                    top_k=5,
                    strategy="hybrid",
                    max_chunks_per_doc=max_chunks_per_doc,
                )
                status_counts["disabled"] += 1
        except RerankInputError:
            status_counts["input_limit_fallback"] += 1
            res = search_knowledge_base(
                session,
                emb_provider,
                ws_id,
                kb_id,
                case.question,
                top_k=5,
                strategy="hybrid",
                max_chunks_per_doc=max_chunks_per_doc,
            )
        latencies_ms.append((perf_counter() - t0) * 1000)

        top5_codes: list[str] = []
        for hit in res.results[:5]:
            code = doc_code_of(hit.document_name)
            if code not in top5_codes:
                top5_codes.append(code)

        target_set = set(case.target_codes)
        hit5_set = set(top5_codes) & target_set
        cov5 = len(hit5_set) / len(target_set)
        coverage_5_sum += cov5
        cat_totals[case.category] += 1
        cat_cov_5[case.category] += cov5
        if hit5_set:
            any_hit_5 += 1
            first_rank = next(
                rank for rank, hit in enumerate(res.results[:5], 1)
                if doc_code_of(hit.document_name) in target_set
            )
            mrr_5_sum += 1.0 / first_rank
        if len(hit5_set) == len(target_set):
            full_recall_5 += 1

        if idx % 10 == 0 or idx == len(cases):
            print(f"[{label}] {idx}/{len(cases)} 完成 | 当前 Cov@5={coverage_5_sum/idx:.1%} | All@5={full_recall_5/idx:.1%}")

    n = len(cases)
    sorted_lat = sorted(latencies_ms)
    return {
        "label": label,
        "total_cases": n,
        "rerank": rerank,
        "candidate_k": candidate_k if rerank else 5,
        "max_chunks_per_doc": max_chunks_per_doc,
        "any_doc_hit_at_5": round(any_hit_5 / n, 4),
        "doc_coverage_at_5": round(coverage_5_sum / n, 4),
        "all_target_docs_recall_at_5": round(full_recall_5 / n, 4),
        "mrr_at_5": round(mrr_5_sum / n, 4),
        "latency_p50_ms": round(percentile(sorted_lat, 0.50), 1),
        "latency_p95_ms": round(percentile(sorted_lat, 0.95), 1),
        "latency_mean_ms": round(statistics.mean(latencies_ms), 1),
        "status_counts": dict(status_counts),
        "degraded_reasons": dict(degraded_reasons),
        "by_category": {
            cat: {"count": total, "doc_coverage_at_5": round(cat_cov_5[cat] / total, 4)}
            for cat, total in sorted(cat_totals.items())
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-category", type=int, default=10)
    parser.add_argument("--candidate-k", type=int, default=20)
    args = parser.parse_args()

    s = Settings()
    if not s.database_url or not s.embedding_base_url or not s.embedding_api_key:
        raise RuntimeError("请先配置数据库与向量服务")
    if not s.generation_base_url or not s.generation_api_key or not s.generation_model:
        raise RuntimeError("请先配置生成/重排模型服务")

    xlsx_path = DEFAULT_DATASET_DIR / "bank-rag-benchmark-test-cases.xlsx"
    cases = select_stratified_qa_cases(load_bank_test_cases(xlsx_path), per_category=args.per_category)
    print(f"已加载分层抽样测试集：{len(cases)} 题（5 类各 {args.per_category} 题）")

    raw_emb = OpenAICompatibleEmbeddingProvider(
        base_url=s.embedding_base_url,
        api_key=s.embedding_api_key,
        model=s.embedding_model,
        dimensions=s.embedding_dimensions,
        batch_size=s.embedding_batch_size,
        timeout_seconds=s.embedding_timeout_seconds,
        total_timeout_seconds=s.embedding_total_timeout_seconds,
    )
    emb = BudgetedCacheOnlyEmbeddingProvider(raw_emb, REPO_ROOT / ".cache" / "embeddings.sqlite3", max_paid=60)

    raw_rerank = CompatibleRerankProvider(
        base_url=s.generation_base_url,
        api_key=s.generation_api_key,
        model=s.generation_model,
        timeout_seconds=s.rerank_timeout_seconds,
        total_timeout_seconds=s.rerank_total_timeout_seconds,
        max_tokens=s.rerank_max_tokens,
    )
    rerank_provider = BudgetedRerankProvider(raw_rerank, max_calls=len(cases) + 5)

    eng = create_engine(s.database_url)
    with Session(eng) as sess:
        kb = sess.scalar(select(KnowledgeBase).where(KnowledgeBase.name == KB_NAME))
        if kb is None:
            raise RuntimeError(f"未找到知识库：{KB_NAME}")
        ws_id, kb_id = kb.workspace_id, kb.id
        sess.rollback()

        baseline = evaluate_arm(
            sess, emb, None, ws_id, kb_id, cases,
            label="baseline_hybrid_div2",
            rerank=False, candidate_k=5, max_chunks_per_doc=2,
        )
        reranked = evaluate_arm(
            sess, emb, rerank_provider, ws_id, kb_id, cases,
            label="rerank_top20_div2",
            rerank=True, candidate_k=args.candidate_k, max_chunks_per_doc=2,
        )

    summary = {
        "dataset": "Bank RAG Benchmark (100 PDFs, stratified sample)",
        "total_cases": len(cases),
        "paid_embeddings": emb.paid_texts,
        "cache_hits": emb.cache_hits,
        "rerank_calls": rerank_provider.calls,
        "baseline": baseline,
        "reranked": reranked,
    }
    REPORT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    d_cov = (reranked["doc_coverage_at_5"] - baseline["doc_coverage_at_5"]) * 100
    d_all = (reranked["all_target_docs_recall_at_5"] - baseline["all_target_docs_recall_at_5"]) * 100
    d_any = (reranked["any_doc_hit_at_5"] - baseline["any_doc_hit_at_5"]) * 100
    d_mrr = reranked["mrr_at_5"] - baseline["mrr_at_5"]

    md = f"""# Bank RAG Benchmark 两阶段重排（Top-{args.candidate_k} → Rerank → Top-5）消融报告

- **数据集**：上海交大苏州人工智能研究院开源 `Bank RAG Benchmark`（100 份真实银行制度 PDF，分层抽样 `n = {len(cases)}` 题，5 类各 {args.per_category} 题）
- **运行栈**：PostgreSQL 17 (`pgvector` HNSW + GIN) · `text-embedding-v4`（缓存命中 {emb.cache_hits}，新增付费向量 {emb.paid_texts}） · `deepseek-flash` 重排（调用 {rerank_provider.calls} 次）

| 方案 | Any-Doc Hit@5 | Doc Coverage@5 | All-Docs R@5 | MRR@5 | P50 / P95 耗时 | 重排状态 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline（`pg_hybrid` + `div=2`，无重排）** | {baseline['any_doc_hit_at_5']:.1%} | {baseline['doc_coverage_at_5']:.1%} | {baseline['all_target_docs_recall_at_5']:.1%} | {baseline['mrr_at_5']:.3f} | {baseline['latency_p50_ms']} / {baseline['latency_p95_ms']} ms | disabled |
| **Two-Stage（`Top-{args.candidate_k}` → Rerank → `Top-5`）** | **{reranked['any_doc_hit_at_5']:.1%}** | **{reranked['doc_coverage_at_5']:.1%}** | **{reranked['all_target_docs_recall_at_5']:.1%}** | **{reranked['mrr_at_5']:.3f}** | {reranked['latency_p50_ms']} / {reranked['latency_p95_ms']} ms | `{reranked['status_counts']}` |
| **变化（Δ）** | **{d_any:+.1f} pp** | **{d_cov:+.1f} pp** | **{d_all:+.1f} pp** | **{d_mrr:+.3f}** | — | — |
"""
    REPORT_MD.write_text(md, encoding="utf-8")
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
