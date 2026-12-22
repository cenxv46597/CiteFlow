"""对 Bank RAG Benchmark（n=50 分层抽样）执行端到端答案正确率三档核对（对照官方参考答案）。

三档判定标准（由 LLM-as-a-Judge 在 temperature=0 下严格对照官方 reference_answer 评分）：
- correct   （完全正确）：核心结论与关键前提/例外与参考答案一致，无事实错误或关键遗漏；
- partial   （部分正确）：主要方向正确且未编造，但遗漏了部分补充条件、文档细节或次要子问；
- incorrect （错误）：核心结论错误、将废止规则当现行规则，或与参考答案矛盾。

说明：仅对已作答且通过引文核验的回答评分；弃答、引文拦截、生成失败分别单独计数，绝不混入分母粉饰。
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

BACKEND = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND.parent
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.core.config import Settings
from app.db.models import KnowledgeBase
from app.knowledge.answers import answer_from_hits
from app.knowledge.retrieval import search_knowledge_base
from app.providers.compatible_chat import CompatibleJsonChatClient
from app.providers.compatible_embeddings import OpenAICompatibleEmbeddingProvider
from app.providers.compatible_generation import OpenAICompatibleGenerationProvider
from scripts.run_bank_rag_benchmark import (
    DEFAULT_DATASET_DIR,
    doc_code_of,
    load_bank_test_cases,
    select_stratified_qa_cases,
)
from scripts.run_bank_rerank_ablation import BudgetedCacheOnlyEmbeddingProvider, KB_NAME

REPORT_JSON = REPO_ROOT / "docs" / "evaluation" / "bank-rag-answer-correctness-2026-12.json"
REPORT_MD = REPO_ROOT / "docs" / "evaluation" / "bank-rag-answer-correctness-2026-12.md"

JUDGE_PROMPT = """你是严谨的银行制度问答评测裁判。请把【模型回答】与【官方参考答案】逐条比对，只输出一个 JSON 对象：
{"verdict": "correct" | "partial" | "incorrect", "reason": "一句话说明原因（<=60字）"}

判定规则（宁严勿宽）：
- correct：核心结论、必备条件、关键限制/例外与官方参考答案基本一致，无错误或关键遗漏（表述不同但意思等价算 correct）。
- partial：主要结论大致正确，但遗漏了部分补充规定、例外条款、数字/审批角色或某个子问题，未造成核心结论反转。
- incorrect：核心结论错误、与官方参考答案矛盾、把废止/未生效版本当现行规定，或答非所问。
只输出 JSON，不要输出任何额外文字。"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-category", type=int, default=10, help="5 类每类抽样题数（默认 10，共 50 题）")
    args = parser.parse_args()

    s = Settings()
    cases = select_stratified_qa_cases(
        load_bank_test_cases(DEFAULT_DATASET_DIR / "bank-rag-benchmark-test-cases.xlsx"),
        per_category=args.per_category,
    )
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
    gen = OpenAICompatibleGenerationProvider(
        base_url=s.generation_base_url,
        api_key=s.generation_api_key,
        model=s.generation_model,
        timeout_seconds=s.generation_timeout_seconds,
        total_timeout_seconds=s.generation_total_timeout_seconds,
        max_tokens=s.generation_max_tokens,
    )
    judge = CompatibleJsonChatClient(
        base_url=s.generation_base_url,
        api_key=s.generation_api_key,
        model=s.generation_model,
        timeout_seconds=30,
        total_timeout_seconds=45,
        max_tokens=256,
    )

    eng = create_engine(s.database_url)
    records: list[dict] = []
    outcome_counts: Counter[str] = Counter()
    verdict_counts: Counter[str] = Counter()
    by_cat: dict[str, Counter[str]] = defaultdict(Counter)

    with Session(eng) as sess:
        kb = sess.scalar(select(KnowledgeBase).where(KnowledgeBase.name == KB_NAME))
        if kb is None:
            raise RuntimeError(f"未找到知识库：{KB_NAME}")
        ws_id, kb_id = kb.workspace_id, kb.id
        sess.rollback()

        for i, case in enumerate(cases, 1):
            rec: dict = {
                "case_id": case.case_id,
                "category": case.category,
                "target_codes": list(case.target_codes),
            }
            try:
                sr = search_knowledge_base(
                    sess,
                    emb,
                    ws_id,
                    kb_id,
                    case.question,
                    top_k=5,
                    strategy="hybrid",
                    max_chunks_per_doc=2,
                )
                ans = answer_from_hits(gen, case.question, sr.results)
            except Exception as exc:
                err_name = type(exc).__name__
                rec["outcome"] = "failed"
                rec["error_type"] = err_name
                outcome_counts["failed"] += 1
                by_cat[case.category]["failed"] += 1
                records.append(rec)
                print(f"[{i}/{len(cases)}] {case.case_id} ({case.category}) FAILED: {err_name}")
                continue

            if ans.abstained:
                rec["outcome"] = "abstained"
                outcome_counts["abstained"] += 1
                by_cat[case.category]["abstained"] += 1
                records.append(rec)
                print(f"[{i}/{len(cases)}] {case.case_id} ({case.category}) ABSTAINED")
                continue

            cited_codes = list(dict.fromkeys(doc_code_of(c.document_name) for c in ans.citations))
            target_set = set(case.target_codes)
            cited_set = set(cited_codes)
            any_target = bool(cited_set & target_set)
            all_target = target_set <= cited_set

            try:
                jres = judge.complete(
                    JUDGE_PROMPT,
                    {
                        "question": case.question,
                        "reference_answer": case.reference_answer,
                        "model_answer": ans.answer,
                    },
                    temperature=0,
                )
                verdict = str(jres.content.get("verdict", "")).strip()
                if verdict not in ("correct", "partial", "incorrect"):
                    verdict = "judge_invalid"
                reason = str(jres.content.get("reason", ""))[:100]
            except Exception as exc:
                verdict = "judge_error"
                reason = type(exc).__name__

            rec.update({
                "outcome": "answered",
                "cited_codes": cited_codes,
                "cited_any_target": any_target,
                "cited_all_targets": all_target,
                "verdict": verdict,
                "judge_reason": reason,
                "answer_preview": ans.answer[:180],
            })
            outcome_counts["answered"] += 1
            verdict_counts[verdict] += 1
            by_cat[case.category][verdict] += 1
            records.append(rec)

            if i % 10 == 0 or i == len(cases):
                print(
                    f"[{i}/{len(cases)}] 已作答={outcome_counts['answered']} | "
                    f"完全正确={verdict_counts['correct']} | 部分正确={verdict_counts['partial']} | "
                    f"错误={verdict_counts['incorrect']} | 弃答={outcome_counts['abstained']} | 失败={outcome_counts['failed']}"
                )

    n = len(cases)
    answered = outcome_counts["answered"]
    summary = {
        "dataset": "Bank RAG Benchmark (100 PDFs, stratified sample)",
        "total_cases": n,
        "paid_embeddings": emb.paid_texts,
        "cache_hits": emb.cache_hits,
        "outcome_counts": dict(outcome_counts),
        "verdict_counts": dict(verdict_counts),
        "by_category": {cat: dict(cnt) for cat, cnt in sorted(by_cat.items())},
        "cited_any_target_count": sum(1 for r in records if r.get("cited_any_target")),
        "cited_all_targets_count": sum(1 for r in records if r.get("cited_all_targets")),
        "records": records,
    }
    REPORT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    c_ok = verdict_counts["correct"]
    c_part = verdict_counts["partial"]
    c_bad = verdict_counts["incorrect"]
    c_any = summary["cited_any_target_count"]
    c_all = summary["cited_all_targets_count"]

    lines = [
        f"# Bank RAG Benchmark（n = {n}）端到端答案正确率三档核对报告",
        "",
        f"- **运行栈**：`structure-v2` + `pg_hybrid` + `max_chunks_per_doc=2` + `Top-5` · `deepseek-flash` 生成与裁判（`temperature=0`）",
        f"- **费用**：本地向量缓存命中 `{emb.cache_hits}/{n}`，**`paid_embeddings = {emb.paid_texts}`**",
        "",
        "## 总体结果（严口径：分母为全部 50 题 / 已作答题目分别列出）",
        "",
        "| 维度 | 数量 | 占全部 50 题 | 占已作答题目 |",
        "| :--- | :---: | :---: | :---: |",
        f"| **完全正确（correct）** | **{c_ok}** | **{c_ok/n:.1%}** | **{c_ok/answered:.1%}** |" if answered else "| 完全正确 | 0 | 0.0% | - |",
        f"| **部分正确（partial，主干对但漏补充/例外）** | **{c_part}** | **{c_part/n:.1%}** | **{c_part/answered:.1%}** |" if answered else "| 部分正确 | 0 | 0.0% | - |",
        f"| **错误（incorrect）** | **{c_bad}** | **{c_bad/n:.1%}** | **{c_bad/answered:.1%}** |" if answered else "| 错误 | 0 | 0.0% | - |",
        f"| 主动弃答（abstained） | {outcome_counts['abstained']} | {outcome_counts['abstained']/n:.1%} | — |",
        f"| 失败/拦截（failed） | {outcome_counts['failed']} | {outcome_counts['failed']/n:.1%} | — |",
        "",
        f"- **已作答引文命中情况**：至少命中 1 份目标 PDF **`{c_any}/{answered}`**（{c_any/answered:.1%}）；**全部目标 PDF 引齐 `{c_all}/{answered}`**（{c_all/answered:.1%}）。" if answered else "",
        "",
        "## 按题型拆解",
        "",
        "| 题型 | 完全正确 | 部分正确 | 错误 | 弃答 | 失败 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cat in sorted(by_cat):
        cnt = by_cat[cat]
        lines.append(
            f"| {cat} | {cnt['correct']} | {cnt['partial']} | {cnt['incorrect']} | {cnt['abstained']} | {cnt['failed']} |"
        )
    md = "\n".join(lines) + "\n"
    REPORT_MD.write_text(md, encoding="utf-8")
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
