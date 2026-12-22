"""在真实 PostgreSQL 17 (pgvector HNSW + GIN) 与线上模型 API 上运行开源 Bank RAG Benchmark（100 份银行制度 PDF + 450 条官方测试集）。

数据集来源：https://github.com/sjtu-suzhou-ai-zhiwei-tech/bank-rag-benchmark (CC BY 4.0)
安全与预算边界：
1. 仅连接独立测试库 eaap_test 下的随机临时 Schema，并在结束后自动 DROP SCHEMA 清理，绝不触碰日常 eaap 库；
2. 严禁输出任何 API Key、数据库口令或私有接口地址；
3. 内置硬性调用熔断上限（MAX_EMBEDDING_TEXTS=3500, MAX_GENERATION_CALLS=80），防止任何意外循环超支。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
from pathlib import Path
import re
import statistics
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from uuid import UUID, uuid4
import xml.etree.ElementTree as ET
import zipfile

from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session
from sqlalchemy.pool import NullPool
from sqlalchemy.schema import CreateSchema, DropSchema

BACKEND = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND.parent
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.core.config import Settings
from app.db.base import Base
from app.db.models import KnowledgeBase, Workspace
from app.evaluation.replay import evaluate_replay_scorecard
from app.knowledge.answers import answer_knowledge_base
from app.knowledge.chunk_repository import persist_document_chunks
from app.knowledge.embedding_repository import embed_document_chunks
from app.knowledge.ingestion import ingest_document
from app.knowledge.retrieval import search_knowledge_base
from app.knowledge.storage import LocalDocumentStore
from app.observability.runtime_trace import ReplayTraceBundle
from app.observability.streaming_pipeline import stream_answer_events
from app.providers.compatible_embeddings import OpenAICompatibleEmbeddingProvider
from app.providers.compatible_generation import OpenAICompatibleGenerationProvider
from app.providers.embedding_cache import CachedEmbeddingProvider, PersistentEmbeddingCache
from app.providers.generation import GenerationError


MAX_EMBEDDING_TEXTS = 3500
MAX_GENERATION_CALLS = 80
CHUNK_SIZE = 600
CHUNK_OVERLAP = 60
DOC_CODE_RE = re.compile(r"(?<![A-Z0-9])(A(?:100|[0-9]{2}))(?![0-9])")

DEFAULT_DATASET_DIR = Path(
    r"C:\Users\likunmiao\.gemini\antigravity\brain\7e8e825f-c73a-40c8-b5ce-317f82c1635f\scratch\bank-rag-benchmark"
)
REPORT_JSON = REPO_ROOT / "docs" / "evaluation" / "bank-rag-benchmark-live-2026-12.json"
PARTIAL_JSON = REPO_ROOT / "docs" / "evaluation" / "bank-rag-benchmark-retrieval-partial.json"
REPORT_MD = REPO_ROOT / "docs" / "evaluation" / "bank-rag-benchmark-live-2026-12.md"


@dataclass(frozen=True)
class BankTestCase:
    case_id: str
    category: str
    question: str
    difficulty: str
    expected_behavior: str
    reference_answer: str
    target_codes: tuple[str, ...]


def load_bank_test_cases(xlsx_path: Path) -> list[BankTestCase]:
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_path) as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sroot.findall("m:si", ns):
                shared.append("".join(t.text or "" for t in si.findall(".//m:t", ns)))
        sheet = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        cases: list[BankTestCase] = []
        for row in sheet.findall(".//m:sheetData/m:row", ns)[1:]:
            vals: dict[str, str] = {}
            for cell in row.findall("m:c", ns):
                col_match = re.match(r"([A-Z]+)", cell.attrib.get("r", ""))
                if not col_match:
                    continue
                col = col_match.group(1)
                ctype = cell.attrib.get("t")
                if ctype == "s":
                    v = cell.find("m:v", ns)
                    vals[col] = shared[int(v.text)] if v is not None and v.text is not None else ""
                elif ctype == "inlineStr":
                    vals[col] = "".join(t.text or "" for t in cell.findall(".//m:t", ns))
                else:
                    v = cell.find("m:v", ns)
                    vals[col] = v.text if v is not None and v.text is not None else ""
            case_id = vals.get("A", "").strip()
            if not case_id:
                continue
            raw_expected = vals.get("E", "").strip()
            bm = re.search(r"【预期行为】([^\n]+)", raw_expected)
            behavior = bm.group(1).strip() if bm else "直接回答"
            codes = tuple(dict.fromkeys(DOC_CODE_RE.findall(vals.get("F", ""))))
            if not codes:
                raise ValueError(f"案例 {case_id} 未解析到目标文档编号")
            cases.append(
                BankTestCase(
                    case_id=case_id,
                    category=vals.get("B", "").strip(),
                    question=vals.get("C", "").strip(),
                    difficulty=vals.get("D", "").strip(),
                    expected_behavior=behavior,
                    reference_answer=raw_expected,
                    target_codes=codes,
                )
            )
    if len(cases) != 450:
        raise ValueError(f"预期 450 条测试案例，实际读取 {len(cases)} 条")
    return cases


class BudgetedCachedEmbeddingProvider(CachedEmbeddingProvider):
    """持久化内容寻址缓存 + 硬性付费条数熔断：中断后重跑只为未缓存文本付费。"""

    def __init__(self, inner: OpenAICompatibleEmbeddingProvider, cache_path: Path,
                 max_texts: int = MAX_EMBEDDING_TEXTS) -> None:
        super().__init__(inner, PersistentEmbeddingCache(cache_path), batch_size=10, max_new_texts=max_texts)

    @property
    def embedded_text_count(self) -> int:
        return self.paid_texts


class BudgetedGenerationProvider:
    """包装真实 DeepSeek 生成服务，实施硬性请求次数上限保护。"""

    def __init__(self, inner: OpenAICompatibleGenerationProvider, max_calls: int = MAX_GENERATION_CALLS) -> None:
        self._inner = inner
        self._max_calls = max_calls
        self._lock = Lock()
        self.call_count = 0

    def _acquire(self) -> None:
        with self._lock:
            if self.call_count + 1 > self._max_calls:
                raise RuntimeError(f"触发生成模型预算熔断：调用次数超过上限 {self._max_calls}")
            self.call_count += 1

    def generate_answer(self, question, sources):
        self._acquire()
        return self._inner.generate_answer(question, sources)

    def iter_answer_stream(self, question, sources):
        self._acquire()
        return self._inner.iter_answer_stream(question, sources)


def doc_code_of(filename: str) -> str:
    m = DOC_CODE_RE.search(filename)
    return m.group(1) if m else filename


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round(p * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 2)


def evaluate_retrieval_matrix(
    scoped_engine,
    embedding_provider: BudgetedCachedEmbeddingProvider,
    workspace_id: UUID,
    kb_id: UUID,
    cases: list[BankTestCase],
    *,
    strategy: str,
) -> dict:
    any_hit_5 = 0
    full_recall_5 = 0
    full_recall_10 = 0
    coverage_5_sum = 0.0
    coverage_10_sum = 0.0
    mrr_5_sum = 0.0
    sql_latencies_ms: list[float] = []

    cat_totals: dict[str, int] = defaultdict(int)
    cat_cov_5: dict[str, float] = defaultdict(float)
    cat_any_5: dict[str, int] = defaultdict(int)
    cat_full_10: dict[str, int] = defaultdict(int)

    with Session(scoped_engine, expire_on_commit=False) as session:
        for case in cases:
            t0 = perf_counter()
            res = search_knowledge_base(
                session,
                embedding_provider,
                workspace_id,
                kb_id,
                case.question,
                top_k=10,
                strategy=strategy,  # type: ignore[arg-type]
            )
            sql_latencies_ms.append((perf_counter() - t0) * 1000)

            # 按首次出现顺序提取命中的文档编号（去重）
            top5_codes: list[str] = []
            top10_codes: list[str] = []
            for idx, hit in enumerate(res.results):
                code = doc_code_of(hit.document_name)
                if idx < 5 and code not in top5_codes:
                    top5_codes.append(code)
                if code not in top10_codes:
                    top10_codes.append(code)

            target_set = set(case.target_codes)
            hit5_set = set(top5_codes) & target_set
            hit10_set = set(top10_codes) & target_set

            cov5 = len(hit5_set) / len(target_set)
            cov10 = len(hit10_set) / len(target_set)
            coverage_5_sum += cov5
            coverage_10_sum += cov10

            cat_totals[case.category] += 1
            cat_cov_5[case.category] += cov5

            if hit5_set:
                any_hit_5 += 1
                cat_any_5[case.category] += 1
                first_rank = next(
                    rank for rank, hit in enumerate(res.results[:5], 1)
                    if doc_code_of(hit.document_name) in target_set
                )
                mrr_5_sum += 1.0 / first_rank
            if len(hit5_set) == len(target_set):
                full_recall_5 += 1
            if len(hit10_set) == len(target_set):
                full_recall_10 += 1
                cat_full_10[case.category] += 1

    n = len(cases)
    sorted_lat = sorted(sql_latencies_ms)
    return {
        "total_cases": n,
        "any_doc_hit_at_5": round(any_hit_5 / n, 4),
        "doc_coverage_at_5": round(coverage_5_sum / n, 4),
        "doc_coverage_at_10": round(coverage_10_sum / n, 4),
        "all_target_docs_recall_at_5": round(full_recall_5 / n, 4),
        "all_target_docs_recall_at_10": round(full_recall_10 / n, 4),
        "mrr_at_5": round(mrr_5_sum / n, 4),
        "pg_query_p50_ms": percentile(sorted_lat, 0.50),
        "pg_query_p95_ms": percentile(sorted_lat, 0.95),
        "by_category": {
            cat: {
                "count": total,
                "any_doc_hit_at_5": round(cat_any_5[cat] / total, 4),
                "doc_coverage_at_5": round(cat_cov_5[cat] / total, 4),
                "all_target_docs_recall_at_10": round(cat_full_10[cat] / total, 4),
            }
            for cat, total in sorted(cat_totals.items())
        },
    }


def parse_sse_events(frames: list[str]) -> list[dict]:
    out = []
    for block in "".join(frames).strip().split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                out.append(json.loads(line[6:]))
    return out


def select_stratified_qa_cases(cases: list[BankTestCase], per_category: int = 10) -> list[BankTestCase]:
    by_cat: dict[str, list[BankTestCase]] = defaultdict(list)
    for c in cases:
        by_cat[c.category].append(c)
    chosen: list[BankTestCase] = []
    for cat in sorted(by_cat):
        bucket = by_cat[cat]
        step = max(1, len(bucket) // per_category)
        picked = [bucket[i * step] for i in range(min(per_category, len(bucket)))]
        chosen.extend(picked)
    return chosen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--qa-per-category", type=int, default=10, help="每类题型抽样运行真实 DeepSeek 问答的题数（5 类共 50 题）")
    parser.add_argument("--embedding-cache", type=Path, default=REPO_ROOT / ".cache" / "embeddings.sqlite3",
                        help="持久化向量缓存文件；中断重跑时复用已付费向量")
    parser.add_argument("--ttft-compare-count", type=int, default=12, help="同步阻塞 vs SSE 流式首字响应对比实测题数")
    parser.add_argument("--retrieval-only", action="store_true", help="仅运行 450 题检索消融（复用持久缓存，0 生成模型调用）")
    args = parser.parse_args(argv)

    pdf_dir = args.dataset_dir / "documents"
    xlsx_path = args.dataset_dir / "bank-rag-benchmark-test-cases.xlsx"
    pdf_paths = sorted(pdf_dir.glob("*.pdf"))
    if len(pdf_paths) != 100 or not xlsx_path.is_file():
        raise FileNotFoundError("未找到完整的 100 份 PDF 或测试集 Excel 文件")

    cases = load_bank_test_cases(xlsx_path)
    print(f"[1/5] 已加载 Bank RAG Benchmark：{len(pdf_paths)} 份真实制度 PDF，{len(cases)} 条官方测试题。")

    settings = Settings()
    if not settings.database_url or not settings.embedding_base_url or not settings.embedding_api_key:
        raise RuntimeError("请先在本机 .env 配置数据库与向量模型服务")
    if not settings.generation_base_url or not settings.generation_api_key or not settings.generation_model:
        raise RuntimeError("请先在本机 .env 配置生成模型服务")

    base_db_url = make_url(settings.database_url)
    test_db_url = base_db_url.set(database="eaap_test")
    if test_db_url.database != "eaap_test":
        raise RuntimeError("安全校验失败：基准评测只允许连接独立测试库 eaap_test")

    raw_emb = OpenAICompatibleEmbeddingProvider(
        base_url=settings.embedding_base_url,
        api_key=settings.embedding_api_key,
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        batch_size=settings.embedding_batch_size,
        timeout_seconds=settings.embedding_timeout_seconds,
        total_timeout_seconds=settings.embedding_total_timeout_seconds,
    )
    raw_gen = OpenAICompatibleGenerationProvider(
        base_url=settings.generation_base_url,
        api_key=settings.generation_api_key,
        model=settings.generation_model,
        timeout_seconds=settings.generation_timeout_seconds,
        total_timeout_seconds=settings.generation_total_timeout_seconds,
        max_tokens=settings.generation_max_tokens,
    )
    emb_provider = BudgetedCachedEmbeddingProvider(raw_emb, args.embedding_cache, max_texts=MAX_EMBEDDING_TEXTS)
    print(f"      持久向量缓存已有 {emb_provider._cache.count(raw_emb.profile)} 条（同模型身份），命中部分不再付费。")
    gen_provider = BudgetedGenerationProvider(raw_gen, max_calls=MAX_GENERATION_CALLS)

    engine = create_engine(
        test_db_url,
        poolclass=NullPool,
        hide_parameters=True,
        connect_args={"connect_timeout": 5, "options": "-c statement_timeout=30000 -c lock_timeout=10000"},
    )
    schema = f"citeflow_bank_eval_{uuid4().hex[:16]}"
    with engine.begin() as conn:
        if conn.scalar(text("SELECT current_database()")) != "eaap_test":
            raise RuntimeError("目标数据库不是 eaap_test，已中止")
        conn.execute(CreateSchema(schema))

    try:
        scoped_engine = engine.execution_options(schema_translate_map={None: schema})
        Base.metadata.create_all(scoped_engine)

        ws_id = uuid4()
        kb_char_id = uuid4()
        kb_struct_id = uuid4()
        with Session(scoped_engine) as session, session.begin():
            session.add(Workspace(id=ws_id, name="Bank-RAG-Benchmark-Workspace"))
            session.flush()
            session.add_all([
                KnowledgeBase(id=kb_char_id, workspace_id=ws_id, name="Bank-100PDF-Character-v1"),
                KnowledgeBase(id=kb_struct_id, workspace_id=ws_id, name="Bank-100PDF-Structure-v2"),
            ])

        with TemporaryDirectory(prefix="citeflow-bank-store-") as temp_store_dir:
            store = LocalDocumentStore(Path(temp_store_dir))

            def ingest_corpus(kb_id: UUID, chunk_strategy: str) -> int:
                total_chunks = 0
                with Session(scoped_engine, expire_on_commit=False) as session:
                    for pdf_path in pdf_paths:
                        with pdf_path.open("rb") as fp:
                            doc = ingest_document(
                                session=session,
                                store=store,
                                source=fp,
                                filename=pdf_path.name,
                                knowledge_base_id=kb_id,
                                max_bytes=settings.max_upload_bytes,
                            )
                        if doc.status != "parsed":
                            raise RuntimeError(f"PDF 解析失败: {pdf_path.name} ({doc.error_code})")
                        doc_id = doc.id
                        # ingest_document 末尾的 session.refresh 会触发 SQLAlchemy autobegin 只读事务，需先关闭
                        session.rollback()
                        chunks = persist_document_chunks(
                            session,
                            store,
                            doc_id,
                            chunk_size=CHUNK_SIZE,
                            overlap=CHUNK_OVERLAP,
                            strategy=chunk_strategy,  # type: ignore[arg-type]
                        )
                        emb_res = embed_document_chunks(session, emb_provider, doc_id, max_chunks=500)
                        total_chunks += emb_res.chunk_count
                return total_chunks

            print("[2/5] 正在入库 100 份真实银行 PDF（对照组 character-v1 + 实验组 structure-v2）并写入 PostgreSQL HNSW/GIN 索引...")
            t_ingest = perf_counter()
            char_chunks = ingest_corpus(kb_char_id, "character")
            struct_chunks = ingest_corpus(kb_struct_id, "structure")
            ingest_sec = round(perf_counter() - t_ingest, 2)
            print(
                f"      入库完成！character-v1={char_chunks} 块，structure-v2={struct_chunks} 块，"
                f"本次新增付费向量={emb_provider.paid_texts} 条，缓存命中={emb_provider.cache_hits} 条，耗时 {ingest_sec}s。"
            )

            # 预先批量计算 450 道测试题的真实 1024 维查询向量，使后续 4 组 PostgreSQL 检索测量纯粹反映 SQL/索引耗时与召回差异
            all_questions = [c.question for c in cases]
            emb_provider.embed_texts(all_questions)
            print(f"[3/5] 已完成 450 条官方测试问题向量化（总计调用向量条数={emb_provider.embedded_text_count}），开始运行 4 组 PostgreSQL 检索消融实验...")

            retrieval_ablation = {
                "A_character_v1_pgvector_hnsw": evaluate_retrieval_matrix(
                    scoped_engine, emb_provider, ws_id, kb_char_id, cases, strategy="vector"
                ),
                "B_character_v1_pg_hybrid_rrf": evaluate_retrieval_matrix(
                    scoped_engine, emb_provider, ws_id, kb_char_id, cases, strategy="pg_hybrid"
                ),
                "C_structure_v2_pgvector_hnsw": evaluate_retrieval_matrix(
                    scoped_engine, emb_provider, ws_id, kb_struct_id, cases, strategy="vector"
                ),
                "D_structure_v2_pg_hybrid_rrf": evaluate_retrieval_matrix(
                    scoped_engine, emb_provider, ws_id, kb_struct_id, cases, strategy="pg_hybrid"
                ),
            }

            # 检索消融结果先落盘：后续线上问答阶段即使因外部模型波动失败，也不丢失已花费的向量化成果
            PARTIAL_JSON.parent.mkdir(parents=True, exist_ok=True)
            PARTIAL_JSON.write_text(
                json.dumps({"retrieval_ablation_450_cases": retrieval_ablation,
                            "character_v1_chunks": char_chunks, "structure_v2_chunks": struct_chunks},
                           ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

            if args.retrieval_only:
                print("\n[retrieval-only] 4 组 PostgreSQL 检索消融结果已写入:", PARTIAL_JSON)
                for name, r in retrieval_ablation.items():
                    print(
                        f"  {name}: Any-Doc@5={r['any_doc_hit_at_5']*100:.1f}% "
                        f"Cov@5={r['doc_coverage_at_5']*100:.1f}% Cov@10={r['doc_coverage_at_10']*100:.1f}% "
                        f"All@10={r['all_target_docs_recall_at_10']*100:.1f}% MRR@5={r['mrr_at_5']:.3f} "
                        f"P50={r['pg_query_p50_ms']:.1f}ms P95={r['pg_query_p95_ms']:.1f}ms"
                    )
                return 0

            qa_cases = select_stratified_qa_cases(cases, per_category=args.qa_per_category)
            print(f"[4/5] 检索消融完成！开始在 {len(qa_cases)} 条五类分层抽样题上运行线上 {settings.generation_model} SSE 流式问答与引文防伪核验...")

            def run_single_sse_qa(case: BankTestCase) -> dict:
                with Session(scoped_engine, expire_on_commit=False) as local_session:
                    frames = list(
                        stream_answer_events(
                            trace_id=str(uuid4()),
                            session=local_session,
                            embedding_provider=emb_provider,
                            generation_provider=gen_provider,
                            rerank_provider=None,
                            workspace_id=ws_id,
                            knowledge_base_id=kb_struct_id,
                            question=case.question,
                            top_k=8,
                            strategy="pg_hybrid",
                            max_chunks_per_doc=2,
                            max_context_characters=settings.generation_max_context_characters,
                        )
                    )
                events = parse_sse_events(frames)
                terminal = events[-1]
                if terminal["event"] == "run_completed":
                    payload = terminal["payload"]
                    cited_codes = list(
                        dict.fromkeys(doc_code_of(c["document_name"]) for c in payload["citations"])
                    )
                    hit_target_in_citations = bool(set(cited_codes) & set(case.target_codes))
                    return {
                        "case_id": case.case_id,
                        "category": case.category,
                        "expected_behavior": case.expected_behavior,
                        "status": "completed",
                        "abstained": payload["abstained"],
                        "citation_count": len(payload["citations"]),
                        "cited_codes": cited_codes,
                        "target_codes": list(case.target_codes),
                        "cited_official_target": hit_target_in_citations,
                        "ttft_ms": payload["latency"]["ttft_ms"],
                        "generation_ms": payload["latency"]["generation_ms"],
                        "total_ms": payload["latency"]["total_ms"],
                        "replay_bundle": payload.get("replay_bundle"),
                    }
                return {
                    "case_id": case.case_id,
                    "category": case.category,
                    "expected_behavior": case.expected_behavior,
                    "status": "failed",
                    "error_code": terminal["payload"].get("error_code"),
                    "detail": terminal["payload"].get("detail"),
                }

            qa_records: list[dict] = []
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = [pool.submit(run_single_sse_qa, c) for c in qa_cases]
                for fut in as_completed(futures):
                    qa_records.append(fut.result())

            qa_records.sort(key=lambda r: r["case_id"])
            completed_qa = [r for r in qa_records if r["status"] == "completed"]
            answered_qa = [r for r in completed_qa if not r["abstained"]]
            rejected_grounding = [
                r for r in qa_records
                if r["status"] == "failed" and r.get("error_code") == "citation_grounding_failed"
            ]
            bundles = [
                ReplayTraceBundle.model_validate(r["replay_bundle"])
                for r in completed_qa
                if r.get("replay_bundle") is not None
            ]
            replay_scorecard = evaluate_replay_scorecard(bundles)

            # 同步整包阻塞 vs SSE 流式首响应耗时对比（同题同知识库实测）
            compare_subset = [c for c in qa_cases if c.expected_behavior == "直接回答"][: args.ttft_compare_count]
            print(f"[5/5] 正在对 {len(compare_subset)} 道题目实测同步阻塞整包返回耗时 vs SSE 流式首响应延迟（TTFT）...")
            sync_blocking_ms: list[float] = []
            sync_failures = 0
            with Session(scoped_engine, expire_on_commit=False) as session:
                for c in compare_subset:
                    t_sync = perf_counter()
                    try:
                        _ = answer_knowledge_base(
                            session,
                            emb_provider,
                            gen_provider,
                            ws_id,
                            kb_struct_id,
                            c.question,
                            top_k=8,
                            strategy="pg_hybrid",
                            max_context_characters=settings.generation_max_context_characters,
                        )
                    except (GenerationError, RuntimeError):
                        # 外部模型未正常完成/引文核验拦截属于被测系统的预期失败路径，计数而非崩溃
                        sync_failures += 1
                        session.rollback()
                        continue
                    sync_blocking_ms.append((perf_counter() - t_sync) * 1000)

            stream_ttfts = sorted(
                float(r["ttft_ms"]) for r in answered_qa if r.get("ttft_ms") is not None
            )
            stream_totals = sorted(float(r["total_ms"]) for r in answered_qa)
            sync_sorted = sorted(sync_blocking_ms)

            report = {
                "benchmark_name": "Bank RAG Benchmark (SJTU-Suzhou Open-Source Corpus, CC BY 4.0)",
                "source_repository": "https://github.com/sjtu-suzhou-ai-zhiwei-tech/bank-rag-benchmark",
                "environment": {
                    "database": "PostgreSQL 17 + pgvector 0.8.6 (HNSW + GIN tsvector)",
                    "embedding_model": settings.embedding_model,
                    "embedding_dimensions": settings.embedding_dimensions,
                    "generation_model": settings.generation_model,
                    "chunk_size": CHUNK_SIZE,
                    "chunk_overlap": CHUNK_OVERLAP,
                    "character_v1_chunks": char_chunks,
                    "structure_v2_chunks": struct_chunks,
                    "total_embedded_texts": emb_provider.embedded_text_count,
                    "total_generation_calls": gen_provider.call_count,
                },
                "retrieval_ablation_450_cases": retrieval_ablation,
                "live_sse_qa_evaluation": {
                    "sample_denominator": len(qa_cases),
                    "completed_pass_grounding_count": len(completed_qa),
                    "citation_grounding_intercepted_count": len(rejected_grounding),
                    "non_abstained_count": len(answered_qa),
                    "abstained_count": len(completed_qa) - len(answered_qa),
                    "cited_official_target_doc_rate": (
                        round(sum(1 for r in answered_qa if r["cited_official_target"]) / len(answered_qa), 4)
                        if answered_qa
                        else 0.0
                    ),
                    "replay_bundle_integrity_pass_rate": round(
                        replay_scorecard.passed_count / replay_scorecard.total_cases, 4
                    ),
                    "latency_comparison": {
                        "sync_blocking_n": len(sync_sorted),
                        "sync_blocking_failed_n": sync_failures,
                        "sync_blocking_p50_ms": percentile(sync_sorted, 0.50),
                        "sync_blocking_p95_ms": percentile(sync_sorted, 0.95),
                        "sse_stream_ttft_p50_ms": percentile(stream_ttfts, 0.50),
                        "sse_stream_ttft_p95_ms": percentile(stream_ttfts, 0.95),
                        "sse_stream_total_p50_ms": percentile(stream_totals, 0.50),
                        "sse_stream_total_p95_ms": percentile(stream_totals, 0.95),
                    },
                },
            }

            REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
            REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

            ra = retrieval_ablation["A_character_v1_pgvector_hnsw"]
            rb = retrieval_ablation["B_character_v1_pg_hybrid_rrf"]
            rc = retrieval_ablation["C_structure_v2_pgvector_hnsw"]
            rd = retrieval_ablation["D_structure_v2_pg_hybrid_rrf"]
            lat = report["live_sse_qa_evaluation"]["latency_comparison"]
            qa_stat = report["live_sse_qa_evaluation"]

            md = [
                "# 开源第三方基准实测报告：Bank RAG Benchmark（100 份银行制度 PDF · 450 题）",
                "",
                "## 1. 数据集来源与实测环境（真实外部基准 · CC BY 4.0）",
                "",
                "- **第三方公开数据集**：[`Bank RAG Benchmark`](https://github.com/sjtu-suzhou-ai-zhiwei-tech/bank-rag-benchmark)（上海交大苏州人工智能研究院团队开源，CC BY 4.0 许可）",
                f"- **文档规模**：**100 份**中文银行对公账户运营制度 PDF（编号 `A01`–`A100`，共 **265 页**，含 78 份现行有效制度、19 份历史废止制度、1 份未生效征求意见稿及 2 份版本替代公告），经 `pypdf` 全量解析入库（`character-v1` 生成 **{char_chunks} 块**，`structure-v2` 生成 **{struct_chunks} 块**，`chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}`）。",
                "- **真实运行环境**：PostgreSQL 17 + `pgvector` 0.8.6（HNSW 向量索引 + GIN `tsvector` 倒排索引） · 线上向量模型 **`text-embedding-v4`（1024 维）** · 线上生成模型 **`deepseek-flash`**。",
                "",
                "## 2. 全量 450 题检索消融实测（n = 450，涵盖五大企业高频难点题型）",
                "",
                "> 注：该基准中大量多跳、相似制度与版本更新题要求**同时召回 2～4 份关联制度 PDF**，因此同时报告 `Any-Doc Hit@5`（Top-5 命中至少一份目标文档）、`Doc Coverage@5 / @10`（单题目标文档平均覆盖率）、`All-Docs Recall@10`（找齐全部目标文档比例）及 PostgreSQL 端查询耗时。",
                "",
                "| 实验组 | 切块策略 | PostgreSQL 检索架构 | Any-Doc Hit@5 | Doc Coverage@5 | Doc Coverage@10 | All-Docs R@10 | MRR@5 | PG 查询 P50 / P95 |",
                "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
            for label, ck, arch, r in (
                ("A (Baseline)", "`character-v1`", "`pgvector` HNSW", ra),
                ("B", "`character-v1`", "`pg_hybrid` (HNSW + GIN RRF)", rb),
                ("C", "`structure-v2`", "`pgvector` HNSW (含文档/章节面包屑)", rc),
                ("D (CiteFlow)", "`structure-v2`", "`pg_hybrid` (面包屑 + HNSW/GIN RRF)", rd),
            ):
                md.append(
                    f"| **{label}** | {ck} | {arch} | "
                    f"**{r['any_doc_hit_at_5']*100:.1f}%** | **{r['doc_coverage_at_5']*100:.1f}%** | "
                    f"{r['doc_coverage_at_10']*100:.1f}% | {r['all_target_docs_recall_at_10']*100:.1f}% | "
                    f"{r['mrr_at_5']:.3f} | {r['pg_query_p50_ms']:.2f} / {r['pg_query_p95_ms']:.2f} ms |"
                )

            md.extend([
                "",
                "### 各题型切片对比（`Doc Coverage@5`：A 基线 vs D CiteFlow 全特性）",
                "",
                "| 官方题型切片 | 题量 (分母) | A: `character-v1 + vector` | B: `character-v1 + pg_hybrid` | C: `structure-v2 + vector` | D: `structure-v2 + pg_hybrid` |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ])
            for cat in sorted(ra["by_category"]):
                cnt = ra["by_category"][cat]["count"]
                md.append(
                    f"| **{cat}** | {cnt} | "
                    f"{ra['by_category'][cat]['doc_coverage_at_5']*100:.1f}% | "
                    f"{rb['by_category'][cat]['doc_coverage_at_5']*100:.1f}% | "
                    f"{rc['by_category'][cat]['doc_coverage_at_5']*100:.1f}% | "
                    f"**{rd['by_category'][cat]['doc_coverage_at_5']*100:.1f}%** |"
                )

            md.extend([
                "",
                f"## 3. 线上 `{settings.generation_model}` SSE 流式问答、引文核验与首字延迟实测（分层抽样 n = {len(qa_cases)}）",
                "",
                f"- **服务端确定性引文核验通过数**：`{qa_stat['completed_pass_grounding_count']} / {qa_stat['sample_denominator']}`（流尾 `_validate_citations` 现场拦截越界/短词/非原文失配引用 `{qa_stat['citation_grounding_intercepted_count']}` 次）",
                f"- **已作答样本引文命中官方目标 PDF 比例**：**`{qa_stat['cited_official_target_doc_rate']*100:.1f}%`**（非弃答样本数 `n = {qa_stat['non_abstained_count']}`，模型按证据边界主动弃答 `{qa_stat['abstained_count']}` 次）",
                f"- **`ReplayTraceBundle` 离线重放完整性校验通过率**：**`{qa_stat['replay_bundle_integrity_pass_rate']*100:.1f}%`**",
                f"- **同步阻塞整包返回 vs SSE 流式首 Token 响应（TTFT）实测对比**（同题对照 `n = {lat['sync_blocking_n']}`）：",
                f"  - 同步整包阻塞等待耗时：P50 **`{lat['sync_blocking_p50_ms']:.0f} ms`** / P95 **`{lat['sync_blocking_p95_ms']:.0f} ms`**",
                f"  - SSE 流式首 Token 响应（TTFT）：P50 **`{lat['sse_stream_ttft_p50_ms']:.0f} ms`** / P95 **`{lat['sse_stream_ttft_p95_ms']:.0f} ms`**",
                "",
                "## 4. 复现命令",
                "",
                "```cmd",
                ".venv\\Scripts\\python.exe backend\\scripts\\run_bank_rag_benchmark.py --dataset-dir <path-to-bank-rag-benchmark>",
                "```",
                "",
            ])
            rendered_md = "\n".join(md)
            REPORT_MD.write_text(rendered_md, encoding="utf-8")
            print("\n" + rendered_md)
    finally:
        with engine.begin() as conn:
            conn.execute(DropSchema(schema, cascade=True))
        engine.dispose()
        print(f"[清理完成] 已安全销毁 eaap_test 临时评测 Schema: {schema}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
