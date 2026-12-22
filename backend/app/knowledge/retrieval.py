"""知识库范围内的向量检索（pgvector HNSW）、内存精确混合基线（hybrid）与 PostgreSQL 双路索引下推混合检索（pg_hybrid），并自动隔离已过期或被新版替代的文档。"""

from dataclasses import dataclass, replace
import math
from typing import Literal
from uuid import UUID

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.db.models import Chunk, Document, KnowledgeBase
from app.knowledge.hybrid import (
    CHANNEL_LIMIT,
    LexicalMatch,
    build_lexical_tsquery,
    fuse_rankings,
    lexical_ranking,
)
from app.providers.embeddings import EmbeddingProfile, EmbeddingProvider, validate_embeddings
from app.providers.reranking import RerankTrace


MAX_QUERY_CHARACTERS = 2000
MAX_TOP_K = 20
MAX_HYBRID_CHUNKS = 2000
MAX_HYBRID_CHARACTERS = 1_000_000
SearchStrategy = Literal["vector", "hybrid", "pg_hybrid"]
EmptyRetrievalReason = Literal["no_ready_documents", "expired_or_superseded", "no_matching_chunks"]


class RetrievalNotFoundError(RuntimeError):
    """知识库不存在或不属于指定工作空间。"""


class RetrievalConflictError(RuntimeError):
    """查询模型与知识库的向量配置不同。"""


class RetrievalStateError(RuntimeError):
    """已有向量数据或模型配置异常。"""


class RetrievalInputError(ValueError):
    """问题或返回条数超出当前检索接口的范围。"""


class RetrievalCapacityError(RetrievalInputError):
    """小规模内存混合检索的完整语料超过处理上限；大数据量请使用 pg_hybrid 索引下推。"""


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk_id: UUID
    document_id: UUID
    document_name: str
    chunk_index: int
    content: str
    start_char: int
    end_char: int
    distance: float
    fusion_score: float | None = None
    vector_rank: int | None = None
    lexical_rank: int | None = None
    lexical_score: float | None = None
    retrieval_rank: int | None = None
    rerank_rank: int | None = None
    section_path: str | None = None


@dataclass(frozen=True, slots=True)
class SearchResult:
    metric: Literal["cosine_distance", "reciprocal_rank_fusion"]
    model: str | None
    dimensions: int | None
    results: list[SearchHit]
    strategy: SearchStrategy = "vector"
    reranking: RerankTrace | None = None
    empty_reason: EmptyRetrievalReason | None = None


def _knowledge_base(session: Session, workspace_id: UUID, knowledge_base_id: UUID) -> KnowledgeBase:
    knowledge_base = session.scalar(
        select(KnowledgeBase)
        .where(KnowledgeBase.id == knowledge_base_id, KnowledgeBase.workspace_id == workspace_id)
        .execution_options(populate_existing=True)
        .with_for_update(read=True)
    )
    if knowledge_base is None:
        raise RetrievalNotFoundError("知识库不存在")
    return knowledge_base


def _check_profile(knowledge_base: KnowledgeBase, profile: EmbeddingProfile) -> bool:
    saved = (
        knowledge_base.embedding_provider,
        knowledge_base.embedding_model,
        knowledge_base.embedding_dimensions,
    )
    if saved == (None, None, None):
        return False
    if any(value is None for value in saved) or saved[2] != 1024:
        raise RetrievalStateError("知识库向量配置不完整或维度异常")
    if saved != (profile.provider, profile.model, profile.dimensions):
        raise RetrievalConflictError("查询模型与知识库已有向量的模型配置不同")
    return True


def _active_document_clauses() -> tuple:
    return (
        Document.superseded_by_id.is_(None),
        or_(Document.expires_at.is_(None), Document.expires_at > func.now()),
    )


def _has_candidates(session: Session, knowledge_base_id: UUID) -> bool:
    candidates = (
        select(Chunk.id)
        .join(Document, Chunk.document_id == Document.id)
        .where(
            Document.knowledge_base_id == knowledge_base_id,
            Document.status == "ready",
            Chunk.embedding.is_not(None),
            *_active_document_clauses(),
        )
    )
    return bool(session.scalar(select(candidates.exists())))


def _has_inactive_ready_documents(session: Session, knowledge_base_id: UUID) -> bool:
    inactive = (
        select(Chunk.id)
        .join(Document, Chunk.document_id == Document.id)
        .where(
            Document.knowledge_base_id == knowledge_base_id,
            Document.status == "ready",
            Chunk.embedding.is_not(None),
            or_(
                Document.superseded_by_id.is_not(None),
                Document.expires_at <= func.now(),
            ),
        )
    )
    return bool(session.scalar(select(inactive.exists())))


def _result(
    profile: EmbeddingProfile | None,
    hits: list[SearchHit],
    strategy: SearchStrategy,
    *,
    empty_reason: EmptyRetrievalReason | None = None,
) -> SearchResult:
    return SearchResult(
        metric="cosine_distance" if strategy == "vector" else "reciprocal_rank_fusion",
        model=profile.model if profile else None,
        dimensions=profile.dimensions if profile else None,
        results=hits,
        strategy=strategy,
        empty_reason=empty_reason,
    )


def _scope(workspace_id: UUID, knowledge_base_id: UUID) -> tuple:
    return (
        KnowledgeBase.workspace_id == workspace_id,
        KnowledgeBase.id == knowledge_base_id,
        Document.status == "ready",
        Chunk.embedding.is_not(None),
        *_active_document_clauses(),
    )


def _check_hybrid_capacity(session: Session, workspace_id: UUID, knowledge_base_id: UUID) -> None:
    bounded = (
        select(func.length(Chunk.content).label("characters"))
        .select_from(Chunk)
        .join(Document, Chunk.document_id == Document.id)
        .join(KnowledgeBase, Document.knowledge_base_id == KnowledgeBase.id)
        .where(*_scope(workspace_id, knowledge_base_id))
        .limit(MAX_HYBRID_CHUNKS + 1)
        .subquery()
    )
    count, characters = session.execute(
        select(func.count(), func.coalesce(func.sum(bounded.c.characters), 0)).select_from(bounded)
    ).one()
    if count > MAX_HYBRID_CHUNKS or characters > MAX_HYBRID_CHARACTERS:
        raise RetrievalCapacityError("hybrid_capacity")


def _row_to_hit(row: dict) -> SearchHit:
    value = float(row["distance"])
    if not math.isfinite(value) or not 0 <= value <= 2:
        raise RetrievalStateError("已有向量无法计算有效的余弦距离")
    return SearchHit(
        chunk_id=row["chunk_id"],
        document_id=row["document_id"],
        document_name=row["document_name"],
        chunk_index=row["chunk_index"],
        content=row["content"],
        start_char=row["start_char"],
        end_char=row["end_char"],
        section_path=row.get("section_path"),
        distance=value,
    )


def _apply_doc_diversity(hits: list[SearchHit], top_k: int, max_chunks_per_doc: int | None) -> list[SearchHit]:
    """按文档限制最多占用名额，避免细粒度切块时单一 PDF 霸占 Top-K，挤掉多跳题所需的其他关联文档。"""
    if max_chunks_per_doc is None or max_chunks_per_doc < 1:
        return hits[:top_k]
    counts: dict[UUID, int] = {}
    selected: list[SearchHit] = []
    overflow: list[SearchHit] = []
    for hit in hits:
        used = counts.get(hit.document_id, 0)
        if used < max_chunks_per_doc:
            selected.append(hit)
            counts[hit.document_id] = used + 1
            if len(selected) >= top_k:
                return selected
        else:
            overflow.append(hit)
    for hit in overflow:
        if len(selected) >= top_k:
            break
        selected.append(hit)
    return selected


def _search_pg_hybrid(
    session: Session,
    workspace_id: UUID,
    knowledge_base_id: UUID,
    query: str,
    query_vector: list[float],
    top_k: int,
    *,
    max_chunks_per_doc: int | None = None,
) -> list[SearchHit]:
    """将稠密检索（pgvector HNSW）与稀疏词项检索（PostgreSQL GIN tsvector）双路下推至数据库层，仅传输 Top 候选做 RRF 融合。"""
    pool_limit = CHANNEL_LIMIT * 2 if max_chunks_per_doc is not None else CHANNEL_LIMIT
    distance = Chunk.embedding.cosine_distance(query_vector).label("distance")
    base_columns = (
        Chunk.id.label("chunk_id"),
        Document.id.label("document_id"),
        Document.original_filename.label("document_name"),
        Chunk.chunk_index,
        Chunk.content,
        Chunk.start_char,
        Chunk.end_char,
        Chunk.section_path,
        distance,
    )
    vector_stmt = (
        select(*base_columns)
        .join(Document, Chunk.document_id == Document.id)
        .join(KnowledgeBase, Document.knowledge_base_id == KnowledgeBase.id)
        .where(*_scope(workspace_id, knowledge_base_id))
        .order_by(distance.asc(), Chunk.id.asc())
        .limit(pool_limit)
    )
    vector_hits = [_row_to_hit(dict(row)) for row in session.execute(vector_stmt).mappings()]
    by_id: dict[UUID, SearchHit] = {hit.chunk_id: hit for hit in vector_hits}

    lexical_matches: list[LexicalMatch] = []
    tsq_str = build_lexical_tsquery(query)
    if tsq_str is not None:
        # 必须使用 CAST(:tsq AS tsquery) 而非 to_tsquery('simple', :tsq)：
        # to_tsquery 会把 'zh:工程' / 'word:err-403' 中的冒号重新分词为短语操作符 'zh' <-> '工程'，
        # 导致与 tsvector 中字面量词元永远无法命中；CAST AS tsquery 保留完整词元以正确走 GIN 索引。
        from sqlalchemy import cast
        from sqlalchemy.dialects.postgresql import TSQUERY

        tsquery = cast(tsq_str, TSQUERY)
        lex_score = func.ts_rank_cd(Chunk.search_tsv, tsquery).label("lex_score")
        lexical_stmt = (
            select(*base_columns, lex_score)
            .join(Document, Chunk.document_id == Document.id)
            .join(KnowledgeBase, Document.knowledge_base_id == KnowledgeBase.id)
            .where(
                *_scope(workspace_id, knowledge_base_id),
                Chunk.search_tsv.is_not(None),
                Chunk.search_tsv.op("@@")(tsquery),
            )
            .order_by(lex_score.desc(), Chunk.id.asc())
            .limit(pool_limit)
        )
        for row in session.execute(lexical_stmt).mappings():
            row_dict = dict(row)
            score_val = float(row_dict.pop("lex_score") or 0.0)
            if score_val > 0:
                hit = _row_to_hit(row_dict)
                by_id.setdefault(hit.chunk_id, hit)
                lexical_matches.append(LexicalMatch(hit.chunk_id, score_val))

    fused_limit = pool_limit if max_chunks_per_doc is not None else top_k
    fused = fuse_rankings([hit.chunk_id for hit in vector_hits], lexical_matches, fused_limit)
    ordered = [
        replace(
            by_id[match.chunk_id],
            fusion_score=match.score,
            vector_rank=match.vector_rank,
            lexical_rank=match.lexical_rank,
            lexical_score=match.lexical_score,
        )
        for match in fused
    ]
    return _apply_doc_diversity(ordered, top_k, max_chunks_per_doc)


def search_knowledge_base(
    session: Session,
    provider: EmbeddingProvider,
    workspace_id: UUID,
    knowledge_base_id: UUID,
    query: str,
    *,
    top_k: int = 5,
    strategy: SearchStrategy = "vector",
    max_chunks_per_doc: int | None = None,
) -> SearchResult:
    """调用方提供无活动事务的会话；模型请求期间不持有数据库事务。"""
    if not isinstance(query, str):
        raise RetrievalInputError("检索问题必须是文本")
    query = query.strip()
    if not 1 <= len(query) <= MAX_QUERY_CHARACTERS:
        raise RetrievalInputError("检索问题为空或超过字符上限")
    if type(top_k) is not int or not 1 <= top_k <= MAX_TOP_K:
        raise RetrievalInputError("返回条数必须为 1 至 20 的整数")
    if strategy not in ("vector", "hybrid", "pg_hybrid"):
        raise RetrievalInputError("检索策略无效")
    profile = provider.profile
    if profile.dimensions != 1024:
        raise RetrievalConflictError("当前检索向量固定为 1024 维")

    with session.begin():
        knowledge_base = _knowledge_base(session, workspace_id, knowledge_base_id)
        configured = _check_profile(knowledge_base, profile)
        has_candidates = _has_candidates(session, knowledge_base_id)
        if not has_candidates:
            reason: EmptyRetrievalReason = (
                "expired_or_superseded"
                if _has_inactive_ready_documents(session, knowledge_base_id)
                else "no_ready_documents"
            )
            return _result(profile if configured else None, [], strategy, empty_reason=reason)
        if not configured:
            raise RetrievalStateError("知识库已有可检索向量，但缺少模型配置")
        if strategy == "vector" and max_chunks_per_doc is not None:
            hits = _apply_doc_diversity(hits, top_k, max_chunks_per_doc)
        if strategy == "hybrid":
            _check_hybrid_capacity(session, workspace_id, knowledge_base_id)

    session.expire_all()
    query_vector = validate_embeddings(
        provider.embed_texts([query]), expected_count=1, dimensions=profile.dimensions
    )[0]

    with session.begin():
        knowledge_base = _knowledge_base(session, workspace_id, knowledge_base_id)
        if not _check_profile(knowledge_base, profile):
            raise RetrievalConflictError("知识库模型配置在查询期间发生变化")
        if strategy == "pg_hybrid":
            hits = _search_pg_hybrid(
                session, workspace_id, knowledge_base_id, query, query_vector, top_k,
                max_chunks_per_doc=max_chunks_per_doc,
            )
            return _result(
                profile,
                hits,
                strategy,
                empty_reason="no_matching_chunks" if not hits else None,
            )

        if strategy == "vector" and max_chunks_per_doc is not None:
            hits = _apply_doc_diversity(hits, top_k, max_chunks_per_doc)
        if strategy == "hybrid":
            _check_hybrid_capacity(session, workspace_id, knowledge_base_id)
        distance = Chunk.embedding.cosine_distance(query_vector).label("distance")
        statement = (
            select(
                Chunk.id.label("chunk_id"),
                Document.id.label("document_id"),
                Document.original_filename.label("document_name"),
                Chunk.chunk_index,
                Chunk.content,
                Chunk.start_char,
                Chunk.end_char,
                Chunk.section_path,
                distance,
            )
            .join(Document, Chunk.document_id == Document.id)
            .join(KnowledgeBase, Document.knowledge_base_id == KnowledgeBase.id)
            .where(*_scope(workspace_id, knowledge_base_id))
        )
        if strategy == "vector":
            fetch_limit = top_k * 4 if max_chunks_per_doc is not None else top_k
            statement = statement.order_by(distance.asc(), Chunk.id.asc()).limit(fetch_limit)
        else:
            statement = statement.order_by(Chunk.id.asc()).limit(MAX_HYBRID_CHUNKS + 1)
        hits = []
        characters = 0
        rows = session.execute(
            statement.execution_options(yield_per=1) if strategy == "hybrid" else statement
        ).mappings()
        try:
            for row in rows:
                characters += len(row["content"])
                if strategy == "hybrid" and (len(hits) >= MAX_HYBRID_CHUNKS or characters > MAX_HYBRID_CHARACTERS):
                    raise RetrievalCapacityError("hybrid_capacity")
                hits.append(_row_to_hit(dict(row)))
        finally:
            rows.close()
        if strategy == "vector" and max_chunks_per_doc is not None:
            hits = _apply_doc_diversity(hits, top_k, max_chunks_per_doc)
        if strategy == "hybrid":
            vector_hits = sorted(hits, key=lambda hit: (hit.distance, hit.chunk_id))[:CHANNEL_LIMIT]
            lexical = lexical_ranking(query, {hit.chunk_id: hit.content for hit in hits})
            by_id = {hit.chunk_id: hit for hit in hits}
            hits = [replace(
                by_id[match.chunk_id], fusion_score=match.score,
                vector_rank=match.vector_rank, lexical_rank=match.lexical_rank,
                lexical_score=match.lexical_score,
            ) for match in fuse_rankings([hit.chunk_id for hit in vector_hits], lexical, top_k)]
        return _result(profile, hits, strategy)
