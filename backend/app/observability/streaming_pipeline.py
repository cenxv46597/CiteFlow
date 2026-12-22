"""问答与受控 Agent 运行的 SSE TraceEvent 流编排、分段耗时测量与回放录制包生成。"""

from collections.abc import Iterator, Sequence
from dataclasses import asdict
from time import monotonic
from typing import Any
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.agents.contracts import MAX_AGENT_CHARACTERS, PlannerConfigurationError, PlannerProvider
from app.agents.calculator import CalculatorTool
from app.agents.engine import run_agent
from app.agents.fallback import FallbackSearchTool
from app.agents.tools import KnowledgeSearchTool, ToolRegistry
from app.knowledge.answers import ABSTENTION_MESSAGE, AnswerCitation, _validate_citations
from app.knowledge.context import DEFAULT_CONTEXT_CHARACTERS, select_context
from app.knowledge.retrieval import SearchHit, SearchStrategy
from app.knowledge.search_pipeline import search_with_reranking
from app.mcp_tools.client import McpSearchClient
from app.mcp_tools.tool import McpKnowledgeSearchTool
from app.observability.runtime_trace import (
    LatencyBreakdown,
    RecordedSourceSnapshot,
    ReplayTraceBundle,
    ToolFallbackRecord,
    TraceCollector,
)
from app.providers.embeddings import EmbeddingError, EmbeddingProvider, EmbeddingTimeoutError
from app.providers.generation import (
    GeneratedAnswer,
    GenerationConfigurationError,
    GenerationError,
    GenerationProvider,
    GenerationSource,
    GenerationTimeoutError,
)
from app.providers.reranking import RerankConfigurationError, RerankInputError, RerankProvider


class _TimedEmbeddingProxy:
    """包装 EmbeddingProvider 以精确分离问题向量化 RPC 耗时与 PostgreSQL 检索耗时。"""

    def __init__(self, inner: EmbeddingProvider) -> None:
        self._inner = inner
        self.embedding_ms: float = 0.0

    @property
    def profile(self):
        return self._inner.profile

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        t0 = monotonic()
        try:
            return self._inner.embed_texts(texts)
        finally:
            self.embedding_ms += (monotonic() - t0) * 1000


def _snapshot_sources(hits: Sequence[SearchHit]) -> list[RecordedSourceSnapshot]:
    return [
        RecordedSourceSnapshot(
            source_id=index,
            chunk_id=hit.chunk_id,
            document_id=hit.document_id,
            document_name=hit.document_name,
            chunk_index=hit.chunk_index,
            content=hit.content,
            start_char=hit.start_char,
            end_char=hit.end_char,
            section_path=hit.section_path,
            distance=hit.distance,
            fusion_score=hit.fusion_score,
            vector_rank=hit.vector_rank,
            lexical_rank=hit.lexical_rank,
        )
        for index, hit in enumerate(hits, 1)
    ]


def _serialize_citations(citations: Sequence[AnswerCitation]) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": str(item.chunk_id),
            "document_id": str(item.document_id),
            "document_name": item.document_name,
            "chunk_index": item.chunk_index,
            "quote": item.quote,
            "start_char": item.start_char,
            "end_char": item.end_char,
        }
        for item in citations
    ]


def stream_answer_events(
    *,
    trace_id: str | None,
    session: Session,
    embedding_provider: EmbeddingProvider,
    generation_provider: GenerationProvider,
    rerank_provider: RerankProvider | None,
    workspace_id: UUID,
    knowledge_base_id: UUID,
    question: str,
    top_k: int = 5,
    strategy: SearchStrategy = "vector",
    max_context_characters: int = DEFAULT_CONTEXT_CHARACTERS,
    rerank: bool = False,
    candidate_k: int = 20,
    max_chunks_per_doc: int | None = None,
    include_replay_bundle: bool = True,
) -> Iterator[str]:
    """按检索 -> 流式生成 -> 确定性引文核验 -> 完成摘要顺序逐帧产出 SSE TraceEvent。"""
    collector = TraceCollector(trace_id=trace_id)
    total_started = monotonic()
    yield collector.emit(
        "run_started",
        mode="answer",
        strategy=strategy,
        top_k=top_k,
        rerank=rerank,
    ).to_sse()

    timed_emb = _TimedEmbeddingProxy(embedding_provider)
    search_started = monotonic()
    try:
        search_result = search_with_reranking(
            session,
            timed_emb,
            workspace_id,
            knowledge_base_id,
            question,
            top_k=top_k,
            strategy=strategy,
            rerank=rerank,
            candidate_k=candidate_k,
            rerank_provider=rerank_provider,
            max_chunks_per_doc=max_chunks_per_doc,
        )
    except (EmbeddingTimeoutError, RerankConfigurationError, RerankInputError, EmbeddingError) as exc:
        code = (
            "embedding_timeout"
            if isinstance(exc, EmbeddingTimeoutError)
            else "rerank_error"
            if isinstance(exc, (RerankConfigurationError, RerankInputError))
            else "embedding_error"
        )
        yield collector.emit("run_failed", stage="retrieval", error_code=code).to_sse()
        return

    search_wall_ms = (monotonic() - search_started) * 1000
    rerank_ms = float(search_result.reranking.latency_ms or 0.0) if search_result.reranking else 0.0
    embedding_ms = round(timed_emb.embedding_ms, 2)
    retrieval_ms = round(max(0.0, search_wall_ms - timed_emb.embedding_ms - rerank_ms), 2)

    hits = search_result.results
    selected = select_context(hits, max_context_characters) if hits else []
    context_chars = sum(len(item.content) for item in selected)
    yield collector.emit(
        "retrieval_completed",
        strategy=strategy,
        candidate_count=len(hits),
        selected_count=len(selected),
        context_characters=context_chars,
        empty_reason=search_result.empty_reason,
        embedding_ms=embedding_ms,
        retrieval_ms=retrieval_ms,
        rerank_ms=round(rerank_ms, 2),
    ).to_sse()

    recorded_sources = _snapshot_sources(selected)

    if not selected:
        total_ms = round((monotonic() - total_started) * 1000, 2)
        latency = LatencyBreakdown(
            embedding_ms=embedding_ms,
            retrieval_ms=retrieval_ms,
            rerank_ms=round(rerank_ms, 2),
            total_ms=total_ms,
        )
        yield collector.emit("citation_verified", abstained=True, citation_count=0).to_sse()
        completed_payload: dict[str, Any] = {
            "answer": ABSTENTION_MESSAGE,
            "abstained": True,
            "citations": [],
            "empty_reason": search_result.empty_reason,
            "latency": latency.model_dump(mode="json"),
        }
        if include_replay_bundle:
            bundle = ReplayTraceBundle(
                trace_id=collector.trace_id,
                mode="answer",
                question=question,
                strategy=strategy,
                top_k=top_k,
                empty_reason=search_result.empty_reason,
                selected_sources=recorded_sources,
                final_answer=ABSTENTION_MESSAGE,
                abstained=True,
                citations=[],
                status="completed",
                latency=latency,
                events=list(collector.events),
            ).seal()
            completed_payload["replay_bundle"] = bundle.model_dump(mode="json")
        yield collector.emit("run_completed", **completed_payload).to_sse()
        return

    sources = tuple(
        GenerationSource(source_id=index, content=hit.content)
        for index, hit in enumerate(selected, 1)
    )
    gen_started = monotonic()
    ttft_ms: float | None = None
    draft: GeneratedAnswer | None = None

    try:
        stream_fn = getattr(generation_provider, "iter_answer_stream", None)
        if callable(stream_fn):
            for kind, value in stream_fn(question.strip(), sources):
                if kind == "delta" and isinstance(value, str) and value:
                    if ttft_ms is None:
                        ttft_ms = round((monotonic() - gen_started) * 1000, 2)
                    yield collector.emit("token_delta", delta=value).to_sse()
                elif kind == "draft":
                    draft_obj, provider_ttft = value  # type: ignore[misc]
                    draft = draft_obj
                    if ttft_ms is None and provider_ttft is not None:
                        ttft_ms = round(float(provider_ttft), 2)
        else:
            draft = generation_provider.generate_answer(question.strip(), sources)
            ttft_ms = round((monotonic() - gen_started) * 1000, 2)
            if isinstance(draft, GeneratedAnswer) and draft.answer:
                yield collector.emit("token_delta", delta=draft.answer).to_sse()
    except GenerationConfigurationError:
        yield collector.emit("run_failed", stage="generation", error_code="generation_configuration_invalid").to_sse()
        return
    except GenerationTimeoutError:
        yield collector.emit("run_failed", stage="generation", error_code="generation_timeout").to_sse()
        return
    except GenerationError as exc:
        yield collector.emit("run_failed", stage="generation", error_code="generation_failed", detail=str(exc)).to_sse()
        return

    generation_ms = round((monotonic() - gen_started) * 1000, 2)
    verify_started = monotonic()
    try:
        if not isinstance(draft, GeneratedAnswer):
            raise GenerationError("生成服务返回的草稿类型无效")
        validated_draft = GeneratedAnswer.model_validate(draft.model_dump(warnings=False), strict=True)
        verified_citations = (
            [] if validated_draft.abstained else _validate_citations(validated_draft, selected)
        )
    except (ValidationError, GenerationError, TypeError, ValueError) as exc:
        verification_ms = round((monotonic() - verify_started) * 1000, 2)
        yield collector.emit(
            "citation_rejected",
            reason="grounding_validation_failed",
            detail=str(exc),
            verification_ms=verification_ms,
        ).to_sse()
        yield collector.emit(
            "run_failed",
            stage="verification",
            error_code="citation_grounding_failed",
            detail=str(exc),
        ).to_sse()
        return

    verification_ms = round((monotonic() - verify_started) * 1000, 2)
    final_answer = ABSTENTION_MESSAGE if validated_draft.abstained else validated_draft.answer
    serialized_citations = _serialize_citations(verified_citations)
    yield collector.emit(
        "citation_verified",
        abstained=validated_draft.abstained,
        citation_count=len(serialized_citations),
        verification_ms=verification_ms,
    ).to_sse()

    total_ms = round((monotonic() - total_started) * 1000, 2)
    latency = LatencyBreakdown(
        embedding_ms=embedding_ms,
        retrieval_ms=retrieval_ms,
        rerank_ms=round(rerank_ms, 2),
        ttft_ms=ttft_ms,
        generation_ms=generation_ms,
        verification_ms=verification_ms,
        total_ms=total_ms,
    )
    completed_payload = {
        "answer": final_answer,
        "abstained": validated_draft.abstained,
        "citations": serialized_citations,
        "latency": latency.model_dump(mode="json"),
    }
    if include_replay_bundle:
        bundle = ReplayTraceBundle(
            trace_id=collector.trace_id,
            mode="answer",
            question=question,
            strategy=strategy,
            top_k=top_k,
            selected_sources=recorded_sources,
            draft_output=validated_draft.model_dump(mode="json"),
            final_answer=final_answer,
            abstained=validated_draft.abstained,
            citations=serialized_citations,
            status="completed",
            latency=latency,
            events=list(collector.events),
        ).seal()
        completed_payload["replay_bundle"] = bundle.model_dump(mode="json")
    yield collector.emit("run_completed", **completed_payload).to_sse()


def stream_agent_run_events(
    *,
    trace_id: str | None,
    session: Session,
    embedding_provider: EmbeddingProvider,
    generation_provider: GenerationProvider,
    planner_provider: PlannerProvider,
    rerank_provider: RerankProvider | None,
    mcp_client: McpSearchClient | None,
    workspace_id: UUID,
    knowledge_base_id: UUID,
    question: str,
    max_steps: int = 4,
    strategy: SearchStrategy = "vector",
    rerank: bool = False,
    search_backend: str = "local",
    enable_fallback: bool = True,
    max_context_characters: int = MAX_AGENT_CHARACTERS,
    include_replay_bundle: bool = True,
) -> Iterator[str]:
    """执行受控 Agent 循环并产出包含决策、工具调用、MCP 降级与耗时拆解的 SSE TraceEvent 流。"""
    collector = TraceCollector(trace_id=trace_id)
    pending_sse: list[str] = []
    fallbacks: list[ToolFallbackRecord] = []

    def push_event(kind: Any, payload: dict[str, Any]) -> None:
        pending_sse.append(collector.emit(kind, **payload).to_sse())

    yield collector.emit(
        "run_started",
        mode="agent_run",
        strategy=strategy,
        max_steps=max_steps,
        search_backend=search_backend,
        enable_fallback=enable_fallback,
    ).to_sse()

    timed_emb = _TimedEmbeddingProxy(embedding_provider)
    local_tool = KnowledgeSearchTool(
        session,
        timed_emb,
        workspace_id,
        knowledge_base_id,
        strategy=strategy,
        rerank=rerank,
        rerank_provider=rerank_provider,
    )
    registry = ToolRegistry()
    if search_backend == "mcp" and mcp_client is not None:
        mcp_tool = McpKnowledgeSearchTool(
            session, mcp_client, workspace_id, knowledge_base_id, strategy=strategy
        )
        if enable_fallback:
            def on_fb(rec: ToolFallbackRecord) -> None:
                fallbacks.append(rec)
                push_event("fallback_triggered", rec.model_dump(mode="json"))

            registry.register(FallbackSearchTool(mcp_tool, local_tool, on_fallback=on_fb))
        else:
            registry.register(mcp_tool)
    else:
        registry.register(local_tool)
    registry.register(CalculatorTool())

    total_started = monotonic()
    try:
        outcome = run_agent(
            planner_provider,
            generation_provider,
            registry,
            question,
            max_steps=max_steps,
            max_evidence_characters=min(max_context_characters, MAX_AGENT_CHARACTERS),
            event_observer=push_event,
        )
    except (PlannerConfigurationError, GenerationConfigurationError, RerankConfigurationError):
        for frame in pending_sse:
            yield frame
        yield collector.emit("run_failed", stage="configuration", error_code="provider_configuration_invalid").to_sse()
        return

    for frame in pending_sse:
        yield frame

    planner_ms = round(sum(float(step.planner_ms or 0.0) for step in outcome.steps), 2)
    tool_ms = round(
        sum(float(step.execution_ms or 0.0) for step in outcome.steps if step.action == "tool"),
        2,
    )
    finish_ms = round(
        sum(float(step.execution_ms or 0.0) for step in outcome.steps if step.action == "finish"),
        2,
    )
    total_ms = round((monotonic() - total_started) * 1000, 2)
    latency = LatencyBreakdown(
        embedding_ms=round(timed_emb.embedding_ms, 2),
        planner_ms=planner_ms,
        tool_execution_ms=tool_ms,
        generation_ms=finish_ms,
        total_ms=total_ms,
    )

    citations_out = _serialize_citations(outcome.result.citations) if outcome.result else []
    if outcome.result is not None:
        yield collector.emit(
            "citation_verified",
            abstained=outcome.result.abstained,
            citation_count=len(citations_out),
        ).to_sse()

    steps_json = [step.model_dump(mode="json", exclude_none=True) for step in outcome.steps]
    summary_payload: dict[str, Any] = {
        "run_id": str(outcome.run_id),
        "status": outcome.status,
        "stop_reason": outcome.stop_reason,
        "answer": outcome.result.answer if outcome.result else None,
        "abstained": outcome.result.abstained if outcome.result else None,
        "citations": citations_out,
        "steps": steps_json,
        "fallbacks": [item.model_dump(mode="json") for item in fallbacks],
        "latency": latency.model_dump(mode="json"),
    }
    if include_replay_bundle:
        bundle_status = "completed" if outcome.status == "completed" else ("stopped" if outcome.status == "stopped" else "failed")
        bundle = ReplayTraceBundle(
            trace_id=collector.trace_id,
            mode="agent_run",
            question=question,
            strategy=strategy,
            top_k=5,
            final_answer=outcome.result.answer if outcome.result else None,
            abstained=outcome.result.abstained if outcome.result else None,
            citations=citations_out,
            agent_steps=steps_json,
            fallbacks=fallbacks,
            status=bundle_status,
            error_code=outcome.stop_reason if outcome.status != "completed" else None,
            latency=latency,
            events=list(collector.events),
        ).seal()
        summary_payload["replay_bundle"] = bundle.model_dump(mode="json")

    if outcome.status == "failed":
        yield collector.emit("run_failed", stage="agent_loop", error_code=outcome.stop_reason or "agent_failed", **summary_payload).to_sse()
    else:
        yield collector.emit("run_completed", **summary_payload).to_sse()
