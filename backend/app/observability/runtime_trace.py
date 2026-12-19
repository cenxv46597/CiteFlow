"""结构化 Runtime TraceEvent、分段耗时拆解（含 TTFT）、SSE 帧编码与离线回放快照（ReplayTraceBundle）。"""

from collections.abc import Callable
import hashlib
import json
from time import monotonic
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field


TraceEventKind = Literal[
    "run_started",
    "retrieval_completed",
    "planner_decided",
    "tool_started",
    "fallback_triggered",
    "tool_completed",
    "token_delta",
    "citation_verified",
    "citation_rejected",
    "run_completed",
    "run_failed",
]


class LatencyBreakdown(BaseModel):
    model_config = ConfigDict(extra="forbid")

    embedding_ms: float = Field(default=0.0, ge=0.0)
    retrieval_ms: float = Field(default=0.0, ge=0.0)
    rerank_ms: float = Field(default=0.0, ge=0.0)
    planner_ms: float = Field(default=0.0, ge=0.0)
    tool_execution_ms: float = Field(default=0.0, ge=0.0)
    ttft_ms: float | None = Field(default=None, ge=0.0, description="首 Token 响应时间（毫秒）；弃答或未调用生成模型时为空")
    generation_ms: float = Field(default=0.0, ge=0.0)
    verification_ms: float = Field(default=0.0, ge=0.0)
    total_ms: float = Field(default=0.0, ge=0.0)


class TraceEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seq: int = Field(ge=1)
    trace_id: str
    event: TraceEventKind
    elapsed_ms: float = Field(ge=0.0)
    payload: dict[str, Any] = Field(default_factory=dict)

    def to_sse(self) -> str:
        encoded = json.dumps(self.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":"))
        return f"id: {self.seq}\nevent: trace\ndata: {encoded}\n\n"


class RecordedSourceSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: int = Field(ge=1)
    chunk_id: UUID
    document_id: UUID
    document_name: str
    chunk_index: int = Field(ge=1)
    content: str
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    section_path: str | None = None
    distance: float = Field(ge=0.0, le=2.0)
    fusion_score: float | None = None
    vector_rank: int | None = None
    lexical_rank: int | None = None


class ToolFallbackRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str
    from_backend: str
    to_backend: str
    trigger_error: str
    primary_ms: float = Field(ge=0.0)
    fallback_ms: float = Field(ge=0.0)


class ReplayTraceBundle(BaseModel):
    """自包含的运行录制包，支持离线确定性回放（Replay）与回归校验（Verifier Scorecard）。"""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["citeflow-trace-v1"] = "citeflow-trace-v1"
    trace_id: str
    mode: Literal["answer", "agent_run"]
    question: str
    strategy: str
    top_k: int = Field(ge=1)
    empty_reason: str | None = None
    selected_sources: list[RecordedSourceSnapshot] = Field(default_factory=list)
    draft_output: dict[str, Any] | None = None
    final_answer: str | None = None
    abstained: bool | None = None
    citations: list[dict[str, Any]] = Field(default_factory=list)
    agent_steps: list[dict[str, Any]] = Field(default_factory=list)
    fallbacks: list[ToolFallbackRecord] = Field(default_factory=list)
    status: Literal["completed", "stopped", "failed"]
    error_code: str | None = None
    latency: LatencyBreakdown
    events: list[TraceEvent] = Field(default_factory=list)
    bundle_sha256: str = ""

    def compute_digest(self) -> str:
        body = self.model_dump(mode="json", exclude={"bundle_sha256"})
        canonical = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def seal(self) -> "ReplayTraceBundle":
        return self.model_copy(update={"bundle_sha256": self.compute_digest()})


class TraceCollector:
    """单次请求的有序 TraceEvent 收集器，不跨请求共享可变状态。"""

    def __init__(
        self,
        trace_id: str | None = None,
        *,
        sink: Callable[[TraceEvent], None] | None = None,
    ) -> None:
        self.trace_id = trace_id or str(uuid4())
        self._started = monotonic()
        self._seq = 0
        self._sink = sink
        self.events: list[TraceEvent] = []

    def elapsed_ms(self) -> float:
        return round(max(0.0, (monotonic() - self._started) * 1000), 2)

    def emit(self, kind: TraceEventKind, **payload: Any) -> TraceEvent:
        self._seq += 1
        event = TraceEvent(
            seq=self._seq,
            trace_id=self.trace_id,
            event=kind,
            elapsed_ms=self.elapsed_ms(),
            payload=payload,
        )
        self.events.append(event)
        if self._sink is not None:
            self._sink(event)
        return event
