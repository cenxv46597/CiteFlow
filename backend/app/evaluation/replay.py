"""Trace 录制包的离线完整性核验、确定性重放（Replay）与周期回归记分卡（Scorecard）。"""

from collections.abc import Sequence
from dataclasses import dataclass
import statistics
from typing import Any
from uuid import UUID

from app.knowledge.answers import AnswerResult, answer_from_hits
from app.knowledge.retrieval import SearchHit
from app.observability.runtime_trace import ReplayTraceBundle
from app.providers.generation import (
    GeneratedAnswer,
    GenerationError,
    GenerationProvider,
    GenerationSource,
)


class TraceReplayError(ValueError):
    """录制包摘要损坏或结构不满足回放契约。"""


class _RecordedDraftProvider:
    """回放录制当时的原始模型输出草稿，验证当前服务端核验规则是否产生回归漂移。"""

    def __init__(self, draft_output: dict[str, Any] | None) -> None:
        self._draft_output = draft_output

    def generate_answer(self, question: str, sources: Sequence[GenerationSource]) -> GeneratedAnswer:
        if self._draft_output is None:
            return GeneratedAnswer(answer="", abstained=True, citations=[])
        return GeneratedAnswer.model_validate(self._draft_output)


@dataclass(frozen=True, slots=True)
class ReplayCaseVerdict:
    trace_id: str
    digest_valid: bool
    passed: bool
    abstention_drift: bool
    citation_drift: bool
    rejected_on_replay: bool
    reason: str | None


@dataclass(frozen=True, slots=True)
class ReplayScorecard:
    total_cases: int
    digest_valid_count: int
    passed_count: int
    abstention_drift_count: int
    citation_drift_count: int
    rejected_on_replay_count: int
    fallback_run_count: int
    p50_ttft_ms: float | None
    p95_total_ms: float | None
    verdicts: tuple[ReplayCaseVerdict, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_cases": self.total_cases,
            "digest_valid_count": self.digest_valid_count,
            "passed_count": self.passed_count,
            "pass_rate": round(self.passed_count / self.total_cases, 4) if self.total_cases else 0.0,
            "abstention_drift_count": self.abstention_drift_count,
            "citation_drift_count": self.citation_drift_count,
            "rejected_on_replay_count": self.rejected_on_replay_count,
            "fallback_run_count": self.fallback_run_count,
            "p50_ttft_ms": self.p50_ttft_ms,
            "p95_total_ms": self.p95_total_ms,
            "verdicts": [
                {
                    "trace_id": item.trace_id,
                    "digest_valid": item.digest_valid,
                    "passed": item.passed,
                    "abstention_drift": item.abstention_drift,
                    "citation_drift": item.citation_drift,
                    "rejected_on_replay": item.rejected_on_replay,
                    "reason": item.reason,
                }
                for item in self.verdicts
            ],
        }


def _reconstruct_hits(bundle: ReplayTraceBundle) -> list[SearchHit]:
    return [
        SearchHit(
            chunk_id=src.chunk_id,
            document_id=src.document_id,
            document_name=src.document_name,
            chunk_index=src.chunk_index,
            content=src.content,
            start_char=src.start_char,
            end_char=src.end_char,
            distance=src.distance,
            fusion_score=src.fusion_score,
            vector_rank=src.vector_rank,
            lexical_rank=src.lexical_rank,
            section_path=src.section_path,
        )
        for src in bundle.selected_sources
    ]


def replay_answer_bundle(
    bundle: ReplayTraceBundle,
    *,
    override_provider: GenerationProvider | None = None,
    strict_digest: bool = True,
) -> ReplayCaseVerdict:
    """对单条问答录制包执行摘要校验与确定性重放核验。"""
    digest_valid = bool(bundle.bundle_sha256) and bundle.bundle_sha256 == bundle.compute_digest()
    if strict_digest and not digest_valid:
        return ReplayCaseVerdict(
            trace_id=bundle.trace_id,
            digest_valid=False,
            passed=False,
            abstention_drift=False,
            citation_drift=False,
            rejected_on_replay=False,
            reason="bundle_sha256_mismatch",
        )

    if bundle.mode != "answer":
        # Agent 运行包核验终态状态机一致性与引用非空不变式
        valid_agent = (
            bundle.status in ("completed", "stopped")
            and (bundle.abstained is not False or len(bundle.citations) > 0 or not bundle.selected_sources)
        )
        return ReplayCaseVerdict(
            trace_id=bundle.trace_id,
            digest_valid=digest_valid,
            passed=valid_agent,
            abstention_drift=False,
            citation_drift=False,
            rejected_on_replay=not valid_agent,
            reason=None if valid_agent else "agent_terminal_contract_invalid",
        )

    hits = _reconstruct_hits(bundle)
    provider = override_provider or _RecordedDraftProvider(bundle.draft_output)
    try:
        replayed: AnswerResult = answer_from_hits(
            provider,
            bundle.question,
            hits,
            max_context_characters=max(12000, sum(len(h.content) for h in hits) or 1),
        )
    except GenerationError as exc:
        return ReplayCaseVerdict(
            trace_id=bundle.trace_id,
            digest_valid=digest_valid,
            passed=False,
            abstention_drift=False,
            citation_drift=True,
            rejected_on_replay=True,
            reason=str(exc),
        )

    abstention_drift = replayed.abstained != bundle.abstained
    expected_spans = [
        (str(c["chunk_id"]), int(c["start_char"]), int(c["end_char"]), str(c["quote"]))
        for c in bundle.citations
    ]
    replayed_spans = [
        (str(c.chunk_id), c.start_char, c.end_char, c.quote)
        for c in replayed.citations
    ]
    citation_drift = (override_provider is None) and (expected_spans != replayed_spans)
    passed = digest_valid and not abstention_drift and not citation_drift
    reason = (
        "abstention_drift"
        if abstention_drift
        else ("citation_span_drift" if citation_drift else None)
    )
    return ReplayCaseVerdict(
        trace_id=bundle.trace_id,
        digest_valid=digest_valid,
        passed=passed,
        abstention_drift=abstention_drift,
        citation_drift=citation_drift,
        rejected_on_replay=False,
        reason=reason,
    )


def evaluate_replay_scorecard(
    bundles: Sequence[ReplayTraceBundle],
    *,
    override_provider: GenerationProvider | None = None,
) -> ReplayScorecard:
    """批量回放 Trace 集合并输出回归通过率、漂移计数及 TTFT/总耗时分位数记分卡。"""
    if not bundles:
        raise TraceReplayError("回放集合不能为空")
    verdicts = tuple(
        replay_answer_bundle(bundle, override_provider=override_provider)
        for bundle in bundles
    )
    ttfts = sorted(
        float(b.latency.ttft_ms)
        for b in bundles
        if b.latency.ttft_ms is not None
    )
    totals = sorted(float(b.latency.total_ms) for b in bundles)

    p50_ttft = round(statistics.median(ttfts), 2) if ttfts else None
    if totals:
        p95_idx = min(len(totals) - 1, max(0, int(round(0.95 * (len(totals) - 1)))))
        p95_total = round(totals[p95_idx], 2)
    else:
        p95_total = None

    return ReplayScorecard(
        total_cases=len(verdicts),
        digest_valid_count=sum(1 for v in verdicts if v.digest_valid),
        passed_count=sum(1 for v in verdicts if v.passed),
        abstention_drift_count=sum(1 for v in verdicts if v.abstention_drift),
        citation_drift_count=sum(1 for v in verdicts if v.citation_drift),
        rejected_on_replay_count=sum(1 for v in verdicts if v.rejected_on_replay),
        fallback_run_count=sum(1 for b in bundles if b.fallbacks),
        p50_ttft_ms=p50_ttft,
        p95_total_ms=p95_total,
        verdicts=verdicts,
    )
