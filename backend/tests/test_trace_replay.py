"""验证 ReplayTraceBundle 篡改检测、回归规则拦截与 Scorecard 统计。"""

from uuid import UUID

from app.evaluation.replay import evaluate_replay_scorecard, replay_answer_bundle
from app.observability.runtime_trace import LatencyBreakdown, RecordedSourceSnapshot, ReplayTraceBundle


CHUNK_ID = UUID("00000000-0000-0000-0000-000000000801")
DOC_ID = UUID("00000000-0000-0000-0000-000000000802")


def _sample_bundle(*, quote: str = "住宿上限为每晚 650 元") -> ReplayTraceBundle:
    content = "北上广深普通员工住宿上限为每晚 650 元，须附合规增值税专用发票。"
    start = content.find(quote) if quote in content else 0
    return ReplayTraceBundle(
        trace_id="trace-replay-1",
        mode="answer",
        question="一线城市住宿报销标准？",
        strategy="pg_hybrid",
        top_k=5,
        selected_sources=[
            RecordedSourceSnapshot(
                source_id=1,
                chunk_id=CHUNK_ID,
                document_id=DOC_ID,
                document_name="差旅制度.md",
                chunk_index=1,
                content=content,
                start_char=100,
                end_char=100 + len(content),
                distance=0.08,
            )
        ],
        draft_output={
            "answer": "普通员工一线城市住宿上限为每晚 650 元。",
            "abstained": False,
            "citations": [{"source_id": 1, "quote": quote}],
        },
        final_answer="普通员工一线城市住宿上限为每晚 650 元。",
        abstained=False,
        citations=[
            {
                "chunk_id": str(CHUNK_ID),
                "document_id": str(DOC_ID),
                "document_name": "差旅制度.md",
                "chunk_index": 1,
                "quote": quote,
                "start_char": 100 + start,
                "end_char": 100 + start + len(quote),
            }
        ],
        status="completed",
        latency=LatencyBreakdown(ttft_ms=42.0, generation_ms=110.0, total_ms=135.0),
    ).seal()


def test_replay_passes_valid_sealed_bundle_and_detects_tampering() -> None:
    valid = _sample_bundle()
    verdict = replay_answer_bundle(valid)
    assert verdict.passed and verdict.digest_valid and verdict.reason is None

    # 篡改录制包答案但未重签摘要 -> 必须被摘要核验直接拒绝
    tampered = valid.model_copy(update={"final_answer": "被手工篡改的答案"})
    tampered_verdict = replay_answer_bundle(tampered)
    assert not tampered_verdict.digest_valid and not tampered_verdict.passed
    assert tampered_verdict.reason == "bundle_sha256_mismatch"


def test_replay_catches_historical_short_number_spoof_under_hardened_verifier() -> None:
    # 模拟旧版放行了纯数字引用 "650" 的历史录制包，在新版加固核验器下重放应被准确拦截为回归风险
    legacy_spoof = _sample_bundle(quote="650")
    scorecard = evaluate_replay_scorecard([_sample_bundle(), legacy_spoof])
    assert scorecard.total_cases == 2
    assert scorecard.passed_count == 1
    assert scorecard.rejected_on_replay_count == 1
    assert scorecard.p50_ttft_ms == 42.0
    assert scorecard.p95_total_ms == 135.0
