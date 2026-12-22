"""Unit tests for adaptive score-based cutoff and query complexity routing."""

from uuid import uuid4

from app.knowledge.adaptive_selection import (
    estimate_query_max_k,
    is_complex_query,
    select_dynamic_cutoff,
)
from app.knowledge.retrieval import SearchHit


def _hit(score: float, idx: int, *, hybrid: bool = True) -> SearchHit:
    return SearchHit(
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_name=f"A0{idx}_测试.pdf",
        chunk_index=idx,
        content=f"内容 {idx}",
        start_char=0,
        end_char=10,
        distance=max(0.0, 1.0 - score),
        fusion_score=score if hybrid else None,
    )


def test_is_complex_query_detects_multi_hop_and_comparison() -> None:
    assert is_complex_query("成都工程款专户五项必备材料是什么？") is False
    assert is_complex_query("A02和A22对成都工程款专户的要求有什么区别？") is True
    assert is_complex_query("通用专户是谁复核？网点口头同意能先开吗？") is True
    assert estimate_query_max_k("简单问题？", simple_max_k=5, complex_max_k=8) == (5, False)
    assert estimate_query_max_k("请对比新旧版本规定的差异", simple_max_k=5, complex_max_k=8) == (8, True)


def test_dynamic_cutoff_stops_on_score_ratio_drop() -> None:
    hits = [_hit(1.0, 1), _hit(0.92, 2), _hit(0.85, 3), _hit(0.50, 4), _hit(0.45, 5)]
    selected, trace = select_dynamic_cutoff(hits, min_k=2, max_k=8, score_ratio=0.65, max_gap_drop=0.40)
    assert [h.chunk_index for h in selected] == [1, 2, 3]
    assert trace.cutoff_reason == "score_ratio"
    assert trace.selected_count == 3


def test_dynamic_cutoff_stops_on_sharp_gap_drop() -> None:
    hits = [_hit(1.0, 1), _hit(0.95, 2), _hit(0.68, 3), _hit(0.66, 4)]
    selected, trace = select_dynamic_cutoff(hits, min_k=2, max_k=8, score_ratio=0.50, max_gap_drop=0.25)
    assert [h.chunk_index for h in selected] == [1, 2]
    assert trace.cutoff_reason == "score_gap"


def test_dynamic_cutoff_respects_query_routing_and_vector_scores() -> None:
    hits = [_hit(0.9 - i * 0.02, i + 1, hybrid=False) for i in range(10)]
    simple_sel, simple_tr = select_dynamic_cutoff(hits, min_k=2, max_k=8, score_ratio=0.50, query="开户材料是什么？")
    complex_sel, complex_tr = select_dynamic_cutoff(hits, min_k=2, max_k=8, score_ratio=0.50, query="新旧版本开户材料有什么区别？")
    assert len(simple_sel) == 5
    assert simple_tr.routed_max_k == 5
    assert len(complex_sel) == 8
    assert complex_tr.routed_max_k == 8
