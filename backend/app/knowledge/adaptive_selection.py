"""动态候选截断（按相关性分数断崖 + 按问句复杂度路由 + 多样性上限）。

目标：用尽量少的上下文段落覆盖尽量多的目标文档，兼顾召回率、噪音与 Token 成本。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re

from app.knowledge.retrieval import SearchHit


COMPLEX_QUERY_RE = re.compile(
    r"(区别|差异|对比|比较|分别|各自|同时|以及|并且|另外|还有|"
    r"新旧|版本|替代|废止|修订|补充通知|例外|冲突|优先|跨城|异地|综合|汇总|全部|哪些)"
)


@dataclass(frozen=True, slots=True)
class DynamicSelectionTrace:
    """记录本次动态截断的决策依据，便于评测与排障。"""

    selected_count: int
    candidate_count: int
    routed_max_k: int
    is_complex_query: bool
    cutoff_reason: str  # "min_k" | "score_ratio" | "score_gap" | "max_k" | "exhausted"


def is_complex_query(query: str) -> bool:
    """轻量零成本启发式判断：识别多跳、对比、版本替代或枚举类问句。"""
    q = query.strip()
    if len(q) >= 48:
        return True
    if q.count("？") + q.count("?") >= 2:
        return True
    return bool(COMPLEX_QUERY_RE.search(q))


def estimate_query_max_k(
    query: str,
    *,
    simple_max_k: int = 5,
    complex_max_k: int = 8,
) -> tuple[int, bool]:
    """根据问句复杂度返回动态上限 max_k。"""
    complex_flag = is_complex_query(query)
    return (complex_max_k if complex_flag else simple_max_k), complex_flag


def _relevance_score(hit: SearchHit) -> float:
    """统一转换为“越大越相关”的分数：混合检索用 RRF fusion_score，纯向量用 1 - cosine_distance。"""
    if hit.fusion_score is not None:
        return float(hit.fusion_score)
    return float(1.0 - hit.distance)


def select_dynamic_cutoff(
    hits: Sequence[SearchHit],
    *,
    min_k: int = 2,
    max_k: int = 8,
    score_ratio: float = 0.60,
    max_gap_drop: float = 0.25,
    query: str | None = None,
) -> tuple[list[SearchHit], DynamicSelectionTrace]:
    """按相关性分数比例与相邻断崖动态截断候选段落。

    - 至少保留 min_k 段（候选不足时全部保留）；
    - 从第 min_k + 1 段起，若相对最高分低于 score_ratio，或相对上一段骤降超过 max_gap_drop * top_score，立即截断；
    - 始终不超过 max_k 段。
    """
    if not hits:
        return [], DynamicSelectionTrace(0, 0, max_k, False, "exhausted")

    routed_max_k = max_k
    complex_flag = False
    if query is not None:
        routed_max_k, complex_flag = estimate_query_max_k(
            query,
            simple_max_k=min(5, max_k),
            complex_max_k=max_k,
        )

    effective_max = max(1, min(routed_max_k, len(hits)))
    effective_min = max(1, min(min_k, effective_max))
    scores = [_relevance_score(h) for h in hits[:effective_max]]
    top_score = scores[0]

    selected: list[SearchHit] = list(hits[:effective_min])
    cutoff_reason = "exhausted" if len(hits) <= effective_min else "max_k"

    if top_score <= 0:
        # 极端情况下分数非正，直接按 effective_min 返回，避免比例判断失真
        return selected, DynamicSelectionTrace(
            len(selected), len(hits), routed_max_k, complex_flag, "min_k"
        )

    for idx in range(effective_min, effective_max):
        cur = scores[idx]
        prev = scores[idx - 1]
        if cur < top_score * score_ratio:
            cutoff_reason = "score_ratio"
            break
        if (prev - cur) > top_score * max_gap_drop:
            cutoff_reason = "score_gap"
            break
        selected.append(hits[idx])

    if len(selected) == len(hits) and len(selected) < routed_max_k:
        cutoff_reason = "exhausted"
    elif len(selected) == effective_max and cutoff_reason not in ("score_ratio", "score_gap"):
        cutoff_reason = "max_k"

    return selected, DynamicSelectionTrace(
        selected_count=len(selected),
        candidate_count=len(hits),
        routed_max_k=routed_max_k,
        is_complex_query=complex_flag,
        cutoff_reason=cutoff_reason,
    )
