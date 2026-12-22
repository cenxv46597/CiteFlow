"""把检索结果作为证据生成答案，并核对模型引用的真实出处。"""

from dataclasses import dataclass
import re
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.knowledge.context import (
    AnswerContextLimitError,
    DEFAULT_CONTEXT_CHARACTERS,
    MAX_CONTEXT_CHARACTERS,
    select_context as _select_context,
)
from app.knowledge.retrieval import SearchHit, SearchStrategy
from app.knowledge.search_pipeline import search_with_reranking
from app.providers.reranking import RerankProvider, RerankTrace
from app.providers.embeddings import EmbeddingProvider
from app.providers.generation import (
    GeneratedAnswer,
    GenerationError,
    GenerationProvider,
    GenerationSource,
)


ABSTENTION_MESSAGE = "目前检索到的资料不足以确认这个问题的答案。"
MIN_PARTIAL_QUOTE_SUBSTANTIVE_CHARS = 4
MIN_PARTIAL_QUOTE_LEXICAL_CHARS = 2


@dataclass(frozen=True, slots=True)
class AnswerCitation:
    chunk_id: UUID
    document_id: UUID
    document_name: str
    chunk_index: int
    quote: str
    start_char: int
    end_char: int


@dataclass(frozen=True, slots=True)
class AnswerResult:
    answer: str
    abstained: bool
    citations: list[AnswerCitation]
    reranking: RerankTrace | None = None


def _substantive_counts(text: str) -> tuple[int, int]:
    """返回 (字母数字汉字总数, 非纯数字的文字字符数)，用于拦截短词或纯数字伪造引用。"""
    alnum_count = sum(1 for ch in text if ch.isalnum())
    lexical_count = sum(1 for ch in text if ch.isalpha())
    return alnum_count, lexical_count


def _locate_quote_span(content: str, quote: str) -> tuple[int, int] | None:
    """优先精确子串匹配；若因 PDF/Markdown 跨行换行符被归一为空格导致失配，则按索引表还原原文精确区间。"""
    exact = content.find(quote)
    if exact >= 0:
        return exact, exact + len(quote)

    trimmed = quote.strip()
    if not trimmed:
        return None
    norm_quote = re.sub(r"\s+", " ", trimmed)
    if not norm_quote:
        return None

    norm_chars: list[str] = []
    orig_starts: list[int] = []
    orig_ends: list[int] = []
    idx = 0
    length = len(content)
    while idx < length:
        if content[idx].isspace():
            ws_start = idx
            while idx < length and content[idx].isspace():
                idx += 1
            norm_chars.append(" ")
            orig_starts.append(ws_start)
            orig_ends.append(idx)
        else:
            norm_chars.append(content[idx])
            orig_starts.append(idx)
            orig_ends.append(idx + 1)
            idx += 1

    norm_content = "".join(norm_chars)
    pos = norm_content.find(norm_quote)
    if pos >= 0:
        end_pos = pos + len(norm_quote) - 1
        return orig_starts[pos], orig_ends[end_pos]

    # 兼容 PDF 中英文全半角标点与多余空格差异（仅用于定位，最终仍返回原文精确切片）
    punct_map = str.maketrans({
        "，": ",", "。": ".", "；": ";", "：": ":", "！": "!", "？": "?",
        "（": "(", "）": ")", "“": '"', "”": '"', "‘": "'", "’": "'",
        "－": "-", "—": "-", "　": " ",
    })
    fuzzy_content = norm_content.translate(punct_map)
    fuzzy_quote = norm_quote.translate(punct_map)
    pos = fuzzy_content.find(fuzzy_quote)
    if pos >= 0:
        end_pos = pos + len(fuzzy_quote) - 1
        return orig_starts[pos], orig_ends[end_pos]

    # Step 3：兼容 PDF 排版在中文词内硬插入换行符（例如 pypdf 提取为 "内部名\n单系统"），
    # 去掉全部空白并做标点归一后定位，但仍严格返回原文本的精确连续切片 [start_char, end_char)。
    ws_free_chars: list[str] = []
    ws_free_orig_starts: list[int] = []
    ws_free_orig_ends: list[int] = []
    for idx, ch in enumerate(content):
        if not ch.isspace():
            ws_free_chars.append(ch.translate(punct_map))
            ws_free_orig_starts.append(idx)
            ws_free_orig_ends.append(idx + 1)
    ws_free_content = "".join(ws_free_chars)
    ws_free_quote = "".join(ch.translate(punct_map) for ch in trimmed if not ch.isspace())
    if not ws_free_quote:
        return None
    pos = ws_free_content.find(ws_free_quote)
    if pos < 0:
        return None
    end_pos = pos + len(ws_free_quote) - 1
    return ws_free_orig_starts[pos], ws_free_orig_ends[end_pos]


def _validate_citations(draft: GeneratedAnswer, selected: list[SearchHit]) -> list[AnswerCitation]:
    citations: list[AnswerCitation] = []
    seen: set[tuple[int, str]] = set()
    seen_spans: set[tuple[int, int, int]] = set()
    for citation in draft.citations:
        if citation.source_id > len(selected):
            raise GenerationError("生成结果引用了本次证据之外的来源")
        raw_key = (citation.source_id, citation.quote)
        if raw_key in seen:
            raise GenerationError("生成结果包含重复引用")
        seen.add(raw_key)

        hit = selected[citation.source_id - 1]
        span = _locate_quote_span(hit.content, citation.quote)
        if span is None:
            raise GenerationError("生成结果的引文不在对应原文中")
        local_start, local_end = span
        verbatim_quote = hit.content[local_start:local_end]

        span_key = (citation.source_id, local_start, local_end)
        if span_key in seen_spans:
            raise GenerationError("生成结果包含重复引用")
        seen_spans.add(span_key)

        # 除非完整引用整个短块，否则局部引用必须包含足够实质语义跨度，拒绝单字或孤立数字伪匹配。
        if verbatim_quote.strip() != hit.content.strip():
            chunk_alnum, chunk_lexical = _substantive_counts(hit.content)
            quote_alnum, quote_lexical = _substantive_counts(verbatim_quote)
            if (
                chunk_alnum >= MIN_PARTIAL_QUOTE_SUBSTANTIVE_CHARS
                and quote_alnum < MIN_PARTIAL_QUOTE_SUBSTANTIVE_CHARS
            ):
                raise GenerationError("生成结果的引文跨度过短，不足以构成有效证据")
            if (
                chunk_lexical >= MIN_PARTIAL_QUOTE_LEXICAL_CHARS
                and quote_lexical < MIN_PARTIAL_QUOTE_LEXICAL_CHARS
            ):
                raise GenerationError("生成结果的引文缺少文字语境，禁止仅引用孤立数字或符号")

        start_char = hit.start_char + local_start
        citations.append(
            AnswerCitation(
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                document_name=hit.document_name,
                chunk_index=hit.chunk_index,
                quote=verbatim_quote,
                start_char=start_char,
                end_char=start_char + len(verbatim_quote),
            )
        )
    return citations


def answer_knowledge_base(
    session: Session,
    embedding_provider: EmbeddingProvider,
    generation_provider: GenerationProvider,
    workspace_id: UUID,
    knowledge_base_id: UUID,
    question: str,
    *,
    top_k: int = 5,
    strategy: SearchStrategy = "vector",
    max_context_characters: int = DEFAULT_CONTEXT_CHARACTERS,
    rerank: bool = False,
    candidate_k: int = 20,
    rerank_provider: RerankProvider | None = None,
) -> AnswerResult:
    """按本次检索的文本快照回答；模型请求期间没有活动数据库事务。

    引文存在不代表答案语义一定被支持。提示词要求证据不足或冲突时弃答，
    真实模型的证据判断和回答质量仍需使用标注问题评估。
    """
    if type(max_context_characters) is not int or not 1 <= max_context_characters <= MAX_CONTEXT_CHARACTERS:
        raise AnswerContextLimitError("回答上下文预算配置无效")
    search_result = search_with_reranking(
        session, embedding_provider, workspace_id, knowledge_base_id, question,
        top_k=top_k, strategy=strategy,
        rerank=rerank, candidate_k=candidate_k, rerank_provider=rerank_provider,
    )
    return answer_from_hits(generation_provider, question, search_result.results,
                            max_context_characters=max_context_characters, reranking=search_result.reranking)


def answer_from_hits(
    generation_provider: GenerationProvider, question: str, hits: list[SearchHit], *,
    max_context_characters: int = DEFAULT_CONTEXT_CHARACTERS, reranking: RerankTrace | None = None,
) -> AnswerResult:
    """直接使用已检索快照生成，智能体结束时无需再检索一次。"""
    if type(max_context_characters) is not int or not 1 <= max_context_characters <= MAX_CONTEXT_CHARACTERS:
        raise AnswerContextLimitError("回答上下文预算配置无效")
    if not isinstance(question, str) or not 1 <= len(question.strip()) <= 2000:
        raise GenerationError("待回答问题无效")
    if not hits:
        return AnswerResult(ABSTENTION_MESSAGE, True, [], reranking)
    selected = _select_context(hits, max_context_characters)
    sources = tuple(
        GenerationSource(source_id=index, content=hit.content)
        for index, hit in enumerate(selected, 1)
    )
    draft = generation_provider.generate_answer(question.strip(), sources)
    # 在业务边界再次校验，其他 provider 也必须遵守相同规则。
    try:
        if not isinstance(draft, GeneratedAnswer):
            raise GenerationError("生成服务返回的草稿类型无效")
        draft = GeneratedAnswer.model_validate(draft.model_dump(warnings=False), strict=True)
    except (ValidationError, TypeError, ValueError):
        raise GenerationError("生成服务返回的草稿格式无效") from None
    if draft.abstained:
        return AnswerResult(ABSTENTION_MESSAGE, True, [], reranking)
    return AnswerResult(draft.answer, False, _validate_citations(draft, selected), reranking)
