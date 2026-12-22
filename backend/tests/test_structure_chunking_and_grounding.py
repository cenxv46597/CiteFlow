"""验证 structure-v2 结构感知切块（章节面包屑、表格行保护、原文偏移不变式）与引文防伪加固。"""

from uuid import UUID, uuid4

import pytest

from app.knowledge.answers import AnswerResult, answer_from_hits
from app.knowledge.chunking import (
    STRUCTURE_CHUNKING_VERSION,
    chunking_version_for,
    format_contextual_text,
    split_structured_text,
    split_text,
)
from app.knowledge.retrieval import SearchHit
from app.providers.generation import GeneratedAnswer, GeneratedCitation, GenerationError, GenerationSource


DOC_ID = UUID("00000000-0000-0000-0000-000000000099")


class _StubGeneration:
    def __init__(self, draft: GeneratedAnswer) -> None:
        self._draft = draft

    def generate_answer(self, question: str, sources: tuple[GenerationSource, ...]) -> GeneratedAnswer:
        return self._draft


def _hit(content: str, *, start_char: int = 100) -> SearchHit:
    return SearchHit(
        chunk_id=uuid4(),
        document_id=DOC_ID,
        document_name="差旅报销管理制度.md",
        chunk_index=1,
        content=content,
        start_char=start_char,
        end_char=start_char + len(content),
        distance=0.12,
    )


def test_structure_chunking_tracks_markdown_and_chinese_section_breadcrumbs() -> None:
    doc = (
        "# 企业差旅报销管理制度\n\n"
        "总则：本制度适用于全体正式员工。\n\n"
        "## 第三章 住宿报销标准\n\n"
        "### 3.1 一线城市标准\n"
        "北上广深出差，普通员工住宿上限为每晚 650 元，总监级可上浮 20%。\n\n"
        "### 3.2 二线城市标准\n"
        "省会及计划单列市出差，普通员工住宿上限为每晚 450 元，须提供增值税专用发票。\n"
    )
    chunks = split_text(DOC_ID, doc, chunk_size=120, overlap=20, strategy="structure")
    assert chunking_version_for("structure") == STRUCTURE_CHUNKING_VERSION
    assert len(chunks) >= 3

    for idx, chunk in enumerate(chunks, 1):
        assert chunk.chunk_index == idx
        assert 0 <= chunk.start_char < chunk.end_char <= len(doc)
        assert doc[chunk.start_char : chunk.end_char] == chunk.content
        assert len(chunk.content) <= 120

    tier1 = next(c for c in chunks if "650 元" in c.content)
    assert tier1.section_path == "企业差旅报销管理制度 > 第三章 住宿报销标准 > 3.1 一线城市标准"
    contextual = format_contextual_text(tier1.content, tier1.section_path)
    assert contextual.startswith("[企业差旅报销管理制度 > 第三章 住宿报销标准 > 3.1 一线城市标准]\n")

    tier2 = next(c for c in chunks if "450 元" in c.content)
    assert tier2.section_path == "企业差旅报销管理制度 > 第三章 住宿报销标准 > 3.2 二线城市标准"
    assert "650 元" not in tier2.content


def test_structure_chunking_protects_markdown_table_rows_without_mid_cell_cuts() -> None:
    table_doc = (
        "# 费用核销手册\n"
        "## 2.1 职级补贴对照表\n"
        "| 职级 | 一线城市住宿(元/晚) | 伙食补贴(元/天) | 审批要求 |\n"
        "| --- | --- | --- | --- |\n"
        "| P5-P6 工程师 | 550 | 100 | 部门主管审批 |\n"
        "| P7-P8 专家 | 750 | 150 | 部门总监审批 |\n"
        "| P9 及以上负责人 | 1100 | 200 | 分管副总裁审批 |\n"
    )
    chunks = split_structured_text(DOC_ID, table_doc, chunk_size=130, overlap=20)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert table_doc[chunk.start_char : chunk.end_char] == chunk.content
        assert chunk.section_path is not None
        assert chunk.section_path.startswith("费用核销手册 > 2.1 职级补贴对照表")
        for line in chunk.content.splitlines():
            stripped = line.strip()
            if stripped.startswith("|"):
                assert stripped.endswith("|"), f"表格行被拦腰截断: {line!r}"
    assert any("表头: 职级 / 一线城市住宿(元/晚) / 伙食补贴(元/天) / 审批要求" in (c.section_path or "") for c in chunks)


def test_citation_validation_rejects_short_word_and_bare_number_spoofing() -> None:
    hit = _hit("普通员工一线城市住宿报销上限为每晚 650 元，须附合规增值税专用发票。", start_char=200)

    # 仅引用孤立数字 "650" 企图伪造证据通过率 -> 必须拦截
    bare_number = GeneratedAnswer(
        answer="住宿补贴每天发 650 元现金无需发票。",
        abstained=False,
        citations=[GeneratedCitation(source_id=1, quote="650")],
    )
    with pytest.raises(GenerationError, match="跨度过短|缺少文字语境"):
        answer_from_hits(_StubGeneration(bare_number), "住宿标准是多少？", [hit])

    # 仅引用四位年份纯数字 "2026" -> 必须拦截
    hit_with_year = _hit("2026 年度差旅住宿报销上限为每晚 650 元。", start_char=50)
    year_only = GeneratedAnswer(
        answer="2026 年取消差旅报销。",
        abstained=False,
        citations=[GeneratedCitation(source_id=1, quote="2026")],
    )
    with pytest.raises(GenerationError, match="缺少文字语境"):
        answer_from_hits(_StubGeneration(year_only), "2026 差旅政策？", [hit_with_year])

    # 仅引用两字泛词 "报销" -> 必须拦截
    generic_two_char = GeneratedAnswer(
        answer="所有消费均可全额报销。",
        abstained=False,
        citations=[GeneratedCitation(source_id=1, quote="报销")],
    )
    with pytest.raises(GenerationError, match="跨度过短"):
        answer_from_hits(_StubGeneration(generic_two_char), "什么能报销？", [hit])


def test_citation_validation_recovers_cross_line_pdf_whitespace_to_exact_verbatim_span() -> None:
    pdf_chunk = "退款步骤：登录企业控制台，在订单详情页面\n点击并提交退款申请，三个工作日内原路退回。"
    hit = _hit(pdf_chunk, start_char=300)
    # 模型将 PDF 换行符 \n 归一成了普通空格
    llm_quote = "在订单详情页面 点击并提交退款申请"
    draft = GeneratedAnswer(
        answer="请在订单详情页面点击并提交退款申请。",
        abstained=False,
        citations=[GeneratedCitation(source_id=1, quote=llm_quote)],
    )
    result: AnswerResult = answer_from_hits(_StubGeneration(draft), "怎么申请退款？", [hit])
    assert not result.abstained
    assert len(result.citations) == 1
    citation = result.citations[0]
    expected_verbatim = "在订单详情页面\n点击并提交退款申请"
    assert citation.quote == expected_verbatim
    assert citation.start_char == 300 + pdf_chunk.index(expected_verbatim)
    assert citation.end_char == citation.start_char + len(expected_verbatim)


def test_citation_validation_recovers_mid_word_chinese_pdf_line_wrap() -> None:
    pdf_chunk = "经办人员通过内部名\n单系统与登记平台交叉校验，发现异常须暂停受理\n。"
    hit = _hit(pdf_chunk, start_char=10)
    llm_quote = "经办人员通过内部名单系统与登记平台交叉校验，发现异常须暂停受理。"
    draft = GeneratedAnswer(
        answer="经办人员须通过内部名单系统与登记平台交叉校验。",
        abstained=False,
        citations=[GeneratedCitation(source_id=1, quote=llm_quote)],
    )
    result = answer_from_hits(_StubGeneration(draft), "受理前怎么核验？", [hit])
    assert not result.abstained
    assert len(result.citations) == 1
    cit = result.citations[0]
    assert cit.quote == pdf_chunk
    assert cit.start_char == 10
    assert cit.end_char == 10 + len(pdf_chunk)


def test_structured_chunking_repeats_table_header_in_continuation_chunks() -> None:
    doc = (
        "# 差旅管理制度\n"
        "## 住宿报销标准\n"
        "| 城市 | 普通员工 | 总监 |\n"
        "| --- | --- | --- |\n"
        "| 北京 | 550 | 900 |\n"
        "| 上海 | 550 | 900 |\n"
        "| 广州 | 480 | 750 |\n"
        "| 深圳 | 500 | 800 |\n"
    )
    chunks = split_structured_text(uuid4(), doc, chunk_size=75, overlap=10)
    assert len(chunks) >= 3
    shenzhen_chunk = next(c for c in chunks if "深圳" in c.content)
    # 偏移量仍与原文 100% 精确对齐
    assert doc[shenzhen_chunk.start_char : shenzhen_chunk.end_char] == shenzhen_chunk.content
    # 跨块切分后，后续子块仍通过 section_path 携带完整表头列名
    assert shenzhen_chunk.section_path is not None
    assert "表头: 城市 / 普通员工 / 总监" in shenzhen_chunk.section_path

