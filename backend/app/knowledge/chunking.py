"""确定性字符切块（character-v1）与结构感知章节面包屑切块（structure-v2）。

切块返回的 [start_char, end_char) 始终精确对应原始解析文本切片，保证数据库
char_length(content) = end_char - start_char 约束与原文高亮偏移 100% 对齐；
章节层级上下文保存在独立的 section_path 字段，供向量化与倒排索引联合编码。
"""

from dataclasses import dataclass
import re
from typing import Literal
from uuid import UUID


DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50
CHUNKING_VERSION = "character-v1"
STRUCTURE_CHUNKING_VERSION = "structure-v2"
MAX_SECTION_PATH_LENGTH = 500
ChunkingStrategy = Literal["character", "structure"]

_MD_HEADING_RE = re.compile(r"^\s*(#{1,6})\s+(.+?)\s*$")
_ZH_PART_RE = re.compile(r"^\s*(第[一二三四五六七八九十百零0-9]+[编篇部分]\s*\S.*)$")
_ZH_CHAPTER_RE = re.compile(r"^\s*(第[一二三四五六七八九十百零0-9]+章\s*\S.*)$")
_ZH_SECTION_RE = re.compile(r"^\s*(?:(第[一二三四五六七八九十百零0-9]+[节条]\s*\S.*)|([一二三四五六七八九十]+、\s*\S.*))$")
_NUM_HEADING_RE = re.compile(r"^\s*(\d+(?:\.\d+){1,3}\s+\S.{0,80})$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")


@dataclass(frozen=True, slots=True)
class TextChunk:
    document_id: UUID
    chunk_index: int
    content: str
    start_char: int
    end_char: int
    section_path: str | None = None


def chunking_version_for(strategy: ChunkingStrategy) -> str:
    if strategy == "character":
        return CHUNKING_VERSION
    if strategy == "structure":
        return STRUCTURE_CHUNKING_VERSION
    raise ValueError("切块策略无效")


def format_contextual_text(content: str, section_path: str | None) -> str:
    """将章节面包屑与块正文组合用于向量化或检索，不改动原文持久化切片。"""
    if section_path and section_path.strip():
        return f"[{section_path.strip()}]\n{content}"
    return content


def _validate_inputs(
    document_id: UUID,
    text: str,
    chunk_size: int,
    overlap: int,
    strategy: str,
) -> None:
    if not isinstance(document_id, UUID):
        raise TypeError("文档标识必须是 UUID")
    if not isinstance(text, str):
        raise TypeError("待切块文本必须是字符串")
    if type(chunk_size) is not int or type(overlap) is not int:
        raise TypeError("块长度与重叠长度必须是整数")
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("块长度必须大于零，重叠长度必须在零与块长度之间，且不等于块长度")
    if strategy not in ("character", "structure"):
        raise ValueError("切块策略必须是 character 或 structure")


def _detect_heading(line: str) -> tuple[int, str] | None:
    stripped = line.strip()
    if not stripped or len(stripped) > 120 or "|" in stripped:
        return None
    md = _MD_HEADING_RE.match(stripped)
    if md:
        level = len(md.group(1))
        title = md.group(2).strip().rstrip("#").strip()
        return (level, title) if title else None
    if _ZH_PART_RE.match(stripped):
        return (1, stripped)
    if _ZH_CHAPTER_RE.match(stripped):
        return (2, stripped)
    if _ZH_SECTION_RE.match(stripped):
        return (3, stripped)
    num = _NUM_HEADING_RE.match(stripped)
    if num:
        prefix = stripped.split()[0]
        level = min(6, 2 + prefix.count("."))
        return (level, stripped)
    return None


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and (
        (stripped.startswith("|") and stripped.count("|") >= 2)
        or (stripped.count("|") >= 2 and "---" in stripped)
    )


def _format_breadcrumb(stack: list[tuple[int, str]]) -> str | None:
    if not stack:
        return None
    joined = " > ".join(title for _, title in stack)
    if len(joined) <= MAX_SECTION_PATH_LENGTH:
        return joined
    return joined[: MAX_SECTION_PATH_LENGTH - 1] + "…"


def _find_soft_break(text: str, start: int, hard_end: int, *, in_table: bool = False) -> int:
    """在 [min_break, hard_end] 区间内优先按表格行、段落、换行、句末标点切分。"""
    if hard_end >= len(text):
        return len(text)
    span = hard_end - start
    if span <= 1:
        return hard_end

    if in_table:
        row_break = text.rfind("\n", start + 1, hard_end + 1)
        if row_break > start:
            return row_break + 1 if row_break + 1 <= hard_end else row_break

    min_break = start + max(1, span // 2)
    window = text[min_break:hard_end]

    para_pos = window.rfind("\n\n")
    if para_pos >= 0:
        candidate = min_break + para_pos + 2
        if start < candidate <= hard_end:
            return candidate

    line_pos = window.rfind("\n")
    if line_pos >= 0:
        candidate = min_break + line_pos + 1
        if start < candidate <= hard_end:
            return candidate

    for punct in ("。", "！", "？", "；", ". ", "! ", "? ", "; "):
        pos = window.rfind(punct)
        if pos >= 0:
            candidate = min_break + pos + len(punct)
            if start < candidate <= hard_end:
                return candidate

    for punct in ("，", "、", "：", ", ", ": ", " "):
        pos = window.rfind(punct)
        if pos >= 0:
            candidate = min_break + pos + len(punct)
            if start < candidate <= hard_end:
                return candidate

    return hard_end


@dataclass(slots=True)
class _LineSpan:
    start: int
    end: int
    raw: str
    heading: tuple[int, str] | None
    is_table: bool
    is_fence: bool
    section_path: str | None


def _scan_lines(text: str, *, document_title: str | None = None) -> list[_LineSpan]:
    lines: list[_LineSpan] = []
    root_title = document_title.strip() if isinstance(document_title, str) and document_title.strip() else None
    stack: list[tuple[int, str]] = [(0, root_title)] if root_title else []
    in_code_fence = False
    cursor = 0
    for raw in text.splitlines(keepends=True):
        start = cursor
        end = cursor + len(raw)
        cursor = end
        is_fence = bool(_FENCE_RE.match(raw))
        heading = None
        is_table = False
        if is_fence:
            in_code_fence = not in_code_fence
        elif not in_code_fence:
            heading = _detect_heading(raw)
            if heading is not None:
                lvl, title = heading
                while stack and stack[-1][0] >= lvl:
                    stack.pop()
                stack.append((lvl, title))
            else:
                is_table = _is_table_line(raw)
        lines.append(
            _LineSpan(
                start=start,
                end=end,
                raw=raw,
                heading=heading,
                is_table=is_table,
                is_fence=is_fence or in_code_fence,
                section_path=_format_breadcrumb(stack),
            )
        )
    return lines


def _extract_table_header(section_text: str) -> str | None:
    """提取 Markdown 表格表头列名，供跨块切分的后续子块绑定列含义。"""
    raw_lines = [line.strip() for line in section_text.splitlines() if line.strip()]
    for idx in range(len(raw_lines) - 1):
        header = raw_lines[idx]
        separator = raw_lines[idx + 1]
        if (
            _is_table_line(header)
            and "|" in separator
            and re.fullmatch(r"[\s|:\-]+", separator)
            and "-" in separator
        ):
            cols = [col.strip() for col in header.strip().strip("|").split("|") if col.strip()]
            if cols:
                return " / ".join(cols)
    return None


def _attach_table_header(section_path: str | None, table_header: str | None) -> str | None:
    if not table_header:
        return section_path
    tag = f"表头: {table_header}"
    joined = f"{section_path} | {tag}" if section_path and section_path.strip() else tag
    if len(joined) <= MAX_SECTION_PATH_LENGTH:
        return joined
    return joined[: MAX_SECTION_PATH_LENGTH - 1] + "…"


def split_structured_text(
    document_id: UUID,
    text: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    document_title: str | None = None,
) -> list[TextChunk]:
    """结构感知切块（structure-v2）：保留文档根标识与章节面包屑、保护表格行与句读边界。"""
    _validate_inputs(document_id, text, chunk_size, overlap, "structure")
    if not text.strip():
        return []

    lines = _scan_lines(text, document_title=document_title)
    if not lines:
        return []

    # 将连续文档按章节切分为语义区段，保证不同章节不会混杂在同一块内（除非标题本身超短与下段合并）。
    sections: list[tuple[int, int, str | None, bool]] = []
    sec_start = 0
    sec_path = lines[0].section_path
    sec_has_body = lines[0].heading is None and bool(lines[0].raw.strip())
    sec_is_table = lines[0].is_table

    for line in lines[1:]:
        # 遇到新标题且当前区段已有实质正文时，先切开章节边界
        if line.heading is not None and sec_has_body:
            sections.append((sec_start, line.start, sec_path, sec_is_table))
            sec_start = line.start
            sec_path = line.section_path
            sec_has_body = False
            sec_is_table = False
            continue
        # 表格块与普通段落（含纯标题段）分离，避免表头与分隔行被拆进两个区段
        if line.is_table != sec_is_table and (line.start - sec_start) > 0 and (sec_has_body or line.is_table):
            sections.append((sec_start, line.start, sec_path, sec_is_table))
            sec_start = line.start
            sec_path = line.section_path
            sec_has_body = bool(line.raw.strip())
            sec_is_table = line.is_table
            continue
        if line.section_path is not None:
            sec_path = line.section_path
        if line.heading is None and line.raw.strip():
            sec_has_body = True
    sections.append((sec_start, len(text), sec_path, sec_is_table))

    # 合并过短的相邻同章节区段（例如紧贴的小表格与引出句），只要总长不超过 chunk_size
    merged_sections: list[tuple[int, int, str | None, bool]] = []
    for start, end, path, is_table in sections:
        if (
            merged_sections
            and merged_sections[-1][2] == path
            and (end - merged_sections[-1][0]) <= chunk_size
        ):
            prev_start, _, prev_path, prev_table = merged_sections[-1]
            merged_sections[-1] = (prev_start, end, prev_path or path, prev_table or is_table)
        else:
            merged_sections.append((start, end, path, is_table))

    chunks: list[TextChunk] = []
    for sec_start, sec_end, sec_path, is_table in merged_sections:
        sec_text = text[sec_start:sec_end]
        if not sec_text.strip():
            # 纯空白区段并入前一块尾部或跳过，避免生成全空白无意义块
            continue
        table_header = _extract_table_header(sec_text) if is_table else None
        cursor = sec_start
        while cursor < sec_end:
            if sec_end - cursor <= chunk_size:
                end = sec_end
            else:
                hard_end = min(cursor + chunk_size, sec_end)
                end = _find_soft_break(text, cursor, hard_end, in_table=is_table)
                if end <= cursor:
                    end = hard_end
            segment = text[cursor:end]
            if segment.strip():
                chunk_path = (
                    _attach_table_header(sec_path, table_header)
                    if cursor > sec_start and table_header
                    else sec_path
                )
                chunks.append(
                    TextChunk(
                        document_id=document_id,
                        chunk_index=len(chunks) + 1,
                        content=segment,
                        start_char=cursor,
                        end_char=end,
                        section_path=chunk_path,
                    )
                )
            if end >= sec_end:
                break
            if is_table:
                # 表格按完整行向后推进，避免半行重叠破坏表结构
                next_cursor = end
            else:
                effective_overlap = min(overlap, max(0, (end - cursor) - 1))
                next_cursor = end - effective_overlap
                # 若重叠起点落在换行后紧邻位置，对齐到自然词句起点可读性更好，但必须严格前进
                nl = text.find("\n", next_cursor, end)
                if nl != -1 and cursor < nl + 1 < end:
                    next_cursor = nl + 1
            if next_cursor <= cursor:
                next_cursor = cursor + 1
            cursor = next_cursor

    return chunks


def split_text(
    document_id: UUID,
    text: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    strategy: ChunkingStrategy = "character",
    document_title: str | None = None,
) -> list[TextChunk]:
    """块从 1 编号；[start_char, end_char) 可直接用于原文切片。"""
    _validate_inputs(document_id, text, chunk_size, overlap, strategy)
    if strategy == "structure":
        return split_structured_text(
            document_id,
            text,
            chunk_size=chunk_size,
            overlap=overlap,
            document_title=document_title,
        )
    if not text.strip():
        return []

    chunks: list[TextChunk] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(
            TextChunk(
                document_id=document_id,
                chunk_index=len(chunks) + 1,
                content=text[start:end],
                start_char=start,
                end_char=end,
            )
        )
        if end == len(text):
            break
        start = end - overlap
    return chunks
