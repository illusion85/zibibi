# -*- coding: utf-8 -*-
"""PDF 解析、清洗与结构感知分块。

设计要点：
1. 保留页码，使回答可回指到原文页（证据链的基础）。
2. 去除页眉页脚、页码、arXiv 水印，并在参考文献处截断。
3. 按章节切分后做滑窗分块，块间保留一个段落的重叠。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import fitz  # PyMuPDF

# 规范化章节名
SECTION_ALIASES = [
    ("abstract", r"abstract"),
    ("introduction", r"introduction"),
    ("related", r"(related work|related works|background|literature review)"),
    ("method", r"(method|methods|methodology|materials and methods|proposed .*|approach)"),
    ("experiment", r"(experiment|experiments|experimental setup|implementation details|dataset|datasets|data)"),
    ("results", r"(result|results|evaluation|performance)"),
    ("discussion", r"(discussion|analysis)"),
    ("conclusion", r"(conclusion|conclusions|concluding remarks)"),
    ("references", r"(references|bibliography)"),
]

HEADING_RE = re.compile(
    r"^\s*(?:(?:\d{1,2}|[IVX]{1,5})(?:\.\d{1,2})*\.?\s+)?"
    r"(abstract|introduction|related works?|background|methods?|methodology|"
    r"materials and methods|proposed [a-z ]{0,40}|experiments?|experimental setup|"
    r"implementation details|datasets?|results?|evaluation|discussion|"
    r"conclusions?|concluding remarks|references|bibliography)\s*$",
    re.IGNORECASE,
)

# 目录页特征：大量引导点或 "Contents" 标题
TOC_RE = re.compile(r"(\.{5,}|\bcontents\b)", re.IGNORECASE)

NOISE_RE = re.compile(
    r"^(?:arxiv:\S+|doi:\S+|https?://\S+|\d{1,4}|page \d+.*|preprint.*|\s*)$", re.IGNORECASE
)


@dataclass
class Paragraph:
    text: str
    page: int
    section: str = "other"


@dataclass
class ParsedDoc:
    doc_id: str
    title: str
    year: str
    pages: int
    paragraphs: list[Paragraph] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def _fix_hyphenation(text: str) -> str:
    """修复 PDF 换行造成的断词：segmen-\ntation -> segmentation。"""
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return text


def _clean_block(text: str) -> str:
    text = _fix_hyphenation(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def _order_blocks(blocks: list[tuple]) -> list[tuple]:
    """粗略处理双栏排版：若左右两簇明显分离，则先左栏后右栏。"""
    if len(blocks) < 6:
        return sorted(blocks, key=lambda b: (round(b[1], 1), b[0]))
    xs = sorted(b[0] for b in blocks)
    mid = xs[len(xs) // 2]
    left = [b for b in blocks if b[0] < mid]
    right = [b for b in blocks if b[0] >= mid]
    if len(left) >= 3 and len(right) >= 3:
        return sorted(left, key=lambda b: b[1]) + sorted(right, key=lambda b: b[1])
    return sorted(blocks, key=lambda b: (round(b[1], 1), b[0]))


def _match_section(line: str) -> str | None:
    if len(line) > 90:
        return None
    if not HEADING_RE.match(line.strip()):
        return None
    low = line.lower().strip()
    for canonical, pattern in SECTION_ALIASES:
        if re.match(rf"^\s*(?:\d{{1,2}}(?:\.\d{{1,2}})*\.?\s+)?{pattern}\b", low):
            return canonical
    return "other"


def parse_pdf(pdf_path: Path, doc_id: str, title: str, year: str) -> ParsedDoc:
    doc = fitz.open(pdf_path)
    parsed = ParsedDoc(doc_id=doc_id, title=title, year=year, pages=doc.page_count)
    current_section = "front"
    truncated_at: int | None = None

    for page_no in range(doc.page_count):
        page = doc[page_no]
        height = page.rect.height
        raw_blocks = [b for b in page.get_text("blocks") if b[6] == 0]
        # 剔除页面上下边距附近的页眉页脚
        blocks = []
        for b in raw_blocks:
            x0, y0, x1, y1, text = b[0], b[1], b[2], b[3], b[4]
            if y1 < height * 0.05 or y0 > height * 0.95:
                if len(text.strip()) < 80:
                    continue
            blocks.append(b)
        if not blocks:
            continue
        for b in _order_blocks(blocks):
            text = _clean_block(b[4])
            if not text or NOISE_RE.match(text):
                continue
            # 跳过目录页内容，避免目录中的 "References 28" 造成提前截断
            if TOC_RE.search(text) and len(text) < 3000:
                continue
            # 参考文献之后不再收录正文；仅在文献后段才允许触发截断
            if page_no >= max(3, int(parsed.pages * 0.4)):
                for line in text.split("\n"):
                    if _match_section(line.strip()) == "references":
                        truncated_at = page_no
                        break
            if truncated_at is not None:
                break
            for line in text.split("\n"):
                sec = _match_section(line.strip())
                if sec and sec != "references":
                    current_section = sec
                    break
            parsed.paragraphs.append(Paragraph(text=text, page=page_no, section=current_section))
        if truncated_at is not None:
            break

    doc.close()
    parsed.stats = {
        "pages": parsed.pages,
        "paragraphs": len(parsed.paragraphs),
        "chars": sum(len(p.text) for p in parsed.paragraphs),
        "references_detected": truncated_at is not None,
        "truncated_at_page": truncated_at,
    }
    return parsed


def chunk_document(
    parsed: ParsedDoc,
    target_chars: int = 600,
    max_chars: int = 900,
) -> list[dict]:
    """按章节做滑窗分块，块间重叠一个段落。"""
    if not parsed.paragraphs:
        return []

    # 先按章节分组，保证同一块不跨章节
    groups: list[tuple[str, list[Paragraph]]] = []
    for para in parsed.paragraphs:
        if groups and groups[-1][0] == para.section:
            groups[-1][1].append(para)
        else:
            groups.append((para.section, [para]))

    chunks: list[dict] = []
    for section, paras in groups:
        i = 0
        while i < len(paras):
            buf: list[Paragraph] = []
            size = 0
            j = i
            while j < len(paras):
                nxt = len(paras[j].text) + 1
                if size + nxt > max_chars and buf:
                    break
                buf.append(paras[j])
                size += nxt
                j += 1
                if size >= target_chars:
                    break
            text = "\n".join(p.text for p in buf).strip()
            if len(text) >= 80:
                chunks.append(
                    {
                        "doc_id": parsed.doc_id,
                        "title": parsed.title,
                        "year": parsed.year,
                        "section": section,
                        "page_start": buf[0].page + 1,
                        "page_end": buf[-1].page + 1,
                        "text": text,
                        "n_chars": len(text),
                    }
                )
            if j >= len(paras):
                break
            i = max(j - 1, i + 1)  # 回退一个段落作为重叠
    for idx, c in enumerate(chunks):
        c["chunk_id"] = f"{parsed.doc_id}-{idx:04d}"
    return chunks
