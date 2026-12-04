from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Sequence

from .schema import ChunkRecord

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


@dataclass(frozen=True)
class _Section:
    heading_path: str
    text: str
    start_line: int
    end_line: int


def _build_sections(markdown_text: str) -> List[_Section]:
    lines = markdown_text.splitlines()
    if not lines:
        return []

    sections: List[_Section] = []
    heading_stack: List[str] = []
    current_lines: List[str] = []
    current_heading_path = "Document"
    current_start = 1

    def flush(end_line: int) -> None:
        nonlocal current_lines, current_heading_path, current_start
        text = "\n".join(current_lines).strip()
        if text:
            sections.append(
                _Section(
                    heading_path=current_heading_path,
                    text=text,
                    start_line=current_start,
                    end_line=end_line,
                )
            )
        current_lines = []

    for line_no, line in enumerate(lines, start=1):
        match = HEADING_RE.match(line)
        if match:
            if current_lines:
                flush(line_no - 1)
            level = len(match.group(1))
            title = match.group(2).strip()
            heading_stack = heading_stack[: level - 1]
            heading_stack.append(title)
            current_heading_path = " > ".join(heading_stack)
            current_lines = [line]
            current_start = line_no
            continue

        if not current_lines:
            current_start = line_no
            current_heading_path = " > ".join(heading_stack) if heading_stack else "Document"
        current_lines.append(line)

    if current_lines:
        flush(len(lines))
    return sections


def _split_long_text(text: str, max_chars: int, overlap_chars: int) -> List[str]:
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + max_chars)
        if end < len(cleaned):
            last_break = max(
                cleaned.rfind("\n\n", start, end),
                cleaned.rfind("\n", start, end),
                cleaned.rfind("。", start, end),
                cleaned.rfind("；", start, end),
                cleaned.rfind(" ", start, end),
            )
            if last_break > start + max_chars // 3:
                end = last_break + 1
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start = max(end - overlap_chars, start + 1)
    return chunks


def _chunk_section(section: _Section, max_chars: int, overlap_chars: int) -> List[str]:
    paragraphs = [paragraph.strip() for paragraph in re.split(r"\n\s*\n", section.text) if paragraph.strip()]
    if not paragraphs:
        return []

    buffers: List[str] = []
    current = paragraphs[0]
    for paragraph in paragraphs[1:]:
        candidate = f"{current}\n\n{paragraph}"
        if len(candidate) <= max_chars:
            current = candidate
            continue
        buffers.extend(_split_long_text(current, max_chars=max_chars, overlap_chars=overlap_chars))
        current = paragraph
    buffers.extend(_split_long_text(current, max_chars=max_chars, overlap_chars=overlap_chars))
    return buffers


def chunk_markdown_document(
    markdown_text: str,
    source: str,
    max_chars: int,
    overlap_chars: int,
) -> List[ChunkRecord]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive.")
    if overlap_chars < 0:
        raise ValueError("overlap_chars must be non-negative.")
    if overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be smaller than max_chars.")

    sections = _build_sections(markdown_text)
    chunks: List[ChunkRecord] = []
    for section in sections:
        for piece in _chunk_section(section, max_chars=max_chars, overlap_chars=overlap_chars):
            chunk_id = f"chunk-{len(chunks) + 1:04d}"
            chunks.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    source=source,
                    heading_path=section.heading_path,
                    text=piece,
                    start_line=section.start_line,
                    end_line=section.end_line,
                    char_count=len(piece),
                )
            )
    return chunks
