from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

from .text import normalize_file_name, normalize_param_code, safe_text

TABLE_RE = re.compile(r"<table>(.*?)</table>", re.DOTALL | re.IGNORECASE)
ROW_RE = re.compile(r"<tr>(.*?)</tr>", re.DOTALL | re.IGNORECASE)
CELL_RE = re.compile(r"<t[dh]>(.*?)</t[dh]>", re.DOTALL | re.IGNORECASE)
TAG_RE = re.compile(r"<[^>]+>")
HEADING_RE = re.compile(r"^(#+)\s*(.+)$", re.MULTILINE)


@dataclass
class ManualContext:
    file_notes: Dict[str, List[str]] = field(default_factory=dict)
    variable_notes: Dict[Tuple[str, str], List[str]] = field(default_factory=dict)
    variable_sections: Dict[Tuple[str, str], List[str]] = field(default_factory=dict)


def _clean_cell_text(value: str) -> str:
    text = html.unescape(value)
    text = TAG_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _section_at_offset(text: str, offset: int) -> str:
    current = ""
    for match in HEADING_RE.finditer(text):
        if match.start() > offset:
            break
        current = match.group(2).strip()
    return current


def _append_unique(bucket: Dict, key, value: str) -> None:
    if not value:
        return
    values = bucket.setdefault(key, [])
    if value not in values:
        values.append(value)


def _normalize_manual_file_name(raw_file_name: str) -> str:
    text = safe_text(raw_file_name).split("(")[0].strip()
    text = text.replace(" ", "")
    return normalize_file_name(text)


def parse_manual_context(manual_path: Path) -> ManualContext:
    text = manual_path.read_text(encoding="utf-8")
    context = ManualContext()

    for table_match in TABLE_RE.finditer(text):
        table_html = table_match.group(1)
        rows = []
        for row_match in ROW_RE.finditer(table_html):
            cells = [_clean_cell_text(cell) for cell in CELL_RE.findall(row_match.group(1))]
            if cells:
                rows.append(cells)
        if not rows:
            continue

        header = rows[0]
        section = _section_at_offset(text, table_match.start())

        if len(header) >= 2 and header[0] == "文件名" and header[1] == "内容":
            for cells in rows[1:]:
                if len(cells) < 2:
                    continue
                file_name = _normalize_manual_file_name(cells[0])
                description = cells[1]
                note = f"{section}: {description}" if section else description
                _append_unique(context.file_notes, file_name, note)
            continue

        if len(header) >= 2 and header[0] == "变量" and header[1] == "文件":
            for cells in rows[1:]:
                if len(cells) < 2:
                    continue
                parameter = normalize_param_code(cells[0])
                file_name = _normalize_manual_file_name(cells[1])
                chapter = cells[2] if len(cells) >= 3 else ""
                key = (file_name, parameter)
                note = chapter or section
                _append_unique(context.variable_sections, key, section)
                _append_unique(context.variable_notes, key, note)

    return context
