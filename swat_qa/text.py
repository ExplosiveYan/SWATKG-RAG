from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Dict, List, Mapping

from .config import ASCII_TOKEN_RE, CJK_SEGMENT_RE, DOMAIN_EXPANSIONS, FILE_NAME_OVERRIDES, JSON_BLOCK_RE


def safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return " ".join(f"{k} {safe_text(v)}" for k, v in value.items())
    if isinstance(value, (list, tuple, set)):
        return " ".join(safe_text(item) for item in value)
    return str(value)


def normalize_file_name(name: str) -> str:
    text = safe_text(name).strip().replace("\\", "/")
    text = re.sub(r"\s+", "", text)
    upper = text.upper().lstrip("*")
    return FILE_NAME_OVERRIDES.get(upper, upper)


_PAREN_GROUP_RE = re.compile(r"\(([^()]*)\)")


def normalize_param_code(code: str) -> str:
    """Canonical matching key of a parameter code.

    Upper-case, whitespace removed, full-width brackets unified. Index annotations that are
    placeholders rather than part of the name -- ``(mon)``, ``(layer #)``, ``(土层序号)``,
    ``(1~12)`` -- are dropped, while literal numeric indices that distinguish variables are
    kept: ``SOL_Z(layer #) -> SOL_Z``, ``PR_W(1,mon) -> PR_W(1)``, ``CH_N(2) -> CH_N(2)``.
    """
    text = safe_text(code).strip()
    text = text.replace("（", "(").replace("）", ")").replace("，", ",")
    text = re.sub(r"\s+", "", text).upper()

    def _keep_numeric(match: "re.Match[str]") -> str:
        kept = [token for token in match.group(1).split(",") if token.isdigit()]
        return "(" + ",".join(kept) + ")" if kept else ""

    return _PAREN_GROUP_RE.sub(_keep_numeric, text)


def loose_param_key(code: str) -> str:
    """Bracket-insensitive key so that ``CH_N2`` matches ``CH_N(2)`` within the same file."""
    return re.sub(r"[()]", "", normalize_param_code(code))


def expand_query_text(query: str) -> str:
    text = query or ""
    lower = text.lower()
    expansions: List[str] = []
    for trigger, expansion in DOMAIN_EXPANSIONS.items():
        if trigger in text or trigger.lower() in lower:
            expansions.append(expansion)
    if not expansions:
        return text
    return f"{text}\n{' '.join(expansions)}"


def tokenize_text(text: str) -> Counter[str]:
    counter: Counter[str] = Counter()
    if not text:
        return counter

    for raw in ASCII_TOKEN_RE.findall(text):
        token = raw.lower()
        if len(token) >= 2:
            counter[token] += 1
        parts = [part for part in re.split(r"[._/\-()+]", token) if len(part) >= 2]
        for part in parts:
            counter[part] += 1

    for segment in CJK_SEGMENT_RE.findall(text):
        if len(segment) <= 8:
            counter[segment] += 1
        for ngram_size in (2, 3):
            if len(segment) < ngram_size:
                continue
            for idx in range(len(segment) - ngram_size + 1):
                counter[segment[idx : idx + ngram_size]] += 1

    return counter


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, Mapping):
        for key in ("text", "content", "output_text"):
            value = content.get(key)
            if isinstance(value, str) and value.strip():
                return value
        return safe_text(content)
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            text = _extract_message_text(item)
            if text:
                parts.append(text)
        return "\n".join(parts)
    return safe_text(content)


def _find_json_object_segment(text: str) -> str:
    start = text.find("{")
    if start < 0:
        raise ValueError("No JSON object start '{' found in model output.")

    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    raise ValueError("No complete JSON object found in model output.")


def parse_llm_json(content: Any) -> Dict[str, Any]:
    if isinstance(content, Mapping):
        return dict(content)

    text = _extract_message_text(content).strip()
    if not text:
        raise ValueError("Model output is empty.")

    candidates: List[str] = [text]
    fenced = JSON_BLOCK_RE.search(text)
    if fenced:
        candidates.insert(0, fenced.group(1).strip())

    try:
        candidates.append(_find_json_object_segment(text))
    except ValueError:
        pass

    seen: set[str] = set()
    last_error: Exception | None = None
    for candidate in candidates:
        candidate = candidate.strip()
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        try:
            payload = json.loads(candidate)
            if isinstance(payload, list):
                return {"predicted_paths": payload}
            if isinstance(payload, dict):
                return payload
        except Exception as exc:
            last_error = exc

    snippet = text[:500]
    raise ValueError(f"Failed to parse model output as JSON. Raw output snippet: {snippet}") from last_error
