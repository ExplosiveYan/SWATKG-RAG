from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Mapping, Sequence

from .schema import SWATQASample, TuplePath
from .text import safe_text


def _extract_paths(raw_paths: Sequence[Any]) -> List[TuplePath]:
    paths: List[TuplePath] = []
    for entry in raw_paths:
        if isinstance(entry, Mapping) and "file" in entry and "parameter" in entry:
            paths.append(
                TuplePath(
                    file=safe_text(entry.get("file")),
                    parameter=safe_text(entry.get("parameter")),
                )
            )
            continue

        if isinstance(entry, Mapping):
            for maybe_file, payload in entry.items():
                if isinstance(payload, Mapping) and "parameter" in payload:
                    paths.append(
                        TuplePath(
                            file=safe_text(maybe_file),
                            parameter=safe_text(payload.get("parameter")),
                        )
                    )
    return paths


def load_qa_dataset(dataset_path: Path) -> List[SWATQASample]:
    with dataset_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    samples: List[SWATQASample] = []
    for idx, item in enumerate(raw):
        query_id = safe_text(item.get("query_id") or f"Q_{idx:05d}")
        nl_query = safe_text(item.get("nl_query"))
        difficulty = safe_text(item.get("difficulty") or "Unknown")
        raw_paths = item.get("ground_truth_paths", [])
        samples.append(
            SWATQASample(
                query_id=query_id,
                nl_query=nl_query,
                difficulty=difficulty,
                ground_truth_paths=_extract_paths(raw_paths),
            )
        )
    return samples
