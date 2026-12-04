from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Tuple

from swat_qa.text import normalize_file_name, normalize_param_code, safe_text


def build_kg_catalog(kg_path: Path) -> tuple[dict[str, str], dict[tuple[str, str], tuple[str, str]]]:
    kg = json.loads(kg_path.read_text(encoding="utf-8"))
    entities = kg.get("graph", {}).get("entities", [])

    canonical_files: dict[str, str] = {}
    canonical_pairs: dict[tuple[str, str], tuple[str, str]] = {}

    for entity in entities:
        entity_type = safe_text(entity.get("type"))
        attrs = dict(entity.get("attributes", {}))
        if entity_type == "File":
            file_name = normalize_file_name(attrs.get("name") or safe_text(entity.get("id")).split("file:", 1)[-1])
            if file_name:
                canonical_files[file_name] = file_name
                for alias in attrs.get("alias", []) or []:
                    norm_alias = normalize_file_name(alias)
                    if norm_alias:
                        canonical_files.setdefault(norm_alias, file_name)
        elif entity_type == "Parameter":
            file_name = normalize_file_name(attrs.get("parent_file"))
            parameter = safe_text(attrs.get("code"))
            norm_parameter = normalize_param_code(parameter)
            if file_name and norm_parameter:
                canonical_pairs[(file_name, norm_parameter)] = (file_name, parameter)

    return canonical_files, canonical_pairs


def iter_paths(item: Mapping[str, Any]) -> Iterable[Mapping[str, Any]]:
    raw_paths = item.get("ground_truth_paths", [])
    if isinstance(raw_paths, list):
        for path in raw_paths:
            if isinstance(path, Mapping):
                yield path


def filter_dataset(
    dataset_path: Path,
    kg_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    canonical_files, canonical_pairs = build_kg_catalog(kg_path)

    kept: list[dict[str, Any]] = []
    invalid_file_counter: Counter[str] = Counter()
    invalid_pair_counter: Counter[tuple[str, str]] = Counter()
    partially_valid_query_ids: list[str] = []
    fully_invalid_query_ids: list[str] = []

    for item in data:
        normalized_paths: list[dict[str, str]] = []
        invalid_paths: list[dict[str, str]] = []
        for raw_path in iter_paths(item):
            raw_file = safe_text(raw_path.get("file"))
            raw_parameter = safe_text(raw_path.get("parameter"))
            norm_file = normalize_file_name(raw_file)
            canonical_file = canonical_files.get(norm_file, norm_file)
            norm_parameter = normalize_param_code(raw_parameter)
            pair = canonical_pairs.get((canonical_file, norm_parameter))
            if pair is None:
                if canonical_file not in canonical_files.values():
                    invalid_file_counter[norm_file] += 1
                invalid_pair_counter[(canonical_file, norm_parameter)] += 1
                invalid_paths.append({"file": raw_file, "parameter": raw_parameter})
                continue
            normalized_paths.append({"file": pair[0], "parameter": pair[1]})

        if not normalized_paths:
            fully_invalid_query_ids.append(safe_text(item.get("query_id")))
            continue
        if invalid_paths:
            partially_valid_query_ids.append(safe_text(item.get("query_id")))
            continue

        new_item = dict(item)
        new_item["ground_truth_paths"] = normalized_paths
        kept.append(new_item)

    report = {
        "input_dataset": str(dataset_path),
        "kg_path": str(kg_path),
        "total_samples": len(data),
        "golden_samples": len(kept),
        "partial_invalid_samples": len(partially_valid_query_ids),
        "fully_invalid_samples": len(fully_invalid_query_ids),
        "partial_invalid_query_ids": partially_valid_query_ids[:100],
        "fully_invalid_query_ids": fully_invalid_query_ids[:100],
        "top_invalid_files": [
            {"file": file_name, "count": count}
            for file_name, count in invalid_file_counter.most_common(50)
        ],
        "top_invalid_pairs": [
            {"file": file_name, "parameter": parameter, "count": count}
            for (file_name, parameter), count in invalid_pair_counter.most_common(100)
        ],
    }
    return kept, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter a SWAT QA dataset against swat_kg.json and build a strict golden set.")
    parser.add_argument("--input", type=Path, default=Path("dataset/swat_qa_dataset_backup.json"))
    parser.add_argument("--kg", type=Path, default=Path("dataset/swat_kg.json"))
    parser.add_argument("--output", type=Path, default=Path("dataset/swat_qa_dataset_golden.json"))
    parser.add_argument("--report-output", type=Path, default=Path("output/swat_qa_dataset_golden_report.json"))
    args = parser.parse_args()

    kept, report = filter_dataset(dataset_path=args.input, kg_path=args.kg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(kept, ensure_ascii=False, indent=2), encoding="utf-8")
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote {len(kept)} golden samples to {args.output}")
    print(f"Wrote validation report to {args.report_output}")


if __name__ == "__main__":
    main()
