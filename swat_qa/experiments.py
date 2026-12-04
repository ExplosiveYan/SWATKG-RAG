from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from rag.evaluation import load_rag_eval_dataset, score_retrieval_hits
from rag.qa import build_context_from_hits
from rag.retriever import RAGRetriever

from .client import build_chat_completion_extra_body, create_chat_client, resolve_default_model
from .config import DEFAULT_DATASET_PATH, DEFAULT_EMBED_MODEL_PATH, DEFAULT_INDEX_DIR, DEFAULT_KG_PATH, DEFAULT_PROVIDER
from .dataset import load_qa_dataset
from .evaluation import evaluate_dataset
from .retrieval import SWATQAPredictor, estimate_token_count
from .schema import RetrievalResult, SWATQASample, TuplePath
from .text import normalize_param_code, safe_text

LOGGER = logging.getLogger(__name__)

ERROR_TYPES = (
    "nonexistent_file",
    "nonexistent_parameter",
    "wrong_file_parameter_owner",
    "candidate_outside_output",
)


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _parse_int_list(value: str) -> List[int]:
    items = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not items:
        raise argparse.ArgumentTypeError("Expected at least one integer.")
    if any(item < 1 for item in items):
        raise argparse.ArgumentTypeError("All values must be positive integers.")
    return items


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    if not fieldnames:
        fieldnames = ["empty"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row))


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _tuple_key(path: TuplePath) -> Tuple[str, str]:
    return path.file, normalize_param_code(path.parameter)


def _candidate_keys_from_retrieval(retrieval: RetrievalResult) -> set[Tuple[str, str]]:
    return {
        (candidate.file, normalize_param_code(candidate.parameter))
        for candidate in retrieval.candidates
    }


def _average_numeric(records: Sequence[Dict[str, Any]], key: str) -> float:
    if not records:
        return 0.0
    return sum(float(record.get(key, 0.0)) for record in records) / len(records)


def _retrieve_with_strategy(
    predictor: Any,
    query: str,
    top_k_files: int,
    top_k_params_per_file: int,
    retrieval_strategy: str,
) -> RetrievalResult:
    try:
        return predictor.retrieve(
            query=query,
            top_k_files=top_k_files,
            top_k_params_per_file=top_k_params_per_file,
            retrieval_strategy=retrieval_strategy,
        )
    except TypeError:
        return predictor.retrieve(
            query=query,
            top_k_files=top_k_files,
            top_k_params_per_file=top_k_params_per_file,
        )


def compute_kg_recall_cost_rows(
    predictor: Any,
    samples: Sequence[SWATQASample],
    file_k_values: Sequence[int],
    param_k_values: Sequence[int],
    retrieval_strategy: str = "hierarchical",
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    method = "Hierarchical KG-RAG" if retrieval_strategy == "hierarchical" else "Flat Entity-RAG"

    for top_k_files in file_k_values:
        for top_k_params in param_k_values:
            per_sample: List[Dict[str, Any]] = []
            for sample in samples:
                retrieval = _retrieve_with_strategy(
                    predictor=predictor,
                    query=sample.nl_query,
                    top_k_files=top_k_files,
                    top_k_params_per_file=top_k_params,
                    retrieval_strategy=retrieval_strategy,
                )
                context_text = predictor._build_llm_context(retrieval)
                gold = {
                    _tuple_key(predictor.views.canonicalize_tuple(path.file, path.parameter))
                    for path in sample.ground_truth_paths
                }
                candidates = _candidate_keys_from_retrieval(retrieval)
                per_sample.append(
                    {
                        "candidate_recall": _safe_div(len(gold & candidates), len(gold)),
                        "context_char_count": len(context_text),
                        "estimated_token_count": estimate_token_count(context_text),
                        "candidate_count": len(retrieval.candidates),
                    }
                )

            rows.append(
                {
                    "method": method,
                    "retrieval_strategy": retrieval_strategy,
                    "top_k_files": top_k_files,
                    "top_k_params_per_file": top_k_params,
                    "top_k": "",
                    "candidate_recall": round(_average_numeric(per_sample, "candidate_recall"), 6),
                    "context_char_count": round(_average_numeric(per_sample, "context_char_count"), 2),
                    "estimated_token_count": round(_average_numeric(per_sample, "estimated_token_count"), 2),
                    "candidate_count": round(_average_numeric(per_sample, "candidate_count"), 2),
                    "sample_count": len(samples),
                }
            )
    return rows


def compute_rag_recall_cost_rows(
    retriever: Any,
    samples: Sequence[Any],
    top_k_values: Sequence[int],
) -> List[Dict[str, Any]]:
    max_top_k = max(top_k_values) if top_k_values else 1
    cached_hits: Dict[str, List[Any]] = {}
    for idx, sample in enumerate(samples):
        cache_key = safe_text(getattr(sample, "query_id", "")) or str(idx)
        cached_hits[cache_key] = retriever.retrieve(sample.nl_query, top_k=max_top_k)

    rows: List[Dict[str, Any]] = []
    for top_k in top_k_values:
        per_sample: List[Dict[str, Any]] = []
        for idx, sample in enumerate(samples):
            cache_key = safe_text(getattr(sample, "query_id", "")) or str(idx)
            hits = cached_hits[cache_key][:top_k]
            context_text = build_context_from_hits(hits)
            metrics = score_retrieval_hits(hits, sample.ground_truth_paths)
            per_sample.append(
                {
                    "candidate_recall": metrics["tuple_support_recall"],
                    "context_char_count": len(context_text),
                    "estimated_token_count": estimate_token_count(context_text),
                    "candidate_count": len(hits),
                }
            )

        rows.append(
            {
                "method": "Text RAG",
                "retrieval_strategy": "text_chunks",
                "top_k_files": "",
                "top_k_params_per_file": "",
                "top_k": top_k,
                "candidate_recall": round(_average_numeric(per_sample, "candidate_recall"), 6),
                "context_char_count": round(_average_numeric(per_sample, "context_char_count"), 2),
                "estimated_token_count": round(_average_numeric(per_sample, "estimated_token_count"), 2),
                "candidate_count": round(_average_numeric(per_sample, "candidate_count"), 2),
                "sample_count": len(samples),
            }
        )
    return rows


def _param_to_files(views: Any) -> Dict[str, set[str]]:
    mapping: DefaultDict[str, set[str]] = defaultdict(set)
    for file_name, norm_param in views.parameters.keys():
        mapping[norm_param].add(file_name)
    return dict(mapping)


def _candidate_context_keys(row: Mapping[str, Any], views: Any) -> Optional[set[Tuple[str, str]]]:
    context = row.get("retrieval_context")
    if not isinstance(context, Mapping):
        return None
    raw_candidates = context.get("candidates")
    if not raw_candidates:
        return None
    candidate_set: set[Tuple[str, str]] = set()
    for item in raw_candidates:
        if not isinstance(item, Mapping):
            continue
        file_name = safe_text(item.get("file"))
        parameter = safe_text(item.get("parameter"))
        if not file_name or not parameter:
            continue
        canonical_file = views.canonicalize_file(file_name)
        candidate_set.add((canonical_file, normalize_param_code(parameter)))
    return candidate_set


def classify_prediction_rows(method: str, rows: Sequence[Mapping[str, Any]], views: Any) -> List[Dict[str, Any]]:
    counts: Counter[str] = Counter()
    total_predicted = 0
    param_files = _param_to_files(views)

    for row in rows:
        candidate_set = _candidate_context_keys(row, views)
        for item in row.get("predicted_paths", []) or []:
            if not isinstance(item, Mapping):
                continue
            file_name = safe_text(item.get("file"))
            parameter = safe_text(item.get("parameter"))
            if not file_name or not parameter:
                continue
            total_predicted += 1
            canonical_file = views.canonicalize_file(file_name)
            norm_param = normalize_param_code(parameter)
            tuple_key = (canonical_file, norm_param)

            if canonical_file not in views.files:
                counts["nonexistent_file"] += 1
            elif tuple_key not in views.parameters:
                if norm_param in param_files:
                    counts["wrong_file_parameter_owner"] += 1
                else:
                    counts["nonexistent_parameter"] += 1
            elif candidate_set is not None and tuple_key not in candidate_set:
                counts["candidate_outside_output"] += 1

    return [
        {
            "method": method,
            "error_type": error_type,
            "count": counts[error_type],
            "rate": round(_safe_div(counts[error_type], total_predicted), 6),
            "total_predicted_paths": total_predicted,
        }
        for error_type in ERROR_TYPES
    ]


def _svg_escape(value: Any) -> str:
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_recall_cost_svg(rows: Sequence[Mapping[str, Any]], output_path: Path) -> None:
    width, height = 900, 520
    margin_left, margin_right, margin_top, margin_bottom = 80, 40, 40, 70
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    max_x = max([float(row.get("context_char_count", 0.0)) for row in rows] + [1.0])
    max_y = max([float(row.get("candidate_recall", 0.0)) for row in rows] + [1.0])
    max_y = max(max_y, 1.0)
    colors = ["#2563eb", "#16a34a", "#dc2626", "#9333ea"]
    grouped: DefaultDict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("method", "method"))].append(row)

    def x_pos(value: float) -> float:
        return margin_left + (value / max_x) * plot_width

    def y_pos(value: float) -> float:
        return margin_top + plot_height - (value / max_y) * plot_height

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_height}" x2="{width - margin_right}" y2="{margin_top + plot_height}" stroke="#111827"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_height}" stroke="#111827"/>',
        f'<text x="{width / 2}" y="{height - 20}" text-anchor="middle" font-size="14">Context cost (characters)</text>',
        f'<text x="18" y="{height / 2}" text-anchor="middle" font-size="14" transform="rotate(-90 18 {height / 2})">Candidate recall</text>',
        f'<text x="{margin_left}" y="24" font-size="16" font-weight="700">Candidate recall vs context cost</text>',
    ]
    for idx, (method, method_rows) in enumerate(grouped.items()):
        color = colors[idx % len(colors)]
        points = sorted(
            ((x_pos(float(row.get("context_char_count", 0.0))), y_pos(float(row.get("candidate_recall", 0.0)))) for row in method_rows),
            key=lambda item: item[0],
        )
        if points:
            point_str = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
            parts.append(f'<polyline points="{point_str}" fill="none" stroke="{color}" stroke-width="2.5"/>')
            for x, y in points:
                parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="{color}"/>')
        legend_y = margin_top + idx * 22
        parts.append(f'<rect x="{width - 230}" y="{legend_y - 10}" width="12" height="12" fill="{color}"/>')
        parts.append(f'<text x="{width - 210}" y="{legend_y}" font-size="13">{_svg_escape(method)}</text>')
    parts.append("</svg>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(parts), encoding="utf-8")


def render_hallucination_svg(rows: Sequence[Mapping[str, Any]], output_path: Path) -> None:
    width, height = 940, 520
    margin_left, margin_right, margin_top, margin_bottom = 80, 40, 40, 100
    plot_height = height - margin_top - margin_bottom
    grouped: DefaultDict[str, Dict[str, int]] = defaultdict(lambda: {error_type: 0 for error_type in ERROR_TYPES})
    for row in rows:
        grouped[str(row.get("method", "method"))][str(row.get("error_type", ""))] = int(row.get("count", 0))
    methods = list(grouped.keys())
    max_total = max([sum(values.values()) for values in grouped.values()] + [1])
    bar_width = 70
    gap = 50
    colors = {
        "nonexistent_file": "#ef4444",
        "nonexistent_parameter": "#f97316",
        "wrong_file_parameter_owner": "#eab308",
        "candidate_outside_output": "#3b82f6",
    }

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_height}" x2="{width - margin_right}" y2="{margin_top + plot_height}" stroke="#111827"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_height}" stroke="#111827"/>',
        f'<text x="{margin_left}" y="24" font-size="16" font-weight="700">Hallucination error type distribution</text>',
    ]
    for idx, method in enumerate(methods):
        x = margin_left + 30 + idx * (bar_width + gap)
        y_base = margin_top + plot_height
        for error_type in ERROR_TYPES:
            value = grouped[method][error_type]
            h = (value / max_total) * plot_height if max_total else 0
            y_base -= h
            parts.append(f'<rect x="{x}" y="{y_base:.2f}" width="{bar_width}" height="{h:.2f}" fill="{colors[error_type]}"/>')
        parts.append(f'<text x="{x + bar_width / 2}" y="{height - 72}" text-anchor="middle" font-size="12" transform="rotate(35 {x + bar_width / 2} {height - 72})">{_svg_escape(method)}</text>')
    for idx, error_type in enumerate(ERROR_TYPES):
        legend_x = width - 330
        legend_y = margin_top + idx * 22
        parts.append(f'<rect x="{legend_x}" y="{legend_y - 10}" width="12" height="12" fill="{colors[error_type]}"/>')
        parts.append(f'<text x="{legend_x + 18}" y="{legend_y}" font-size="12">{error_type}</text>')
    parts.append("</svg>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(parts), encoding="utf-8")


def render_ablation_svg(rows: Sequence[Mapping[str, Any]], output_path: Path) -> None:
    metrics = ("precision", "recall", "f1", "file_hit_rate", "exact_match")
    width, height = 900, 500
    margin_left, margin_top, margin_bottom = 70, 40, 80
    plot_height = height - margin_top - margin_bottom
    colors = ["#16a34a", "#2563eb", "#9333ea", "#dc2626"]
    bar_width = 28
    group_gap = 70
    methods = [str(row.get("method", "method")) for row in rows]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_height}" x2="{width - 30}" y2="{margin_top + plot_height}" stroke="#111827"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_height}" stroke="#111827"/>',
        f'<text x="{margin_left}" y="24" font-size="16" font-weight="700">Retrieval ablation metrics</text>',
    ]
    for metric_idx, metric in enumerate(metrics):
        group_x = margin_left + 40 + metric_idx * (len(rows) * bar_width + group_gap)
        for row_idx, row in enumerate(rows):
            value = max(0.0, min(1.0, float(row.get(metric, 0.0))))
            h = value * plot_height
            x = group_x + row_idx * bar_width
            y = margin_top + plot_height - h
            parts.append(f'<rect x="{x}" y="{y:.2f}" width="{bar_width - 4}" height="{h:.2f}" fill="{colors[row_idx % len(colors)]}"/>')
        parts.append(f'<text x="{group_x + len(rows) * bar_width / 2}" y="{height - 45}" text-anchor="middle" font-size="12">{metric}</text>')
    for idx, method in enumerate(methods):
        legend_x = width - 260
        legend_y = margin_top + idx * 22
        parts.append(f'<rect x="{legend_x}" y="{legend_y - 10}" width="12" height="12" fill="{colors[idx % len(colors)]}"/>')
        parts.append(f'<text x="{legend_x + 18}" y="{legend_y}" font-size="12">{_svg_escape(method)}</text>')
    parts.append("</svg>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(parts), encoding="utf-8")


def _default_prediction_specs(output_dir: Path) -> List[Tuple[str, Path]]:
    candidates = [
        ("LLM-only", Path("output/experiment/llm_only_predictions.jsonl")),
        ("KG-RAG GLM", Path("output/experiment/llm_predictions_glm.jsonl")),
        ("KG-RAG MiniMax", Path("output/experiment/llm_predictions_minimax_qwen0.6b.jsonl")),
        ("Text RAG", Path("output/rag/rag_task_eval_rows.jsonl")),
        ("Flat Entity-RAG", output_dir / "ablation_flat_predictions.jsonl"),
        ("Hierarchical KG-RAG", output_dir / "ablation_hierarchical_predictions.jsonl"),
    ]
    return [(method, path) for method, path in candidates if path.exists()]


def _parse_prediction_specs(values: Sequence[str], output_dir: Path) -> List[Tuple[str, Path]]:
    if not values:
        return _default_prediction_specs(output_dir)
    specs: List[Tuple[str, Path]] = []
    for value in values:
        method, sep, path = value.partition("=")
        if not sep or not method.strip() or not path.strip():
            raise argparse.ArgumentTypeError("Prediction specs must use METHOD=PATH.")
        specs.append((method.strip(), Path(path.strip())))
    return specs


def run_recall_cost(args: argparse.Namespace) -> None:
    samples = load_qa_dataset(args.dataset_path)
    if args.limit is not None:
        samples = samples[: args.limit]
    output_dir = args.output_dir
    predictor = SWATQAPredictor(
        kg_path=args.kg_path,
        index_dir=args.kg_index_dir,
        embed_model_path=args.embed_model_path,
        retrieval_backend=args.retrieval_backend,
        retrieval_strategy="hierarchical",
    )
    rows = compute_kg_recall_cost_rows(
        predictor=predictor,
        samples=samples,
        file_k_values=args.kg_file_k,
        param_k_values=args.kg_param_k,
        retrieval_strategy="hierarchical",
    )

    if not args.skip_flat:
        rows.extend(
            compute_kg_recall_cost_rows(
                predictor=predictor,
                samples=samples,
                file_k_values=args.kg_file_k,
                param_k_values=args.kg_param_k,
                retrieval_strategy="flat",
            )
        )

    if not args.skip_text_rag:
        rag_samples = load_rag_eval_dataset(args.dataset_path)
        if args.limit is not None:
            rag_samples = rag_samples[: args.limit]
        retriever = RAGRetriever(
            index_dir=args.rag_index_dir,
            model_path=args.rag_embed_model_path,
            device=args.device,
        )
        rows.extend(
            compute_rag_recall_cost_rows(
                retriever=retriever,
                samples=rag_samples,
                top_k_values=args.rag_top_k,
            )
        )

    _write_json(output_dir / "candidate_recall_cost_rows.json", rows)
    _write_csv(output_dir / "candidate_recall_cost_rows.csv", rows)
    render_recall_cost_svg(rows, output_dir / "candidate_recall_cost_curve.svg")
    LOGGER.info("Wrote recall-cost outputs to %s", output_dir)


def run_hallucination_types(args: argparse.Namespace) -> None:
    output_dir = args.output_dir
    predictor = SWATQAPredictor(kg_path=args.kg_path, retrieval_backend="sparse")
    specs = _parse_prediction_specs(args.prediction, output_dir)
    rows: List[Dict[str, Any]] = []
    for method, path in specs:
        rows.extend(classify_prediction_rows(method, _read_jsonl(path), predictor.views))

    _write_json(output_dir / "hallucination_type_rows.json", rows)
    _write_csv(output_dir / "hallucination_type_rows.csv", rows)
    render_hallucination_svg(rows, output_dir / "hallucination_type_stacked_bar.svg")
    LOGGER.info("Wrote hallucination outputs to %s", output_dir)


def _flatten_metrics(method: str, report: Mapping[str, Any]) -> Dict[str, Any]:
    metrics = dict(report.get("all_metrics", {}))
    return {
        "method": method,
        "precision": metrics.get("precision", 0.0),
        "recall": metrics.get("recall", 0.0),
        "f1": metrics.get("f1", 0.0),
        "file_hit_rate": metrics.get("file_hit_rate", 0.0),
        "exact_match": metrics.get("exact_match", 0.0),
        "sample_count": metrics.get("sample_count", report.get("total_queries", 0)),
    }


def _write_prediction_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_ablation(args: argparse.Namespace) -> None:
    output_dir = args.output_dir
    samples = load_qa_dataset(args.dataset_path)
    if args.limit is not None:
        samples = samples[: args.limit]

    client_factory = lambda: create_chat_client(args.provider, args.api_key, args.base_url)
    client = client_factory()
    model = resolve_default_model(args.provider, args.model)
    extra_body = build_chat_completion_extra_body(args.provider, args.deepseek_thinking)
    predictor = SWATQAPredictor(
        kg_path=args.kg_path,
        index_dir=args.kg_index_dir,
        embed_model_path=args.embed_model_path,
        retrieval_backend=args.retrieval_backend,
    )

    summary_rows: List[Dict[str, Any]] = []
    for strategy, method, prediction_name in (
        ("flat", "Flat Entity-RAG", "ablation_flat_predictions.jsonl"),
        ("hierarchical", "Hierarchical KG-RAG", "ablation_hierarchical_predictions.jsonl"),
    ):
        report, prediction_rows = evaluate_dataset(
            predictor=predictor,
            samples=samples,
            mode="llm",
            knowledge_mode="rag",
            client=client,
            client_factory=client_factory,
            model=model,
            temperature=args.temperature,
            top_k_files=args.top_k_files,
            top_k_params_per_file=args.top_k_params_per_file,
            max_tuples=args.max_tuples,
            retrieval_strategy=strategy,
            extra_body=extra_body,
            show_progress=not args.no_progress,
            parallel_workers=args.parallel_workers,
        )
        report_dict = report.as_dict()
        report_dict["dataset_path"] = str(args.dataset_path)
        report_dict["retrieval_strategy"] = strategy
        _write_json(output_dir / f"ablation_{strategy}_eval.json", report_dict)
        _write_prediction_rows(output_dir / prediction_name, prediction_rows)
        summary_rows.append(_flatten_metrics(method, report_dict))

    _write_json(output_dir / "ablation_summary.json", summary_rows)
    _write_csv(output_dir / "ablation_summary.csv", summary_rows)
    render_ablation_svg(summary_rows, output_dir / "ablation_metrics.svg")
    LOGGER.info("Wrote ablation outputs to %s", output_dir)


def _load_json_if_exists(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def run_render_report(args: argparse.Namespace) -> None:
    output_dir = args.output_dir
    recall_rows = _load_json_if_exists(output_dir / "candidate_recall_cost_rows.json") or []
    hallucination_rows = _load_json_if_exists(output_dir / "hallucination_type_rows.json") or []
    ablation_rows = _load_json_if_exists(output_dir / "ablation_summary.json") or []

    lines = [
        "# SWAT-KG Experiment Summary",
        "",
        f"- Output directory: `{output_dir}`",
        f"- Recall-cost points: {len(recall_rows)}",
        f"- Hallucination rows: {len(hallucination_rows)}",
        f"- Ablation methods: {len(ablation_rows)}",
        "",
        "## Best Candidate Recall",
    ]
    if recall_rows:
        best = max(recall_rows, key=lambda row: float(row.get("candidate_recall", 0.0)))
        lines.append(
            f"- {best.get('method')} recall={best.get('candidate_recall')} "
            f"context_chars={best.get('context_char_count')}"
        )
    else:
        lines.append("- No recall-cost rows found.")

    lines.extend(["", "## Ablation"])
    if ablation_rows:
        for row in ablation_rows:
            lines.append(
                f"- {row.get('method')}: F1={row.get('f1')}, "
                f"recall={row.get('recall')}, precision={row.get('precision')}"
            )
    else:
        lines.append("- No ablation summary found.")

    lines.extend(["", "## Files"])
    for filename in (
        "candidate_recall_cost_curve.svg",
        "hallucination_type_stacked_bar.svg",
        "ablation_metrics.svg",
    ):
        if (output_dir / filename).exists():
            lines.append(f"- `{filename}`")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    LOGGER.info("Wrote summary report to %s", output_dir / "summary.md")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SWAT-KG experiment runner")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    subparsers = parser.add_subparsers(dest="command", required=True)

    recall = subparsers.add_parser("recall-cost", help="Compute candidate recall vs context cost curves.")
    recall.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET_PATH)
    recall.add_argument("--output-dir", type=Path, required=True)
    recall.add_argument("--kg-path", type=Path, default=DEFAULT_KG_PATH)
    recall.add_argument("--kg-index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    recall.add_argument("--rag-index-dir", type=Path, default=Path("rag/index/manual_qwen3_0.6b"))
    recall.add_argument("--embed-model-path", type=Path, default=DEFAULT_EMBED_MODEL_PATH)
    recall.add_argument("--rag-embed-model-path", type=Path, default=None)
    recall.add_argument("--device", default="cpu")
    recall.add_argument("--retrieval-backend", default="sparse", choices=["auto", "sparse", "dense"])
    recall.add_argument("--kg-file-k", type=_parse_int_list, default=[2, 4, 6, 8, 10])
    recall.add_argument("--kg-param-k", type=_parse_int_list, default=[2, 4, 6, 8])
    recall.add_argument("--rag-top-k", type=_parse_int_list, default=[1, 3, 5, 10, 15, 20])
    recall.add_argument("--limit", type=int, default=None)
    recall.add_argument("--skip-text-rag", action="store_true")
    recall.add_argument("--skip-flat", action="store_true")
    recall.add_argument("--no-progress", action="store_true")
    recall.set_defaults(func=run_recall_cost)

    hallucination = subparsers.add_parser("hallucination-types", help="Classify hallucination error types from prediction JSONL files.")
    hallucination.add_argument("--output-dir", type=Path, required=True)
    hallucination.add_argument("--kg-path", type=Path, default=DEFAULT_KG_PATH)
    hallucination.add_argument("--prediction", action="append", default=[], help="Prediction input as METHOD=PATH. Defaults to known existing outputs.")
    hallucination.set_defaults(func=run_hallucination_types)

    ablation = subparsers.add_parser("ablation", help="Run flat vs hierarchical KG-RAG tuple prediction.")
    ablation.add_argument("--dataset-path", type=Path, default=Path("dataset/swat_qa_dataset_golden.json"))
    ablation.add_argument("--output-dir", type=Path, required=True)
    ablation.add_argument("--kg-path", type=Path, default=DEFAULT_KG_PATH)
    ablation.add_argument("--kg-index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    ablation.add_argument("--embed-model-path", type=Path, default=DEFAULT_EMBED_MODEL_PATH)
    ablation.add_argument("--retrieval-backend", default="dense", choices=["auto", "sparse", "dense"])
    ablation.add_argument("--provider", default=DEFAULT_PROVIDER, choices=["deepseek", "glm", "openai", "minimax"])
    ablation.add_argument("--model", default=None)
    ablation.add_argument("--api-key", default=None)
    ablation.add_argument("--base-url", default=None)
    ablation.add_argument("--deepseek-thinking", default="disabled", choices=["disabled", "enabled"])
    ablation.add_argument("--temperature", type=float, default=0.0)
    ablation.add_argument("--top-k-files", type=int, default=10)
    ablation.add_argument("--top-k-params-per-file", type=int, default=5)
    ablation.add_argument("--max-tuples", type=int, default=20)
    ablation.add_argument("--parallel-workers", type=int, default=4)
    ablation.add_argument("--limit", type=int, default=None)
    ablation.add_argument("--no-progress", action="store_true")
    ablation.set_defaults(func=run_ablation)

    report = subparsers.add_parser("render-report", help="Render output/experiment summary.md from existing result files.")
    report.add_argument("--output-dir", type=Path, required=True)
    report.set_defaults(func=run_render_report)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="%(asctime)s [%(levelname)s] %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
