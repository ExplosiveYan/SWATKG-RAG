from __future__ import annotations

import concurrent.futures
import logging
import threading
from collections import defaultdict
from typing import Any, Callable, DefaultDict, Dict, List, Optional, Sequence, Set, Tuple

try:  # optional: only needed for vendor (OpenAI-compatible) endpoints
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore[assignment,misc]

from .config import DEFAULT_DATASET_PATH, DEFAULT_MODEL
from .schema import CoverageBundle, EvaluationReport, MetricBundle, SWATQASample
from .text import normalize_param_code

LOGGER = logging.getLogger(__name__)


class _LogProgress:
    def __init__(self, total: int) -> None:
        self.total = total
        self.current = 0
        self.step = max(total // 20, 1) if total > 0 else 1

    def update(self, n: int = 1) -> None:
        self.current += n
        if self.total == 0:
            return
        if self.current == 1 or self.current == self.total or self.current % self.step == 0:
            LOGGER.info(
                "Evaluation progress: %d/%d (%.1f%%)",
                self.current,
                self.total,
                self.current / self.total * 100.0,
            )

    def close(self) -> None:
        return None


def _safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def compute_metric_bundle(records: Sequence[Tuple[Set[Tuple[str, str]], Set[Tuple[str, str]]]]) -> MetricBundle:
    if not records:
        return MetricBundle(0.0, 0.0, 0.0, 0.0, 0.0, 0)

    tp_total = 0
    pred_total = 0
    gold_total = 0
    file_tp_total = 0
    file_gold_total = 0
    exact_matches = 0

    for gold_set, pred_set in records:
        intersection = gold_set & pred_set
        tp_total += len(intersection)
        pred_total += len(pred_set)
        gold_total += len(gold_set)

        gold_files = {file_name for file_name, _ in gold_set}
        pred_files = {file_name for file_name, _ in pred_set}
        file_tp_total += len(gold_files & pred_files)
        file_gold_total += len(gold_files)

        if gold_set == pred_set:
            exact_matches += 1

    precision = _safe_div(tp_total, pred_total)
    recall = _safe_div(tp_total, gold_total)
    f1 = _safe_div(2 * precision * recall, precision + recall) if (precision + recall) else 0.0
    file_hit_rate = _safe_div(file_tp_total, file_gold_total)
    exact_match = _safe_div(exact_matches, len(records))

    return MetricBundle(
        precision=precision,
        recall=recall,
        f1=f1,
        file_hit_rate=file_hit_rate,
        exact_match=exact_match,
        sample_count=len(records),
    )


def _create_progress(total: int, show_progress: bool) -> Any:
    if not show_progress:
        return _LogProgress(0)

    try:
        from tqdm.auto import tqdm  # type: ignore

        return tqdm(total=total, desc="Evaluating", unit="sample")
    except Exception:
        LOGGER.info("tqdm is unavailable; falling back to log-based progress reporting.")
        return _LogProgress(total)


def evaluate_dataset(
    predictor: Any,
    samples: Sequence[SWATQASample],
    mode: str = "llm",
    knowledge_mode: str = "rag",
    client: Optional[OpenAI] = None,
    client_factory: Optional[Callable[[], OpenAI]] = None,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.0,
    top_k_files: int = 8,
    top_k_params_per_file: int = 8,
    max_tuples: int = 10,
    retrieval_strategy: Optional[str] = None,
    extra_body: Optional[Dict[str, Any]] = None,
    show_progress: bool = True,
    parallel_workers: int = 1,
) -> Tuple[EvaluationReport, List[Dict[str, Any]]]:
    if mode != "llm":
        raise ValueError(f"Unsupported evaluation mode: {mode}. Only 'llm' is supported.")
    if client is None:
        raise RuntimeError("Dataset evaluation requires an OpenAI-compatible client.")
    if parallel_workers < 1:
        raise ValueError("parallel_workers must be at least 1.")

    all_records: List[Tuple[Set[Tuple[str, str]], Set[Tuple[str, str]]]] = []
    covered_records: List[Tuple[Set[Tuple[str, str]], Set[Tuple[str, str]]]] = []
    uncovered_examples: List[Dict[str, Any]] = []
    prediction_rows: List[Dict[str, Any]] = []
    difficulty_groups: DefaultDict[str, List[Tuple[Set[Tuple[str, str]], Set[Tuple[str, str]]]]] = defaultdict(list)

    fully_covered_queries = 0
    partially_covered_queries = 0
    total_gold_tuples = 0
    covered_gold_tuples = 0

    progress = _create_progress(len(samples), show_progress=show_progress)
    predictions: List[Any] = [None] * len(samples)
    thread_local = threading.local()

    def _get_client() -> OpenAI:
        if parallel_workers == 1 or client_factory is None:
            return client
        existing = getattr(thread_local, "client", None)
        if existing is None:
            existing = client_factory()
            thread_local.client = existing
        return existing

    def _predict_one(sample: SWATQASample) -> Any:
        return predictor.predict(
            query=sample.nl_query,
            mode=mode,
            knowledge_mode=knowledge_mode,
            client=_get_client(),
            model=model,
            temperature=temperature,
            top_k_files=top_k_files,
            top_k_params_per_file=top_k_params_per_file,
            max_tuples=max_tuples,
            retrieval_strategy=retrieval_strategy,
            extra_body=extra_body,
        )

    try:
        if parallel_workers == 1:
            for idx, sample in enumerate(samples):
                try:
                    predictions[idx] = _predict_one(sample)
                except Exception as exc:
                    predictions[idx] = exc
                    LOGGER.warning(
                        "Prediction failed for sample %s (%r): %s",
                        sample.query_id,
                        sample.nl_query[:80],
                        exc,
                    )
                progress.update(1)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=parallel_workers) as executor:
                future_to_idx = {
                    executor.submit(_predict_one, sample): idx
                    for idx, sample in enumerate(samples)
                }
                for future in concurrent.futures.as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    sample = samples[idx]
                    try:
                        predictions[idx] = future.result()
                    except Exception as exc:
                        predictions[idx] = exc
                        LOGGER.warning(
                            "Prediction failed for sample %s (%r): %s",
                            sample.query_id,
                            sample.nl_query[:80],
                            exc,
                        )
                    progress.update(1)
    finally:
        progress.close()

    for sample, prediction in zip(samples, predictions):
        if prediction is None:
            raise RuntimeError(f"Missing prediction result for sample {sample.query_id}")

        gold_paths = [predictor.views.canonicalize_tuple(path.file, path.parameter) for path in sample.ground_truth_paths]
        prediction_mode = "llm"
        prediction_error: Optional[str] = None
        if isinstance(prediction, Exception):
            pred_paths = []
            prediction_mode = "error"
            prediction_error = str(prediction)
            retrieval_context: Dict[str, Any] = {
                "retrieval_strategy": "error",
                "context_char_count": 0,
                "estimated_token_count": 0,
                "candidate_count": 0,
                "file_scores": [],
                "candidates": [],
            }
        else:
            pred_paths = [predictor.views.canonicalize_tuple(path.file, path.parameter) for path in prediction.predicted_paths]
            prediction_mode = prediction.mode
            retrieval_context = prediction.retrieval_context or {}

        gold_set = {(path.file, normalize_param_code(path.parameter)) for path in gold_paths}
        pred_set = {(path.file, normalize_param_code(path.parameter)) for path in pred_paths}
        covered_gold_set = {
            (path.file, normalize_param_code(path.parameter))
            for path in gold_paths
            if predictor.views.tuple_exists(path)
        }

        total_gold_tuples += len(gold_set)
        covered_gold_tuples += len(covered_gold_set)

        if len(covered_gold_set) == len(gold_set):
            fully_covered_queries += 1
        elif covered_gold_set:
            partially_covered_queries += 1
            uncovered = sorted(gold_set - covered_gold_set)
            uncovered_examples.append(
                {
                    "query_id": sample.query_id,
                    "query": sample.nl_query,
                    "uncovered_gold_paths": [
                        {"file": file_name, "parameter": parameter}
                        for file_name, parameter in uncovered
                    ],
                }
            )
        else:
            uncovered_examples.append(
                {
                    "query_id": sample.query_id,
                    "query": sample.nl_query,
                    "uncovered_gold_paths": [
                        {"file": file_name, "parameter": parameter}
                        for file_name, parameter in sorted(gold_set)
                    ],
                }
            )

        all_records.append((gold_set, pred_set))
        difficulty_groups[sample.difficulty].append((gold_set, pred_set))
        if covered_gold_set:
            covered_records.append((covered_gold_set, pred_set))

        prediction_rows.append(
            {
                "query_id": sample.query_id,
                "difficulty": sample.difficulty,
                "query": sample.nl_query,
                "mode": prediction_mode,
                "knowledge_mode": knowledge_mode,
                "gold_paths": [path.as_dict() for path in gold_paths],
                "predicted_paths": [path.as_dict() for path in pred_paths],
                "covered_gold_paths": [
                    {"file": file_name, "parameter": parameter}
                    for file_name, parameter in sorted(covered_gold_set)
                ],
                "retrieval_context": retrieval_context,
                "error": prediction_error,
            }
        )

    difficulty_breakdown: Dict[str, Dict[str, float]] = {}
    for difficulty, records in difficulty_groups.items():
        bundle = compute_metric_bundle(records)
        difficulty_breakdown[difficulty] = {
            "precision": bundle.precision,
            "recall": bundle.recall,
            "f1": bundle.f1,
            "file_hit_rate": bundle.file_hit_rate,
            "exact_match": bundle.exact_match,
            "sample_count": float(bundle.sample_count),
        }

    coverage = CoverageBundle(
        total_queries=len(samples),
        fully_covered_queries=fully_covered_queries,
        partially_covered_queries=partially_covered_queries,
        total_gold_tuples=total_gold_tuples,
        covered_gold_tuples=covered_gold_tuples,
        coverage_ratio=_safe_div(covered_gold_tuples, total_gold_tuples),
        uncovered_examples=uncovered_examples[:50],
    )
    report = EvaluationReport(
        dataset_path=str(DEFAULT_DATASET_PATH),
        mode=mode,
        total_queries=len(samples),
        all_metrics=compute_metric_bundle(all_records),
        covered_metrics=compute_metric_bundle(covered_records),
        coverage=coverage,
        difficulty_breakdown=difficulty_breakdown,
    )
    return report, prediction_rows
