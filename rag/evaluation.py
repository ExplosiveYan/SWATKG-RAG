from __future__ import annotations

import concurrent.futures
import json
import logging
import threading
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, DefaultDict, Dict, List, Optional, Sequence, Tuple

try:  # optional: only needed for vendor (OpenAI-compatible) endpoints
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore[assignment,misc]

from swat_qa.evaluation import compute_metric_bundle
from swat_qa.schema import TuplePath
from swat_qa.text import normalize_file_name, normalize_param_code, safe_text

from .qa import RAGQAEngine, RAGPathPrediction
from .schema import ChunkSearchHit

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class RAGQAEvalSample:
    query_id: str
    nl_query: str
    difficulty: str
    ground_truth_paths: List[Dict[str, str]]
    nl_answer: Optional[str] = None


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
            LOGGER.info("RAG evaluation progress: %d/%d (%.1f%%)", self.current, self.total, self.current / self.total * 100.0)

    def close(self) -> None:
        return None


def _create_progress(total: int, show_progress: bool) -> Any:
    if not show_progress:
        return _LogProgress(0)
    try:
        from tqdm.auto import tqdm  # type: ignore

        return tqdm(total=total, desc="RAG evaluating", unit="sample")
    except Exception:
        LOGGER.info("tqdm is unavailable; falling back to log-based progress reporting.")
        return _LogProgress(total)


def load_rag_eval_dataset(dataset_path: Path) -> List[RAGQAEvalSample]:
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    samples: List[RAGQAEvalSample] = []
    for idx, item in enumerate(raw):
        query_id = safe_text(item.get("query_id") or f"Q_{idx:05d}")
        nl_query = safe_text(item.get("nl_query"))
        difficulty = safe_text(item.get("difficulty") or "Unknown")
        nl_answer = safe_text(item.get("nl_answer")) or None
        paths: List[Dict[str, str]] = []
        for path in item.get("ground_truth_paths", []) or []:
            if isinstance(path, dict) and "file" in path and "parameter" in path:
                paths.append(
                    {
                        "file": safe_text(path.get("file")),
                        "parameter": safe_text(path.get("parameter")),
                    }
                )
        samples.append(
            RAGQAEvalSample(
                query_id=query_id,
                nl_query=nl_query,
                difficulty=difficulty,
                ground_truth_paths=paths,
                nl_answer=nl_answer,
            )
        )
    return samples


def _normalize_text_for_match(text: str) -> str:
    return "".join(ch.lower() for ch in safe_text(text) if not ch.isspace())


def _char_tokens(text: str) -> List[str]:
    return [ch for ch in _normalize_text_for_match(text)]


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for left in a:
        curr = [0]
        for idx, right in enumerate(b, start=1):
            if left == right:
                curr.append(prev[idx - 1] + 1)
            else:
                curr.append(max(curr[-1], prev[idx]))
        prev = curr
    return prev[-1]


def compute_answer_metrics(reference: str, prediction: str) -> Dict[str, float]:
    ref_norm = _normalize_text_for_match(reference)
    pred_norm = _normalize_text_for_match(prediction)
    exact_match = 1.0 if ref_norm and ref_norm == pred_norm else 0.0

    ref_tokens = _char_tokens(reference)
    pred_tokens = _char_tokens(prediction)
    if not ref_tokens and not pred_tokens:
        return {"exact_match": 1.0, "char_precision": 1.0, "char_recall": 1.0, "char_f1": 1.0, "rouge_l": 1.0}
    if not ref_tokens or not pred_tokens:
        return {"exact_match": exact_match, "char_precision": 0.0, "char_recall": 0.0, "char_f1": 0.0, "rouge_l": 0.0}

    ref_counter: DefaultDict[str, int] = defaultdict(int)
    pred_counter: DefaultDict[str, int] = defaultdict(int)
    for token in ref_tokens:
        ref_counter[token] += 1
    for token in pred_tokens:
        pred_counter[token] += 1
    overlap = sum(min(ref_counter[token], pred_counter[token]) for token in pred_counter.keys())
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    lcs = _lcs_length(ref_tokens, pred_tokens)
    rouge_l_precision = lcs / len(pred_tokens)
    rouge_l_recall = lcs / len(ref_tokens)
    rouge_l = (
        2 * rouge_l_precision * rouge_l_recall / (rouge_l_precision + rouge_l_recall)
        if (rouge_l_precision + rouge_l_recall)
        else 0.0
    )

    return {
        "exact_match": exact_match,
        "char_precision": precision,
        "char_recall": recall,
        "char_f1": f1,
        "rouge_l": rouge_l,
    }


def _chunk_contains_term(chunk_text: str, term: str) -> bool:
    if not term:
        return False
    return _normalize_text_for_match(term) in _normalize_text_for_match(chunk_text)


def score_retrieval_hits(hits: Sequence[ChunkSearchHit], gold_paths: Sequence[Dict[str, str]]) -> Dict[str, Any]:
    gold_paths = list(gold_paths)
    if not gold_paths:
        return {
            "gold_tuple_count": 0,
            "tuple_support_count": 0,
            "tuple_support_recall": 0.0,
            "file_hit_count": 0,
            "file_hit_recall": 0.0,
            "parameter_hit_count": 0,
            "parameter_hit_recall": 0.0,
            "exact_tuple_support": 0.0,
        }

    file_hits = 0
    parameter_hits = 0
    tuple_hits = 0
    gold_files = {normalize_file_name(path["file"]) for path in gold_paths}
    matched_files = set()

    for path in gold_paths:
        file_name = safe_text(path["file"])
        parameter = safe_text(path["parameter"])
        normalized_file = normalize_file_name(file_name)
        file_matched = False
        parameter_matched = False
        tuple_matched = False

        for hit in hits:
            chunk_text = hit.chunk.text
            file_here = _chunk_contains_term(chunk_text, file_name)
            param_here = _chunk_contains_term(chunk_text, parameter)
            if file_here:
                file_matched = True
            if param_here:
                parameter_matched = True
            if file_here and param_here:
                tuple_matched = True
                break

        if file_matched:
            matched_files.add(normalized_file)
        if parameter_matched:
            parameter_hits += 1
        if tuple_matched:
            tuple_hits += 1

    file_hits = len(matched_files & gold_files)
    file_hit_recall = file_hits / len(gold_files) if gold_files else 0.0
    parameter_hit_recall = parameter_hits / len(gold_paths) if gold_paths else 0.0
    tuple_support_recall = tuple_hits / len(gold_paths) if gold_paths else 0.0

    return {
        "gold_tuple_count": len(gold_paths),
        "tuple_support_count": tuple_hits,
        "tuple_support_recall": tuple_support_recall,
        "file_hit_count": file_hits,
        "file_hit_recall": file_hit_recall,
        "parameter_hit_count": parameter_hits,
        "parameter_hit_recall": parameter_hit_recall,
        "exact_tuple_support": 1.0 if tuple_hits == len(gold_paths) else 0.0,
    }


def _aggregate_average(records: Sequence[Dict[str, float]], keys: Sequence[str]) -> Dict[str, float]:
    if not records:
        return {key: 0.0 for key in keys}
    return {key: sum(float(record.get(key, 0.0)) for record in records) / len(records) for key in keys}


def evaluate_rag_dataset(
    retriever: Any,
    samples: Sequence[RAGQAEvalSample],
    top_k: int = 5,
    qa_engine: Optional[RAGQAEngine] = None,
    show_progress: bool = True,
    parallel_workers: int = 1,
    client_factory: Optional[Callable[[], OpenAI]] = None,
    model: Optional[str] = None,
    temperature: float = 0.0,
    extra_body: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    if parallel_workers < 1:
        raise ValueError("parallel_workers must be at least 1.")

    progress = _create_progress(len(samples), show_progress=show_progress)
    predictions: List[Any] = [None] * len(samples)
    thread_local = threading.local()

    def _engine_for_thread() -> Optional[RAGQAEngine]:
        if qa_engine is not None:
            return qa_engine
        if client_factory is None or model is None:
            return None
        existing = getattr(thread_local, "qa_engine", None)
        if existing is None:
            existing = RAGQAEngine(
                retriever=retriever,
                client=client_factory(),
                model=model,
                temperature=temperature,
                extra_body=extra_body,
            )
            thread_local.qa_engine = existing
        return existing

    def _evaluate_one(sample: RAGQAEvalSample) -> Dict[str, Any]:
        hits = retriever.retrieve(sample.nl_query, top_k=top_k)
        retrieval_metrics = score_retrieval_hits(hits, sample.ground_truth_paths)
        answer_text = None
        answer_metrics = None
        engine = _engine_for_thread()
        if engine is not None:
            answer = engine.answer(sample.nl_query, top_k=top_k)
            answer_text = answer.answer
            if sample.nl_answer:
                answer_metrics = compute_answer_metrics(sample.nl_answer, answer.answer)
        return {
            "query_id": sample.query_id,
            "difficulty": sample.difficulty,
            "query": sample.nl_query,
            "reference_answer": sample.nl_answer,
            "predicted_answer": answer_text,
            "retrieved_chunks": [hit.as_dict() for hit in hits],
            "retrieval_metrics": retrieval_metrics,
            "answer_metrics": answer_metrics,
        }

    try:
        if parallel_workers == 1:
            for idx, sample in enumerate(samples):
                try:
                    predictions[idx] = _evaluate_one(sample)
                except Exception as exc:
                    predictions[idx] = exc
                    LOGGER.warning("RAG evaluation failed for sample %s (%r): %s", sample.query_id, sample.nl_query[:80], exc)
                progress.update(1)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=parallel_workers) as executor:
                future_to_idx = {executor.submit(_evaluate_one, sample): idx for idx, sample in enumerate(samples)}
                for future in concurrent.futures.as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    sample = samples[idx]
                    try:
                        predictions[idx] = future.result()
                    except Exception as exc:
                        predictions[idx] = exc
                        LOGGER.warning("RAG evaluation failed for sample %s (%r): %s", sample.query_id, sample.nl_query[:80], exc)
                    progress.update(1)
    finally:
        progress.close()

    rows: List[Dict[str, Any]] = []
    retrieval_records: List[Dict[str, float]] = []
    answer_records: List[Dict[str, float]] = []
    difficulty_retrieval: DefaultDict[str, List[Dict[str, float]]] = defaultdict(list)
    difficulty_answer: DefaultDict[str, List[Dict[str, float]]] = defaultdict(list)
    error_count = 0

    for sample, prediction in zip(samples, predictions):
        if isinstance(prediction, Exception):
            error_count += 1
            row = {
                "query_id": sample.query_id,
                "difficulty": sample.difficulty,
                "query": sample.nl_query,
                "reference_answer": sample.nl_answer,
                "predicted_answer": None,
                "retrieved_chunks": [],
                "retrieval_metrics": score_retrieval_hits([], sample.ground_truth_paths),
                "answer_metrics": None,
                "error": str(prediction),
            }
        else:
            row = dict(prediction)
            row["error"] = None

        rows.append(row)
        retrieval_metrics = row["retrieval_metrics"]
        retrieval_records.append(retrieval_metrics)
        difficulty_retrieval[sample.difficulty].append(retrieval_metrics)
        if row["answer_metrics"] is not None:
            answer_records.append(row["answer_metrics"])
            difficulty_answer[sample.difficulty].append(row["answer_metrics"])

    retrieval_summary = _aggregate_average(
        retrieval_records,
        keys=("tuple_support_recall", "file_hit_recall", "parameter_hit_recall", "exact_tuple_support"),
    )
    retrieval_summary["sample_count"] = float(len(samples))

    answer_summary = _aggregate_average(
        answer_records,
        keys=("exact_match", "char_precision", "char_recall", "char_f1", "rouge_l"),
    )
    answer_summary["sample_count"] = float(len(answer_records))

    difficulty_breakdown: Dict[str, Dict[str, Any]] = {}
    all_difficulties = set(difficulty_retrieval.keys()) | set(difficulty_answer.keys())
    for difficulty in sorted(all_difficulties):
        difficulty_breakdown[difficulty] = {
            "retrieval": _aggregate_average(
                difficulty_retrieval[difficulty],
                keys=("tuple_support_recall", "file_hit_recall", "parameter_hit_recall", "exact_tuple_support"),
            ),
            "answers": _aggregate_average(
                difficulty_answer[difficulty],
                keys=("exact_match", "char_precision", "char_recall", "char_f1", "rouge_l"),
            ),
            "sample_count": float(len(difficulty_retrieval[difficulty])),
            "answer_sample_count": float(len(difficulty_answer[difficulty])),
        }

    report = {
        "mode": "rag_baseline",
        "total_queries": len(samples),
        "top_k": top_k,
        "error_count": error_count,
        "retrieval_metrics": retrieval_summary,
        "answer_metrics": answer_summary,
        "difficulty_breakdown": difficulty_breakdown,
    }
    return report, rows


def _canonicalize_path_dict(path: Dict[str, str]) -> TuplePath:
    return TuplePath(
        file=normalize_file_name(safe_text(path.get("file"))),
        parameter=safe_text(path.get("parameter")),
    )


def evaluate_rag_task_dataset(
    qa_engine: RAGQAEngine,
    samples: Sequence[RAGQAEvalSample],
    top_k: int = 5,
    max_tuples: int = 20,
    show_progress: bool = True,
    parallel_workers: int = 1,
    extra_body: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    if parallel_workers < 1:
        raise ValueError("parallel_workers must be at least 1.")

    progress = _create_progress(len(samples), show_progress=show_progress)
    predictions: List[Any] = [None] * len(samples)

    def _predict_one(sample: RAGQAEvalSample) -> RAGPathPrediction:
        return qa_engine.predict_paths(sample.nl_query, top_k=top_k, max_tuples=max_tuples)

    try:
        if parallel_workers == 1:
            for idx, sample in enumerate(samples):
                try:
                    predictions[idx] = _predict_one(sample)
                except Exception as exc:
                    predictions[idx] = exc
                    LOGGER.warning(
                        "RAG task prediction failed for sample %s (%r): %s",
                        sample.query_id,
                        sample.nl_query[:80],
                        exc,
                    )
                progress.update(1)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=parallel_workers) as executor:
                future_to_idx = {executor.submit(_predict_one, sample): idx for idx, sample in enumerate(samples)}
                for future in concurrent.futures.as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    sample = samples[idx]
                    try:
                        predictions[idx] = future.result()
                    except Exception as exc:
                        predictions[idx] = exc
                        LOGGER.warning(
                            "RAG task prediction failed for sample %s (%r): %s",
                            sample.query_id,
                            sample.nl_query[:80],
                            exc,
                        )
                    progress.update(1)
    finally:
        progress.close()

    records: List[Tuple[set[Tuple[str, str]], set[Tuple[str, str]]]] = []
    rows: List[Dict[str, Any]] = []
    difficulty_groups: DefaultDict[str, List[Tuple[set[Tuple[str, str]], set[Tuple[str, str]]]]] = defaultdict(list)
    error_count = 0

    for sample, prediction in zip(samples, predictions):
        gold_paths = [_canonicalize_path_dict(path) for path in sample.ground_truth_paths]
        gold_set = {(path.file, normalize_param_code(path.parameter)) for path in gold_paths}

        if isinstance(prediction, Exception):
            pred_paths: List[TuplePath] = []
            row = {
                "query_id": sample.query_id,
                "difficulty": sample.difficulty,
                "query": sample.nl_query,
                "mode": "error",
                "query_intent": "",
                "gold_paths": [path.as_dict() for path in gold_paths],
                "predicted_paths": [],
                "retrieved_chunks": [],
                "error": str(prediction),
            }
            error_count += 1
        else:
            pred_paths = [
                TuplePath(file=normalize_file_name(path.file), parameter=path.parameter)
                for path in prediction.predicted_paths
            ]
            row = {
                "query_id": sample.query_id,
                "difficulty": sample.difficulty,
                "query": sample.nl_query,
                "mode": "rag_task",
                "query_intent": prediction.query_intent,
                "gold_paths": [path.as_dict() for path in gold_paths],
                "predicted_paths": [path.as_dict() for path in pred_paths],
                "retrieved_chunks": [hit.as_dict() for hit in prediction.retrieved_chunks],
                "error": None,
            }

        pred_set = {(path.file, normalize_param_code(path.parameter)) for path in pred_paths}
        records.append((gold_set, pred_set))
        difficulty_groups[sample.difficulty].append((gold_set, pred_set))
        rows.append(row)

    all_metrics = compute_metric_bundle(records)
    difficulty_breakdown: Dict[str, Dict[str, float]] = {}
    for difficulty, group_records in difficulty_groups.items():
        bundle = compute_metric_bundle(group_records)
        difficulty_breakdown[difficulty] = {
            "precision": bundle.precision,
            "recall": bundle.recall,
            "f1": bundle.f1,
            "file_hit_rate": bundle.file_hit_rate,
            "exact_match": bundle.exact_match,
            "sample_count": float(bundle.sample_count),
        }

    report = {
        "mode": "rag_task_baseline",
        "total_queries": len(samples),
        "top_k": top_k,
        "max_tuples": max_tuples,
        "error_count": error_count,
        "all_metrics": {
            "precision": all_metrics.precision,
            "recall": all_metrics.recall,
            "f1": all_metrics.f1,
            "file_hit_rate": all_metrics.file_hit_rate,
            "exact_match": all_metrics.exact_match,
            "sample_count": float(all_metrics.sample_count),
        },
        "difficulty_breakdown": difficulty_breakdown,
    }
    return report, rows
