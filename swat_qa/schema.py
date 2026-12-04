from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class TuplePath:
    file: str
    parameter: str

    def as_dict(self) -> Dict[str, str]:
        return {"file": self.file, "parameter": self.parameter}


@dataclass
class FileRecord:
    entity_id: str
    name: str
    aliases: List[str]
    attributes: Dict[str, Any]
    search_text: str


@dataclass
class ParameterRecord:
    entity_id: str
    file_name: str
    code: str
    attributes: Dict[str, Any]
    search_text: str


@dataclass
class SWATQASample:
    query_id: str
    nl_query: str
    difficulty: str
    ground_truth_paths: List[TuplePath]


@dataclass
class CandidatePath:
    file: str
    parameter: str
    score: float
    full_name: str
    description: str

    def as_dict(self) -> Dict[str, Any]:
        return {
            "file": self.file,
            "parameter": self.parameter,
            "score": round(self.score, 6),
            "full_name": self.full_name,
            "description": self.description,
        }


@dataclass
class RetrievalResult:
    file_scores: List[Tuple[str, float]]
    candidates: List[CandidatePath]


@dataclass
class PredictionResult:
    query: str
    mode: str
    predicted_paths: List[TuplePath]
    retrieval: RetrievalResult
    query_intent: str = ""
    retrieval_context: Optional[Dict[str, Any]] = None

    def as_dict(self) -> Dict[str, Any]:
        payload = {
            "query": self.query,
            "mode": self.mode,
            "query_intent": self.query_intent,
            "predicted_paths": [path.as_dict() for path in self.predicted_paths],
            "retrieval": {
                "file_scores": [
                    {"file": file_name, "score": round(score, 6)}
                    for file_name, score in self.retrieval.file_scores
                ],
                "candidates": [candidate.as_dict() for candidate in self.retrieval.candidates],
            },
        }
        if self.retrieval_context is not None:
            payload["retrieval_context"] = self.retrieval_context
        return payload


@dataclass
class MetricBundle:
    precision: float
    recall: float
    f1: float
    file_hit_rate: float
    exact_match: float
    sample_count: int


@dataclass
class CoverageBundle:
    total_queries: int
    fully_covered_queries: int
    partially_covered_queries: int
    total_gold_tuples: int
    covered_gold_tuples: int
    coverage_ratio: float
    uncovered_examples: List[Dict[str, Any]]


@dataclass
class EvaluationReport:
    dataset_path: str
    mode: str
    total_queries: int
    all_metrics: MetricBundle
    covered_metrics: MetricBundle
    coverage: CoverageBundle
    difficulty_breakdown: Dict[str, Dict[str, float]]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "dataset_path": self.dataset_path,
            "mode": self.mode,
            "total_queries": self.total_queries,
            "all_metrics": asdict(self.all_metrics),
            "covered_metrics": asdict(self.covered_metrics),
            "coverage": asdict(self.coverage),
            "difficulty_breakdown": self.difficulty_breakdown,
        }
