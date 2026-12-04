from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from .client import build_chat_completion_extra_body, create_chat_client, resolve_default_model
from .config import DEFAULT_DATASET_PATH, DEFAULT_EMBED_MODEL_PATH, DEFAULT_INDEX_DIR, DEFAULT_KG_PATH, DEFAULT_PROVIDER
from .dataset import load_qa_dataset
from .evaluation import evaluate_dataset
from .retrieval import SWATQAPredictor


def _metric_delta(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, float]:
    keys = ("precision", "recall", "f1", "file_hit_rate", "exact_match")
    return {
        key: float(left.get(key, 0.0)) - float(right.get(key, 0.0))
        for key in keys
    }


def _prediction_output_with_suffix(path: Path, suffix: str) -> Path:
    return path.with_name(f"{path.stem}_{suffix}{path.suffix}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SWAT KG-augmented QA predictor and evaluator")
    parser.add_argument("--kg-path", type=Path, default=DEFAULT_KG_PATH, help="Path to swat_kg.json")
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR, help="Directory containing file_embeddings.npz and parameter_embeddings.npz")
    parser.add_argument("--embed-model-path", type=Path, default=DEFAULT_EMBED_MODEL_PATH, help="SentenceTransformer embedding model path used for dense query encoding")
    parser.add_argument("--retrieval-backend", type=str, default="dense", choices=["auto", "sparse", "dense"], help="Retrieval backend: 'dense' enables embedding retrieval, 'auto' currently falls back to sparse when dense is not explicitly requested")
    parser.add_argument("--retrieval-strategy", type=str, default="hierarchical", choices=["hierarchical", "flat"], help="KG retrieval strategy for RAG mode.")
    parser.add_argument("--query", type=str, default=None, help="Single natural-language query to predict.")
    parser.add_argument("--dataset-path", type=Path, default=None, help="Dataset path for evaluation mode.")
    parser.add_argument("--mode", type=str, default="llm", choices=["llm"], help="Prediction mode. Only LLM is supported.")
    parser.add_argument("--knowledge-mode", type=str, default="rag", choices=["rag", "llm_only"], help="Knowledge condition for LLM prediction: 'rag' uses KG retrieval context, 'llm_only' disables all external retrieval context.")
    parser.add_argument("--compare-knowledge-modes", action="store_true", help="Evaluate both 'rag' and 'llm_only' on the same inputs and output a comparison report.")
    parser.add_argument("--provider", type=str, default=DEFAULT_PROVIDER, choices=["deepseek", "glm", "openai", "minimax"], help="OpenAI-compatible provider.")
    parser.add_argument("--model", type=str, default=None, help="Chat model name for LLM mode. Defaults depend on --provider.")
    parser.add_argument("--deepseek-thinking", type=str, default="disabled", choices=["disabled", "enabled"], help="DeepSeek V4 thinking mode toggle.")
    parser.add_argument("--api-key", type=str, default=None, help="Override API key for LLM mode.")
    parser.add_argument("--base-url", type=str, default=None, help="Override base URL for LLM mode.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature for LLM mode.")
    parser.add_argument("--top-k-files", type=int, default=10, help="Number of retrieved files.")
    parser.add_argument("--top-k-params-per-file", type=int, default=5, help="Number of retrieved parameters per file.")
    parser.add_argument("--max-tuples", type=int, default=20, help="Maximum number of returned file-parameter tuples.")
    parser.add_argument("--parallel-workers", type=int, default=4, help="Number of parallel LLM requests during dataset evaluation.")
    parser.add_argument("--limit", type=int, default=None, help="Optional dataset sample limit for quick evaluation.")
    parser.add_argument("--difficulty", type=str, default=None, help="Optional difficulty filter for dataset evaluation.")
    parser.add_argument("--report-output", type=Path, default=None, help="Write evaluation report JSON to this path.")
    parser.add_argument("--predictions-output", type=Path, default=None, help="Write dataset predictions JSONL to this path.")
    parser.add_argument("--no-progress", action="store_true", help="Disable progress display during dataset evaluation.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="%(asctime)s [%(levelname)s] %(message)s")

    if not args.query and not args.dataset_path:
        parser.error("Either --query or --dataset-path must be provided.")

    predictor = SWATQAPredictor(
        kg_path=args.kg_path,
        index_dir=args.index_dir,
        embed_model_path=args.embed_model_path,
        retrieval_backend=args.retrieval_backend,
        retrieval_strategy=args.retrieval_strategy,
    )
    client = create_chat_client(args.provider, args.api_key, args.base_url)
    model = resolve_default_model(args.provider, args.model)
    extra_body = build_chat_completion_extra_body(args.provider, args.deepseek_thinking)

    if args.query:
        if args.compare_knowledge_modes:
            comparison: Dict[str, Any] = {
                "query": args.query,
                "mode": args.mode,
                "results": {},
            }
            for knowledge_mode in ("rag", "llm_only"):
                result = predictor.predict(
                    query=args.query,
                    mode=args.mode,
                    knowledge_mode=knowledge_mode,
                    client=client,
                    model=model,
                    temperature=args.temperature,
                    top_k_files=args.top_k_files,
                    top_k_params_per_file=args.top_k_params_per_file,
                    max_tuples=args.max_tuples,
                    retrieval_strategy=args.retrieval_strategy,
                    extra_body=extra_body,
                )
                comparison["results"][knowledge_mode] = result.as_dict()
            print(json.dumps(comparison, ensure_ascii=False, indent=2))
            return

        result = predictor.predict(
            query=args.query,
            mode=args.mode,
            knowledge_mode=args.knowledge_mode,
            client=client,
            model=model,
            temperature=args.temperature,
            top_k_files=args.top_k_files,
            top_k_params_per_file=args.top_k_params_per_file,
            max_tuples=args.max_tuples,
            retrieval_strategy=args.retrieval_strategy,
            extra_body=extra_body,
        )
        result_dict = result.as_dict()
        result_dict["knowledge_mode"] = args.knowledge_mode
        print(json.dumps(result_dict, ensure_ascii=False, indent=2))
        return

    dataset_path = args.dataset_path or DEFAULT_DATASET_PATH
    samples = load_qa_dataset(dataset_path)
    if args.difficulty:
        samples = [sample for sample in samples if sample.difficulty.lower() == args.difficulty.lower()]
    if args.limit is not None:
        samples = samples[: args.limit]

    client_factory = lambda: create_chat_client(args.provider, args.api_key, args.base_url)

    if args.compare_knowledge_modes:
        comparison_reports: Dict[str, Dict[str, Any]] = {}
        comparison_predictions: Dict[str, Any] = {}
        for knowledge_mode in ("rag", "llm_only"):
            report, prediction_rows = evaluate_dataset(
                predictor=predictor,
                samples=samples,
                mode=args.mode,
                knowledge_mode=knowledge_mode,
                client=client,
                client_factory=client_factory,
                model=model,
                temperature=args.temperature,
                top_k_files=args.top_k_files,
                top_k_params_per_file=args.top_k_params_per_file,
                max_tuples=args.max_tuples,
                retrieval_strategy=args.retrieval_strategy,
                extra_body=extra_body,
                show_progress=not args.no_progress,
                parallel_workers=args.parallel_workers,
            )
            report_dict = report.as_dict()
            report_dict["dataset_path"] = str(dataset_path)
            report_dict["knowledge_mode"] = knowledge_mode
            comparison_reports[knowledge_mode] = report_dict
            comparison_predictions[knowledge_mode] = prediction_rows

        comparison_report = {
            "dataset_path": str(dataset_path),
            "mode": args.mode,
            "comparison": {
                "rag": comparison_reports["rag"],
                "llm_only": comparison_reports["llm_only"],
                "delta_rag_minus_llm_only": {
                    "all_metrics": _metric_delta(
                        comparison_reports["rag"]["all_metrics"],
                        comparison_reports["llm_only"]["all_metrics"],
                    ),
                    "covered_metrics": _metric_delta(
                        comparison_reports["rag"]["covered_metrics"],
                        comparison_reports["llm_only"]["covered_metrics"],
                    ),
                },
            },
        }
        print(json.dumps(comparison_report, ensure_ascii=False, indent=2))

        if args.report_output is not None:
            args.report_output.parent.mkdir(parents=True, exist_ok=True)
            args.report_output.write_text(json.dumps(comparison_report, ensure_ascii=False, indent=2), encoding="utf-8")
            logging.getLogger(__name__).info("Wrote comparison report to %s", args.report_output)

        if args.predictions_output is not None:
            args.predictions_output.parent.mkdir(parents=True, exist_ok=True)
            for knowledge_mode, rows in comparison_predictions.items():
                output_path = _prediction_output_with_suffix(args.predictions_output, knowledge_mode)
                with output_path.open("w", encoding="utf-8") as handle:
                    for row in rows:
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                logging.getLogger(__name__).info("Wrote %s prediction rows to %s", knowledge_mode, output_path)
        return

    report, prediction_rows = evaluate_dataset(
        predictor=predictor,
        samples=samples,
        mode=args.mode,
        knowledge_mode=args.knowledge_mode,
        client=client,
        client_factory=client_factory,
        model=model,
        temperature=args.temperature,
        top_k_files=args.top_k_files,
        top_k_params_per_file=args.top_k_params_per_file,
        max_tuples=args.max_tuples,
        retrieval_strategy=args.retrieval_strategy,
        extra_body=extra_body,
        show_progress=not args.no_progress,
        parallel_workers=args.parallel_workers,
    )
    report_dict = report.as_dict()
    report_dict["dataset_path"] = str(dataset_path)
    report_dict["knowledge_mode"] = args.knowledge_mode
    print(json.dumps(report_dict, ensure_ascii=False, indent=2))

    if args.report_output is not None:
        args.report_output.parent.mkdir(parents=True, exist_ok=True)
        args.report_output.write_text(json.dumps(report_dict, ensure_ascii=False, indent=2), encoding="utf-8")
        logging.getLogger(__name__).info("Wrote evaluation report to %s", args.report_output)

    if args.predictions_output is not None:
        args.predictions_output.parent.mkdir(parents=True, exist_ok=True)
        with args.predictions_output.open("w", encoding="utf-8") as handle:
            for row in prediction_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        logging.getLogger(__name__).info("Wrote prediction rows to %s", args.predictions_output)


if __name__ == "__main__":
    main()
