from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Optional, Sequence

from swat_qa.client import build_chat_completion_extra_body, create_chat_client, resolve_default_model
from swat_qa.config import DEFAULT_PROVIDER

from .config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CHUNK_MAX_CHARS,
    DEFAULT_CHUNK_OVERLAP_CHARS,
    DEFAULT_DEVICE,
    DEFAULT_DOCUMENT_PATH,
    DEFAULT_EMBED_MODEL_PATH,
    DEFAULT_INDEX_DIR,
)
from .evaluation import evaluate_rag_dataset, evaluate_rag_task_dataset, load_rag_eval_dataset
from .indexing import build_rag_index
from .qa import RAGQAEngine
from .retriever import RAGRetriever


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="General RAG baseline for the SWAT manual.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build-index", help="Chunk the manual and build a dense vector index.")
    build_parser.add_argument("--document-path", type=Path, default=DEFAULT_DOCUMENT_PATH, help="Markdown document to chunk.")
    build_parser.add_argument("--output-dir", type=Path, default=DEFAULT_INDEX_DIR, help="Directory for vector index files.")
    build_parser.add_argument("--embed-model-path", type=Path, default=DEFAULT_EMBED_MODEL_PATH, help="SentenceTransformer model path.")
    build_parser.add_argument("--device", type=str, default=DEFAULT_DEVICE, help="Embedding device, e.g. cpu.")
    build_parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Embedding batch size.")
    build_parser.add_argument("--max-chars", type=int, default=DEFAULT_CHUNK_MAX_CHARS, help="Maximum characters per chunk.")
    build_parser.add_argument("--overlap-chars", type=int, default=DEFAULT_CHUNK_OVERLAP_CHARS, help="Overlap size between adjacent chunks.")

    retrieve_parser = subparsers.add_parser("retrieve", help="Retrieve top-k chunks from the built index.")
    retrieve_parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR, help="Directory containing the built vector index.")
    retrieve_parser.add_argument("--embed-model-path", type=Path, default=None, help="Optional query embedding model path. Defaults to manifest model_path.")
    retrieve_parser.add_argument("--device", type=str, default=DEFAULT_DEVICE, help="Embedding device.")
    retrieve_parser.add_argument("--query", type=str, required=True, help="Natural-language query.")
    retrieve_parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve.")

    ask_parser = subparsers.add_parser("ask", help="Run RAG QA over the built manual index.")
    ask_parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR, help="Directory containing the built vector index.")
    ask_parser.add_argument("--embed-model-path", type=Path, default=None, help="Optional query embedding model path. Defaults to manifest model_path.")
    ask_parser.add_argument("--device", type=str, default=DEFAULT_DEVICE, help="Embedding device.")
    ask_parser.add_argument("--query", type=str, required=True, help="Natural-language question.")
    ask_parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve.")
    ask_parser.add_argument("--provider", type=str, default=DEFAULT_PROVIDER, choices=["deepseek", "glm", "openai", "minimax"], help="OpenAI-compatible provider.")
    ask_parser.add_argument("--model", type=str, default=None, help="Chat model name. Defaults depend on --provider.")
    ask_parser.add_argument("--deepseek-thinking", type=str, default="disabled", choices=["disabled", "enabled"], help="DeepSeek V4 thinking mode toggle.")
    ask_parser.add_argument("--api-key", type=str, default=None, help="Override API key.")
    ask_parser.add_argument("--base-url", type=str, default=None, help="Override base URL.")
    ask_parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")

    predict_parser = subparsers.add_parser("predict-paths", help="Use retrieved manual chunks to predict SWAT file-parameter tuples.")
    predict_parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR, help="Directory containing the built vector index.")
    predict_parser.add_argument("--embed-model-path", type=Path, default=None, help="Optional query embedding model path. Defaults to manifest model_path.")
    predict_parser.add_argument("--device", type=str, default=DEFAULT_DEVICE, help="Embedding device.")
    predict_parser.add_argument("--query", type=str, required=True, help="Natural-language query.")
    predict_parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve.")
    predict_parser.add_argument("--max-tuples", type=int, default=20, help="Maximum number of returned file-parameter tuples.")
    predict_parser.add_argument("--provider", type=str, default=DEFAULT_PROVIDER, choices=["deepseek", "glm", "openai", "minimax"], help="OpenAI-compatible provider.")
    predict_parser.add_argument("--model", type=str, default=None, help="Chat model name. Defaults depend on --provider.")
    predict_parser.add_argument("--deepseek-thinking", type=str, default="disabled", choices=["disabled", "enabled"], help="DeepSeek V4 thinking mode toggle.")
    predict_parser.add_argument("--api-key", type=str, default=None, help="Override API key.")
    predict_parser.add_argument("--base-url", type=str, default=None, help="Override base URL.")
    predict_parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")

    eval_parser = subparsers.add_parser("evaluate", help="Evaluate RAG retrieval and optional QA over a dataset.")
    eval_parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR, help="Directory containing the built vector index.")
    eval_parser.add_argument("--embed-model-path", type=Path, default=None, help="Optional query embedding model path. Defaults to manifest model_path.")
    eval_parser.add_argument("--device", type=str, default=DEFAULT_DEVICE, help="Embedding device.")
    eval_parser.add_argument("--dataset-path", type=Path, required=True, help="Dataset JSON path.")
    eval_parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve.")
    eval_parser.add_argument("--retrieval-only", action="store_true", help="Only evaluate retrieval coverage. Do not call the chat model.")
    eval_parser.add_argument("--provider", type=str, default=DEFAULT_PROVIDER, choices=["deepseek", "glm", "openai", "minimax"], help="OpenAI-compatible provider.")
    eval_parser.add_argument("--model", type=str, default=None, help="Chat model name. Defaults depend on --provider.")
    eval_parser.add_argument("--deepseek-thinking", type=str, default="disabled", choices=["disabled", "enabled"], help="DeepSeek V4 thinking mode toggle.")
    eval_parser.add_argument("--api-key", type=str, default=None, help="Override API key.")
    eval_parser.add_argument("--base-url", type=str, default=None, help="Override base URL.")
    eval_parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    eval_parser.add_argument("--parallel-workers", type=int, default=1, help="Number of parallel requests during evaluation.")
    eval_parser.add_argument("--limit", type=int, default=None, help="Optional dataset sample limit.")
    eval_parser.add_argument("--report-output", type=Path, default=None, help="Write evaluation report JSON to this path.")
    eval_parser.add_argument("--predictions-output", type=Path, default=None, help="Write per-sample evaluation rows JSONL to this path.")
    eval_parser.add_argument("--no-progress", action="store_true", help="Disable progress display during evaluation.")

    task_eval_parser = subparsers.add_parser("evaluate-task", help="Evaluate RAG tuple prediction with strict tuple-level metrics.")
    task_eval_parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR, help="Directory containing the built vector index.")
    task_eval_parser.add_argument("--embed-model-path", type=Path, default=None, help="Optional query embedding model path. Defaults to manifest model_path.")
    task_eval_parser.add_argument("--device", type=str, default=DEFAULT_DEVICE, help="Embedding device.")
    task_eval_parser.add_argument("--dataset-path", type=Path, required=True, help="Dataset JSON path.")
    task_eval_parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve.")
    task_eval_parser.add_argument("--max-tuples", type=int, default=20, help="Maximum number of returned file-parameter tuples.")
    task_eval_parser.add_argument("--provider", type=str, default=DEFAULT_PROVIDER, choices=["deepseek", "glm", "openai", "minimax"], help="OpenAI-compatible provider.")
    task_eval_parser.add_argument("--model", type=str, default=None, help="Chat model name. Defaults depend on --provider.")
    task_eval_parser.add_argument("--deepseek-thinking", type=str, default="disabled", choices=["disabled", "enabled"], help="DeepSeek V4 thinking mode toggle.")
    task_eval_parser.add_argument("--api-key", type=str, default=None, help="Override API key.")
    task_eval_parser.add_argument("--base-url", type=str, default=None, help="Override base URL.")
    task_eval_parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    task_eval_parser.add_argument("--parallel-workers", type=int, default=1, help="Number of parallel requests during evaluation.")
    task_eval_parser.add_argument("--limit", type=int, default=None, help="Optional dataset sample limit.")
    task_eval_parser.add_argument("--report-output", type=Path, default=None, help="Write evaluation report JSON to this path.")
    task_eval_parser.add_argument("--predictions-output", type=Path, default=None, help="Write per-sample evaluation rows JSONL to this path.")
    task_eval_parser.add_argument("--no-progress", action="store_true", help="Disable progress display during evaluation.")

    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="%(asctime)s [%(levelname)s] %(message)s")

    if args.command == "build-index":
        index = build_rag_index(
            document_path=args.document_path,
            output_dir=args.output_dir,
            model_path=args.embed_model_path,
            device=args.device,
            batch_size=args.batch_size,
            max_chars=args.max_chars,
            overlap_chars=args.overlap_chars,
        )
        print(json.dumps(index.manifest, ensure_ascii=False, indent=2))
        return

    retriever = RAGRetriever(
        index_dir=args.index_dir,
        model_path=args.embed_model_path,
        device=args.device,
    )
    model = resolve_default_model(getattr(args, "provider", DEFAULT_PROVIDER), getattr(args, "model", None))
    extra_body = build_chat_completion_extra_body(
        getattr(args, "provider", DEFAULT_PROVIDER),
        getattr(args, "deepseek_thinking", "disabled"),
    )

    if args.command == "retrieve":
        hits = retriever.retrieve(args.query, top_k=args.top_k)
        print(json.dumps({"query": args.query, "hits": [hit.as_dict() for hit in hits]}, ensure_ascii=False, indent=2))
        return

    if args.command == "ask":
        client = create_chat_client(args.provider, args.api_key, args.base_url)
        engine = RAGQAEngine(
            retriever=retriever,
            client=client,
            model=model,
            temperature=args.temperature,
            extra_body=extra_body,
        )
        answer = engine.answer(args.query, top_k=args.top_k)
        print(json.dumps(answer.as_dict(), ensure_ascii=False, indent=2))
        return

    if args.command == "predict-paths":
        client = create_chat_client(args.provider, args.api_key, args.base_url)
        engine = RAGQAEngine(
            retriever=retriever,
            client=client,
            model=model,
            temperature=args.temperature,
            extra_body=extra_body,
        )
        prediction = engine.predict_paths(args.query, top_k=args.top_k, max_tuples=args.max_tuples)
        print(json.dumps(prediction.as_dict(), ensure_ascii=False, indent=2))
        return

    if args.command == "evaluate":
        samples = load_rag_eval_dataset(args.dataset_path)
        if args.limit is not None:
            samples = samples[: args.limit]

        client_factory = None
        qa_engine = None
        if not args.retrieval_only:
            client_factory = lambda: create_chat_client(args.provider, args.api_key, args.base_url)
            if args.parallel_workers == 1:
                qa_engine = RAGQAEngine(
                    retriever=retriever,
                    client=client_factory(),
                    model=model,
                    temperature=args.temperature,
                    extra_body=extra_body,
                )

        report, rows = evaluate_rag_dataset(
            retriever=retriever,
            samples=samples,
            top_k=args.top_k,
            qa_engine=qa_engine,
            show_progress=not args.no_progress,
            parallel_workers=args.parallel_workers,
            client_factory=client_factory,
            model=None if args.retrieval_only else model,
            extra_body=extra_body,
            temperature=args.temperature,
        )
        report["dataset_path"] = str(args.dataset_path)
        print(json.dumps(report, ensure_ascii=False, indent=2))

        if args.report_output is not None:
            args.report_output.parent.mkdir(parents=True, exist_ok=True)
            args.report_output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            logging.getLogger(__name__).info("Wrote RAG evaluation report to %s", args.report_output)

        if args.predictions_output is not None:
            args.predictions_output.parent.mkdir(parents=True, exist_ok=True)
            with args.predictions_output.open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            logging.getLogger(__name__).info("Wrote RAG evaluation rows to %s", args.predictions_output)
        return

    if args.command == "evaluate-task":
        samples = load_rag_eval_dataset(args.dataset_path)
        if args.limit is not None:
            samples = samples[: args.limit]

        client = create_chat_client(args.provider, args.api_key, args.base_url)
        engine = RAGQAEngine(
            retriever=retriever,
            client=client,
            model=model,
            temperature=args.temperature,
            extra_body=extra_body,
        )
        report, rows = evaluate_rag_task_dataset(
            qa_engine=engine,
            samples=samples,
            top_k=args.top_k,
            max_tuples=args.max_tuples,
            show_progress=not args.no_progress,
            parallel_workers=args.parallel_workers,
            extra_body=extra_body,
        )
        report["dataset_path"] = str(args.dataset_path)
        print(json.dumps(report, ensure_ascii=False, indent=2))

        if args.report_output is not None:
            args.report_output.parent.mkdir(parents=True, exist_ok=True)
            args.report_output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            logging.getLogger(__name__).info("Wrote RAG task evaluation report to %s", args.report_output)

        if args.predictions_output is not None:
            args.predictions_output.parent.mkdir(parents=True, exist_ok=True)
            with args.predictions_output.open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            logging.getLogger(__name__).info("Wrote RAG task evaluation rows to %s", args.predictions_output)
        return

    parser.error(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
