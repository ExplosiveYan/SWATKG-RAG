"""Unified, resumable runner for the revision experiments.

One JSONL per (method, model, config tag, run). Each row is a complete trace:
question -> gold -> retrieved evidence -> prompt size -> raw model output -> normalised pairs.

Methods
  llm_only   no external knowledge
  text_rag   dense retrieval over manual chunks
  flat       Flat Entity-RAG: global top-N (N = Kf*Kp) file-parameter entities
  hier       SWATKG-RAG: file-first hierarchical retrieval (Kf files x Kp params)

Example
  python scripts/run_revision.py --methods llm_only,text_rag,flat,hier \
      --models deepseek-v4-flash,qwen3.6-35b --runs 3 --workers 4
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.config import RAG_TASK_SYSTEM_PROMPT  # noqa: E402
from rag.qa import build_context_from_hits  # noqa: E402
from swat_qa.config import LLM_ONLY_SYSTEM_PROMPT, LLM_STRICT_SYSTEM_PROMPT, LLM_SYSTEM_PROMPT  # noqa: E402
from swat_qa.group_client import NO_THINKING_FLAGS, GroupChatClient, _load_dotenv  # noqa: E402
from swat_qa.retrieval import SWATQAPredictor  # noqa: E402
from swat_qa.text import normalize_param_code, parse_llm_json, safe_text  # noqa: E402

KG = Path("dataset/revision/swat_kg_v2.json")
KG_INDEX = Path("dataset/revision/kg_index")
DATASET = Path("dataset/revision/swat_qa_golden_v2.json")
RAG_INDEX = Path("rag/index/manual_qwen3_0.6b")
MAX_TUPLES = 20


def embed_model_path() -> Path:
    return Path(os.environ.get("SWAT_EMBED_MODEL_PATH", "models/Qwen3-Embedding-0.6B"))


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", text).strip("-")


def key_of(views, f: str, p: str):
    t = views.canonicalize_tuple(f, p)
    return t.file, normalize_param_code(t.parameter), t.parameter


def build_evidence(args, predictor: SWATQAPredictor, samples: List[Dict[str, Any]], method: str, cache_path: Path):
    """Retrieval is deterministic: compute once per configuration and reuse for all models/runs."""
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(cached) == len(samples):
            return cached
    evidence: Dict[str, Any] = {}
    if method == "llm_only":
        for s in samples:
            evidence[s["query_id"]] = {"context": "", "candidates": [], "file_scores": []}
    elif method == "text_rag":
        from rag.retriever import RAGRetriever

        retriever = RAGRetriever(index_dir=RAG_INDEX, model_path=embed_model_path(), device=args.device)
        for s in samples:
            hits = retriever.retrieve(s["nl_query"], top_k=args.text_top_k)
            evidence[s["query_id"]] = {
                "context": build_context_from_hits(hits),
                "chunks": [{"chunk_id": h.chunk.chunk_id, "score": round(float(h.score), 6),
                            "lines": [h.chunk.start_line, h.chunk.end_line]} for h in hits],
                "candidates": [], "file_scores": [],
            }
    else:
        strategy = "flat" if method == "flat" else "hierarchical"
        for s in samples:
            r = predictor.retrieve(query=s["nl_query"], top_k_files=args.kf, top_k_params_per_file=args.kp,
                                   retrieval_strategy=strategy)
            evidence[s["query_id"]] = {
                "context": predictor._build_llm_context(r),
                "candidates": [{"file": c.file, "parameter": c.parameter, "score": round(float(c.score), 6)} for c in r.candidates],
                "file_scores": [{"file": f, "score": round(float(sc), 6)} for f, sc in r.file_scores],
            }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(evidence, ensure_ascii=False), encoding="utf-8")
    return evidence


def build_messages(method: str, prompt_mode: str, query: str, context: str):
    if method == "llm_only":
        return [{"role": "system", "content": LLM_ONLY_SYSTEM_PROMPT},
                {"role": "user", "content": f"用户问题：{query}\n\n请不要使用任何外部候选实体或知识库，只基于你对 SWAT 的知识输出一个合法 JSON 对象。"}]
    if method == "text_rag":
        return [{"role": "system", "content": RAG_TASK_SYSTEM_PROMPT},
                {"role": "user", "content": f"用户问题：{query}\n\n以下是从 SWAT 输入输出手册中检索到的片段：\n{context}\n\n请仅根据这些片段输出一个合法 JSON 对象。"}]
    system = LLM_STRICT_SYSTEM_PROMPT if prompt_mode == "strict" else LLM_SYSTEM_PROMPT
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"用户问题：{query}\n\n候选 SWAT 实体如下（JSON）：\n{context}\n\n请按照系统提示，只输出一个合法的JSON 对象。"}]


def run_one(client, views, model: str, method: str, prompt_mode: str, sample: Dict[str, Any], ev: Dict[str, Any], temperature: float):
    messages = build_messages(method, prompt_mode, sample["nl_query"], ev.get("context", ""))
    row: Dict[str, Any] = {
        "query_id": sample["query_id"], "difficulty": sample["difficulty"], "split": sample.get("split"),
        "query": sample["nl_query"], "gold_paths": sample["ground_truth_paths"],
        "method": method, "model": model, "prompt_mode": prompt_mode if method in ("flat", "hier") else None,
        "candidates": ev.get("candidates", []), "file_scores": ev.get("file_scores", []), "chunks": ev.get("chunks"),
        "prompt_chars": sum(len(m["content"]) for m in messages), "context_chars": len(ev.get("context", "")),
        "raw_output": None, "raw_pairs": [], "predicted_paths": [], "usage": None, "latency": None, "attempts": 0, "error": None,
    }
    payload = None
    for attempt in range(1, 4):
        row["attempts"] = attempt
        try:
            resp = client.chat.completions.create(model=model, messages=messages, temperature=temperature, extra_body=NO_THINKING_FLAGS)
            row["raw_output"] = resp.choices[0].message.content
            row["usage"] = resp.usage
            row["latency"] = round(resp.latency, 3)
            payload = parse_llm_json(row["raw_output"])
            row["error"] = None
            break
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    if payload is not None:
        seen = set()
        for item in payload.get("predicted_paths", []) or []:
            if not isinstance(item, dict):
                continue
            f, p = safe_text(item.get("file")), safe_text(item.get("parameter"))
            if not f or not p:
                continue
            row["raw_pairs"].append({"file": f, "parameter": p})
            cf_, cp_norm, cp = key_of(views, f, p)
            if (cf_, cp_norm) in seen:
                continue
            seen.add((cf_, cp_norm))
            row["predicted_paths"].append({"file": cf_, "parameter": cp})
        row["predicted_paths"] = row["predicted_paths"][:MAX_TUPLES]
        row["query_intent"] = safe_text(payload.get("query_intent"))
    return row


def quick_metrics(views, rows):
    tp = pr = gd = 0
    for r in rows:
        g = {key_of(views, x["file"], x["parameter"])[:2] for x in r["gold_paths"]}
        p = {key_of(views, x["file"], x["parameter"])[:2] for x in r["predicted_paths"]}
        tp += len(g & p); pr += len(p); gd += len(g)
    P = tp / pr if pr else 0.0; R = tp / gd if gd else 0.0
    return {"P": round(P, 4), "R": round(R, 4), "F1": round(2 * P * R / (P + R), 4) if P + R else 0.0, "pred": pr}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="llm_only,text_rag,flat,hier")
    ap.add_argument("--models", required=True)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--first-run", type=int, default=1)
    ap.add_argument("--kf", type=int, default=10)
    ap.add_argument("--kp", type=int, default=5)
    ap.add_argument("--text-top-k", type=int, default=15)
    ap.add_argument("--prompt-mode", default="strict", choices=["strict", "permissive"])
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--kg", type=Path, default=KG)
    ap.add_argument("--kg-index", type=Path, default=KG_INDEX)
    ap.add_argument("--out", type=Path, default=Path("output/experiment/revision/runs"))
    ap.add_argument("--tag", default="", help="extra label for ablation variants")
    args = ap.parse_args()
    _load_dotenv()

    samples = json.loads(args.dataset.read_text(encoding="utf-8"))
    if args.limit:
        samples = samples[: args.limit]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    predictor = SWATQAPredictor(kg_path=args.kg, index_dir=args.kg_index, embed_model_path=embed_model_path(), retrieval_backend="dense")
    if any(m in ("flat", "hier") for m in methods):
        if not predictor._ensure_dense_encoder():  # never fall back to sparse silently
            raise SystemExit("Dense encoder/index unavailable: refusing to run KG retrieval in sparse-only mode.")
    views = predictor.views
    args.out.mkdir(parents=True, exist_ok=True)
    local = threading.local()

    def client():
        if not hasattr(local, "c"):
            local.c = GroupChatClient()
        return local.c

    for method in methods:
        if method in ("flat", "hier"):
            cfg = f"kf{args.kf}kp{args.kp}-{args.prompt_mode}"
        elif method == "text_rag":
            cfg = f"top{args.text_top_k}"
        else:
            cfg = "none"
        if args.tag:
            cfg += f"-{args.tag}"
        n_tag = f"n{len(samples)}"
        ev_cfg = cfg.replace("-strict", "").replace("-permissive", "")
        evidence = build_evidence(args, predictor, samples, method, args.out / "evidence" / f"{method}__{ev_cfg}__{n_tag}.json")
        for model in models:
            for run in range(args.first_run, args.first_run + args.runs):
                path = args.out / f"{method}__{slug(model)}__{cfg}__r{run}.jsonl"
                done: Dict[str, Dict[str, Any]] = {}
                if path.exists():
                    for line in path.open(encoding="utf-8"):
                        try:
                            r = json.loads(line)
                        except Exception:
                            continue
                        if not r.get("error"):
                            done[r["query_id"]] = r
                todo = [s for s in samples if s["query_id"] not in done]
                print(f"[{time.strftime('%H:%M:%S')}] {path.name}: {len(done)} done, {len(todo)} to run", flush=True)
                if todo:
                    with path.open("w", encoding="utf-8") as fh:  # rewrite clean rows, then append new ones
                        for r in done.values():
                            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                        lock = threading.Lock()

                        def work(s):
                            return run_one(client(), views, model, method, args.prompt_mode, s, evidence[s["query_id"]], args.temperature)

                        with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
                            for i, row in enumerate(pool.map(work, todo), 1):
                                with lock:
                                    fh.write(json.dumps(row, ensure_ascii=False) + "\n"); fh.flush()
                                if not row.get("error"):
                                    done[row["query_id"]] = row
                                if i % 50 == 0:
                                    print(f"    {i}/{len(todo)}", flush=True)
                rows = list(done.values())
                errors = len(samples) - len(rows)
                print(f"    -> {quick_metrics(views, rows)} errors={errors}", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
