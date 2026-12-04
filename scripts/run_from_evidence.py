"""Run the strict candidate-only selection prompt on precomputed candidate evidence
(dataset/revision/ablation/<label>.json). No embedding model is needed on the LLM host."""
from __future__ import annotations
import argparse, concurrent.futures as cf, json, sys, threading, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_revision as rr
from swat_qa.group_client import GroupChatClient, _load_dotenv
from swat_qa.retrieval import SWATQAPredictor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--first-run", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--evidence-dir", type=Path, default=Path("dataset/revision/ablation"))
    ap.add_argument("--out", type=Path, default=Path("output/experiment/revision/ablation_runs"))
    args = ap.parse_args(); _load_dotenv()
    samples = json.loads(rr.DATASET.read_text(encoding="utf-8"))
    if args.limit: samples = samples[: args.limit]
    V = SWATQAPredictor(kg_path=rr.KG, retrieval_backend="sparse").views
    args.out.mkdir(parents=True, exist_ok=True); local = threading.local()

    def client():
        if not hasattr(local, "c"): local.c = GroupChatClient()
        return local.c

    for label in [x.strip() for x in args.labels.split(",") if x.strip()]:
        evidence = json.loads((args.evidence_dir / f"{label}.json").read_text(encoding="utf-8"))
        for model in [m.strip() for m in args.models.split(",") if m.strip()]:
            for run in range(args.first_run, args.first_run + args.runs):
                path = args.out / f"entity__{rr.slug(model)}__{label}-strict__r{run}.jsonl"; done = {}
                if path.exists():
                    for line in path.open(encoding="utf-8"):
                        try: r = json.loads(line)
                        except Exception: continue
                        if not r.get("error"): done[r["query_id"]] = r
                todo = [s for s in samples if s["query_id"] not in done]
                print(f"[{time.strftime('%H:%M:%S')}] {path.name}: {len(done)} done, {len(todo)} to run", flush=True)
                if todo:
                    with path.open("w", encoding="utf-8") as fh:
                        for r in done.values(): fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                        with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
                            for row in pool.map(lambda s: rr.run_one(client(), V, model, "flat", "strict", s, evidence[s["query_id"]], 0.0), todo):
                                row["ablation"] = label
                                fh.write(json.dumps(row, ensure_ascii=False) + "\n"); fh.flush()
                                if not row.get("error"): done[row["query_id"]] = row
                rows = list(done.values())
                print(f"    -> {rr.quick_metrics(V, rows)} errors={len(samples) - len(rows)}", flush=True)
    print("EVIDENCE_RUNS_DONE", flush=True)


if __name__ == "__main__":
    main()
