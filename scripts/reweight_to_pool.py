"""How would the results look if the test questions had the difficulty mix of the 2,545-question pool?
Counts of every question are weighted by (pool share of its level) / (test share of its level)."""
import json, os, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import run_revision as rr
from swat_qa.retrieval import SWATQAPredictor
V = SWATQAPredictor(kg_path=rr.KG, retrieval_backend="sparse").views; k2 = lambda x: rr.key_of(V, x["file"], x["parameter"])[:2]
S = [s for s in json.loads(Path(os.environ.get("EVAL_GOLD", str(rr.DATASET))).read_text()) if s["split"] == "test"]; D = {s["query_id"]: s["difficulty"] for s in S}; G = {s["query_id"]: {k2(x) for x in s["ground_truth_paths"]} for s in S}
pool = Counter(s["difficulty"] for s in json.load(open("dataset/swat_qa_dataset_backup.json"))); t = Counter(D.values()); W = {d: (pool[d] / sum(pool.values())) / (t[d] / len(S)) for d in t}
print("test mix", dict(t), "weights", {k: round(v, 2) for k, v in W.items()}); out = {}
for x in ("llm_only", "text_rag", "flat", "router", "mantable", "kgrows"):
    for m in ("deepseek-v4-flash", "qwen3.6-35b", "qwen3.8-27b-w8a8"):
        a = np.zeros(6)
        R0 = Path(os.environ.get("EVAL_RUNS", "output/experiment/revision"))
        for p in (R0 / "table_runs").glob(f"entity__{m}__{x}-*__r[123].jsonl") if x in ("mantable", "kgrows") else (R0 / "runs").glob(f"{x}__{m}__*__r[123].jsonl"):
            if "permissive" in p.name: continue
            for l in p.open():
                r = json.loads(l); q = r["query_id"]
                if q not in D: continue
                P = {k2(y) for y in r.get("predicted_paths") or []}; w = W[D[q]]; a += w * np.array([len(G[q] & P), len(P), len(G[q]), G[q] == P, sum(k not in V.parameters for k in P), 1])
        out[f"{x}|{m}"] = {"F1": round(2 * a[0] / (a[1] + a[2]), 4), "EM": round(a[3] / a[5], 4), "SHR": round(a[4] / a[1], 4)}; print(x, m, out[f"{x}|{m}"])
(Path(os.environ.get("EVAL_OUT", "output/experiment/revision/eval")) / "reweighted_to_pool.json").write_text(json.dumps(out, indent=1))
