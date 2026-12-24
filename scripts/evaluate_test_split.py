"""Complete comparison on the test questions (and on all questions), with paired-bootstrap 95% intervals.
OCR: valid graph edge that is absent from the candidate set (invalid pairs are NOT counted).
Writes output/experiment/revision/eval/test_split.json"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import run_revision as rr
from swat_qa.retrieval import SWATQAPredictor
V = SWATQAPredictor(kg_path=rr.KG, retrieval_backend="sparse").views
k2 = lambda x: rr.key_of(V, x["file"], x["parameter"])[:2]
S = json.loads(Path(os.environ.get("EVAL_GOLD", str(rr.DATASET))).read_text(encoding="utf-8")); Q = [s["query_id"] for s in S]; GOLD = {s["query_id"]: {k2(x) for x in s["ground_truth_paths"]} for s in S}; SPL = np.array([s["split"] for s in S])
RUNS = Path(os.environ.get("EVAL_RUNS", "output/experiment/revision")) / "runs"; TR = RUNS.parent / "table_runs"; M = ["deepseek-v4-flash", "qwen3.6-35b", "qwen3.8-27b-w8a8"]; METH = ["llm_only", "text_rag", "flat", "router", "mantable", "kgrows", "flatn"]; CAND = METH[2:]
def load(meth, m):
    out = []
    for p in sorted(TR.glob(f"entity__{m}__{meth}-*__r[123].jsonl") if meth in ("mantable", "kgrows") else RUNS.glob(f"{meth}__{m}__*__r[123].jsonl")):
        if "permissive" in p.name: continue
        rows = {}
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            if r["query_id"] not in rows or not r.get("error"): rows[r["query_id"]] = r
        miss = [q for q in Q if q not in rows]; assert len(miss) <= 1, (p, miss); a = np.zeros((len(Q), 9))
        if miss: print("counted as empty answer:", p.name, miss); rows.update({q: {} for q in miss})
        for i, q in enumerate(Q):
            r = rows[q]; g = GOLD[q]; pr = {k2(x) for x in r.get("predicted_paths") or []}; c = {k2(x) for x in r.get("candidates") or []} if meth in CAND else None
            inv = {k for k in pr if k not in V.parameters}
            a[i] = [len(g & pr), len(pr), len(g), g == pr, len(inv), len({k for k in pr - inv if k not in c}) if c is not None else 0, len({f for f, _ in g} & {f for f, _ in pr}), len({f for f, _ in g}), bool(inv)]
        out.append(a)
    assert len(out) == 3, (meth, m, len(out)); return np.stack(out)
def met(a):
    s = a.reshape(-1, 9).sum(0); n = a.reshape(-1, 9).shape[0]; P, R = s[0]/max(s[1], 1), s[0]/s[2]
    return np.array([P, R, 2*P*R/(P+R) if P+R else 0, s[3]/n, s[6]/s[7], s[4]/max(s[1], 1), s[8]/n, s[5]/max(s[1], 1)])
N = ["P", "R", "F1", "EM", "FileRecall", "SHR", "SampleSHR", "OCR"]; res = {}; D = {(x, m): load(x, m) for x in METH for m in M}
for name, sel in (("test", np.where(SPL == "test")[0]), ("all", np.arange(len(Q)))):
    B = np.random.default_rng(20261223).integers(0, len(sel), size=(2000, len(sel))); res[name] = {}; print("\n==", name, len(sel)); bs = {}
    for m in M:
        for x in METH:
            a = D[(x, m)][:, sel]; bs[(x, m)] = np.array([met(a[:, ix]) for ix in B]); pt = met(a); lo, hi = np.percentile(bs[(x, m)], [2.5, 97.5], 0)
            res[name][f"{x}|{m}"] = {k: [round(float(v), 4), round(float(l), 4), round(float(h), 4)] for k, v, l, h in zip(N, pt, lo, hi)}
            print(f"{m:18s}{x:9s}", "  ".join(f"{k} {v:.4f}[{l:.3f},{h:.3f}]" for k, v, l, h in zip(N, pt, lo, hi)))
        for x, y in (("flat", "text_rag"), ("router", "text_rag"), ("router", "flat")):
            d = bs[(x, m)] - bs[(y, m)]; pt = met(D[(x, m)][:, sel]) - met(D[(y, m)][:, sel]); lo, hi = np.percentile(d, [2.5, 97.5], 0)
            res[name][f"{x}-{y}|{m}"] = {k: [round(float(v), 4), round(float(l), 4), round(float(h), 4)] for k, v, l, h in zip(N, pt, lo, hi)}
            print(f"   {x}-{y}:", "  ".join(f"{k} {v:+.4f}[{l:+.3f},{h:+.3f}]{'*' if l > 0 or h < 0 else ''}" for k, v, l, h in list(zip(N, pt, lo, hi))[:6]))
(Path(os.environ.get("EVAL_OUT", "output/experiment/revision/eval")) / "test_split.json").write_text(json.dumps(res, indent=1))
