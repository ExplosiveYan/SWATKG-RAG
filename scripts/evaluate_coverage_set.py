"""Supplementary coverage set (60 questions, 20 per level), reported separately from the 337 test questions.
Checks completeness of the records, then micro P/R/F1, EM, SHR, OCR with 95% bootstrap intervals and paired differences. Output: coverage/coverage_results.json"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import run_revision as rr
from swat_qa.retrieval import SWATQAPredictor
V = SWATQAPredictor(kg_path=rr.KG, retrieval_backend="sparse").views; k2 = lambda x: rr.key_of(V, x["file"], x["parameter"])[:2]
S = json.loads(Path("dataset/revision/swat_qa_coverage_v1.json").read_text()); Q = [s["query_id"] for s in S]; TX = {s["query_id"]: s["nl_query"] for s in S}; G = [{k2(x) for x in s["ground_truth_paths"]} for s in S]; D = np.array([s["difficulty"] for s in S])
assert all(k in V.parameters for g in G for k in g)
R = Path("output/experiment/revision/coverage"); MODELS = ("deepseek-v4-flash", "qwen3.6-35b", "qwen3.8-27b-w8a8"); METH = ("llm_only", "text_rag", "mantable", "kgrows", "flat", "hier", "gated", "flatn", "router"); bad = []
def arr(x, m):
    fs = sorted((R / "table_runs").glob(f"entity__{m}__{x}-*.jsonl")) if x in ("mantable", "kgrows") else sorted((R / "runs").glob(f"{x}__{m}__*.jsonl")); A = []
    if len(fs) != 3: bad.append((x, m, "files", len(fs)))
    for p in fs:
        rows = {}
        for l in p.open(): r = json.loads(l); rows[r["query_id"]] = r
        if set(rows) != set(Q): bad.append((p.name, "ids", len(rows)))
        for q, r in rows.items():
            if r.get("error"): bad.append((p.name, q, str(r["error"])[:60]))
            if r.get("query") not in (None, TX.get(q)): bad.append((p.name, q, "old wording"))
        a = np.zeros((len(Q), 7))
        for i, q in enumerate(Q):
            r = rows.get(q) or {}; P = {k2(y) for y in r.get("predicted_paths") or []}; C = {k2(y) for y in r.get("candidates") or []}
            a[i] = [len(P & G[i]), len(P), len(G[i]), P == G[i], sum(k not in V.parameters for k in P), sum(k in V.parameters and k not in C for k in P) if x not in ("llm_only", "text_rag") else 0, len(C & G[i])]
        A.append(a)
    return np.stack(A)
def met(a): s = a.sum((0, 1)); return dict(F1=2*s[0]/(s[1]+s[2]), P=s[0]/max(s[1], 1), R=s[0]/s[2], EM=s[3]/(a.shape[0]*a.shape[1]), SHR=s[4]/max(s[1], 1), OCR=s[5]/max(s[1], 1), Cand=s[6]/s[2])
rng = np.random.default_rng(20261223); ix = rng.integers(0, len(Q), size=(2000, len(Q))); ci = lambda v: [round(float(z), 4) for z in np.percentile(v, [2.5, 97.5])]; out = {"metrics": {}, "paired_F1": {}}
for m in MODELS:
    A = {x: arr(x, m) for x in METH}; BS = {x: [met(a[:, j]) for j in ix] for x, a in A.items()}
    for x, a in A.items():
        e = met(a); out["metrics"][f"{x}|{m}"] = {k: [round(float(v), 4)] + ci([b[k] for b in BS[x]]) for k, v in e.items()} | {"by_level": {d: {k: round(float(v), 4) for k, v in met(a[:, D == d]).items()} for d in ("Easy", "Medium", "Hard")}}
        o = out["metrics"][f"{x}|{m}"]; print(f"{m[:9]:10s}{x:9s} F1 {o['F1']} EM {o['EM']} SHR {[round(100*v,1) for v in o['SHR']]} OCR {100*o['OCR'][0]:.2f} P {o['P'][0]:.3f} R {o['R'][0]:.3f} cand {o['Cand'][0]:.3f} | F1 E/M/H", *(f"{o['by_level'][d]['F1']:.3f}" for d in ("Easy", "Medium", "Hard")), "EM", *(f"{o['by_level'][d]['EM']:.2f}" for d in ("Easy", "Medium", "Hard")))
    for a, b in (("flat", "text_rag"), ("mantable", "text_rag"), ("flat", "mantable"), ("flat", "kgrows"), ("router", "flat"), ("router", "flatn"), ("router", "mantable")):
        for k in ("F1", "EM"):
            d = [u[k] - w[k] for u, w in zip(BS[a], BS[b])]; v = [round(float(met(A[a])[k] - met(A[b])[k]), 4)] + ci(d); out["paired_F1" if k == "F1" else "paired_EM"] = out.get("paired_F1" if k == "F1" else "paired_EM", {}) | {f"{m}|{a}-{b}": v}
        print("   ", a, "-", b, "F1", out["paired_F1"][f"{m}|{a}-{b}"], "EM", v)
print("PROBLEMS", len(bad), bad[:10]); (R / "coverage_results.json").write_text(json.dumps(out, indent=1))
