"""Compare flat / hier / gated / router on run 1: metrics, per-difficulty, dev/test, paired bootstrap, cost."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_revision as rr
from swat_qa.retrieval import SWATQAPredictor

RUNS = Path("output/experiment/revision/runs")
MODELS = ["deepseek-v4-flash", "qwen3.6-35b", "qwen3.8-27b-w8a8"]
FILES = {"flat": "flat__{m}__kf10kp5-strict__r1", "hier": "hier__{m}__kf10kp5-strict__r1",
         "gated": "gated__{m}__kf10n50-strict__r1", "router": "router__{m}__n50-strict__r1"}
V = SWATQAPredictor(kg_path=rr.KG, retrieval_backend="sparse").views
k2 = lambda x: rr.key_of(V, x["file"], x["parameter"])[:2]

def load(method, m):
    rows = {}
    for line in (RUNS / (FILES[method].format(m=rr.slug(m)) + ".jsonl")).open(encoding="utf-8"):
        r = json.loads(line)
        if not r.get("error"): rows[r["query_id"]] = r
    return rows

def per_q(rows, qids):
    out = []
    for q in qids:
        r = rows[q]; g = {k2(x) for x in r["gold_paths"]}; p = {k2(x) for x in r["predicted_paths"]}
        c = {k2(x) for x in r["candidates"]}
        gf = {a for a, _ in g}; pf = {a for a, _ in p}
        u = r.get("usage") or {}; ru = r.get("router_usage") or {}
        out.append((len(g & p), len(p), len(g), int(g == p), int(bool(gf & pf)), len(g & c), len(c), len(p - c),
                    (u.get("total_tokens") or 0) + (ru.get("total_tokens") or 0), len({a for a, _ in c}),
                    (r.get("latency") or 0) + (r.get("router_latency") or 0)))
    return np.array(out, dtype=float)

def f1(a):
    tp, pr, gd = a[:, 0].sum(), a[:, 1].sum(), a[:, 2].sum()
    P, R = tp / max(pr, 1), tp / max(gd, 1)
    return P, R, (2 * P * R / (P + R) if P + R else 0.0)

res = {}
rng = np.random.default_rng(20261203)
for m in MODELS:
    data = {k: load(k, m) for k in FILES}
    qids = sorted(set.intersection(*[set(d) for d in data.values()]))
    meta = data["flat"]
    A = {k: per_q(d, qids) for k, d in data.items()}
    print(f"\n=== {m}  (n={len(qids)})")
    print(f"{'method':8s} {'P':>6s} {'R':>6s} {'F1':>6s} {'EM':>6s} {'FileHit':>7s} {'CandR':>6s} {'#cand':>6s} {'#files':>6s} {'OutCand%':>8s} {'tok/q':>7s} {'lat':>5s}")
    res[m] = {}
    for k, a in A.items():
        P, R, F = f1(a)
        d = dict(P=P, R=R, F1=F, EM=a[:, 3].mean(), file_hit=a[:, 4].mean(), cand_recall=a[:, 5].sum() / a[:, 2].sum(),
                 n_cand=a[:, 6].mean(), n_files=a[:, 9].mean(), out_cand=a[:, 7].sum() / max(a[:, 1].sum(), 1), tokens=a[:, 8].mean(), latency=a[:, 10].mean())
        res[m][k] = {x: round(float(y), 4) for x, y in d.items()}
        print(f"{k:8s} {P:6.4f} {R:6.4f} {F:6.4f} {d['EM']:6.4f} {d['file_hit']:7.4f} {d['cand_recall']:6.4f} {d['n_cand']:6.1f} {d['n_files']:6.2f} {100*d['out_cand']:8.2f} {d['tokens']:7.0f} {d['latency']:5.1f}")
    for grp, sel in [("Easy", lambda q: meta[q]["difficulty"] == "Easy"), ("Medium", lambda q: meta[q]["difficulty"] == "Medium"),
                     ("Hard", lambda q: meta[q]["difficulty"] == "Hard"), ("dev", lambda q: meta[q]["split"] == "dev"), ("test", lambda q: meta[q]["split"] == "test")]:
        ix = np.array([i for i, q in enumerate(qids) if sel(q)])
        print(f"  F1 {grp:6s} n={len(ix):3d}: " + "  ".join(f"{k} {f1(A[k][ix])[2]:.4f}" for k in A))
        res[m][f"F1_{grp}"] = {k: round(f1(A[k][ix])[2], 4) for k in A}
    n = len(qids); B = rng.integers(0, n, size=(5000, n))
    res[m]["bootstrap"] = {}
    for a, b in [("router", "flat"), ("router", "hier"), ("gated", "flat"), ("gated", "hier"), ("flat", "hier"), ("router", "gated")]:
        line = []
        for name, fn in [("F1", lambda x: f1(x)[2]), ("P", lambda x: f1(x)[0]), ("R", lambda x: f1(x)[1]), ("EM", lambda x: x[:, 3].mean())]:
            d = np.array([fn(A[a][ix]) - fn(A[b][ix]) for ix in B]); lo, hi = np.percentile(d, [2.5, 97.5])
            pt = fn(A[a]) - fn(A[b]); line.append(f"{name} {pt:+.4f} [{lo:+.4f},{hi:+.4f}]{'*' if lo > 0 or hi < 0 else ' '}")
            res[m]["bootstrap"][f"{a}-{b}:{name}"] = [round(float(pt), 4), round(float(lo), 4), round(float(hi), 4)]
        print(f"  {a:6s} - {b:5s}: " + "  ".join(line))
    # router file stage
    gf = hit = nsel = 0; miss_q = 0
    for q in qids:
        r = data["router"][q]; g = {V.canonicalize_file(p["file"]) for p in r["gold_paths"]}; sel = set(r["router_files"])
        gf += len(g); hit += len(g & sel); nsel += len(sel); miss_q += int(not g <= sel)
    res[m]["router_files"] = dict(gold_file_recall=round(hit / gf, 4), file_precision=round(hit / nsel, 4), avg_files=round(nsel / len(qids), 2), questions_missing_a_gold_file=miss_q)
    print("  router file stage:", res[m]["router_files"])
Path("output/experiment/revision/variants_comparison.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
