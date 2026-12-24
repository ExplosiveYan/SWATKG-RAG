"""Full evaluation of the revision runs (3 runs x 4 methods x 3 models, plus file-layer variants).

Reports, per method/model: micro P/R/F1, exact match, file hit rate, candidate recall, structural
hallucination rate (SHR) and out-of-candidate rate (OCR) kept separate, sample-level rates,
token/latency cost, per-difficulty and dev/test splits, run-to-run mean/std, paired bootstrap CIs
(questions resampled, counts pooled over runs) and missed-gold attribution.
"""
from __future__ import annotations
import csv, json, os, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_revision as rr
from swat_qa.retrieval import SWATQAPredictor

ROOT = Path(os.environ.get("EVAL_RUNS", "output/experiment/revision")); RUNS = ROOT / "runs"; OUT = Path(os.environ.get("EVAL_OUT", "output/experiment/revision/eval")); OUT.mkdir(parents=True, exist_ok=True)
MODELS = ["deepseek-v4-flash", "qwen3.6-35b", "qwen3.8-27b-w8a8"]
METHODS = ["llm_only", "text_rag", "flat", "hier", "gated", "router", "flatn", "mantable", "kgrows"]
TABLE_RUNS = ROOT / "table_runs"  # structured-table baselines
V = SWATQAPredictor(kg_path=rr.KG, retrieval_backend="sparse").views
PARAM_CODES = {k[1] for k in V.parameters}
k2 = lambda x: rr.key_of(V, x["file"], x["parameter"])[:2]
samples = json.loads(Path(os.environ.get("EVAL_GOLD", str(rr.DATASET))).read_text(encoding="utf-8"))
if os.environ.get("EVAL_SPLIT", "all") != "all": samples = [s for s in samples if s["split"] == os.environ["EVAL_SPLIT"]]
GOLD = {s["query_id"]: {k2(x) for x in s["ground_truth_paths"]} for s in samples}; QIDS = [s["query_id"] for s in samples]
DIFF = np.array([s["difficulty"] for s in samples]); SPLIT = np.array([s.get("split") for s in samples])
COLS = ["tp", "pred", "gold", "em", "filehit", "inv_file", "inv_param", "inv_assoc", "ooc", "cand_hit", "ncand", "ptok", "ctok", "lat", "err", "nfiles",
        "f_tp", "f_gold", "tp_gv", "pred_gv", "em_gv", "tp_cv", "pred_cv", "em_cv", "all_inv"]
C = {c: i for i, c in enumerate(COLS)}

def classify(k):
    if k[0] not in V.files: return "inv_file"
    if k not in V.parameters: return "inv_assoc" if k[1] in PARAM_CODES else "inv_param"
    return None

def load(path: Path):
    rows = {}
    for line in path.open(encoding="utf-8"):
        try: r = json.loads(line)
        except Exception: continue
        if r["query_id"] not in rows or not r.get("error"): rows[r["query_id"]] = r
    return rows

invalid_log = Counter(); missed = defaultdict(Counter); preds = {}
def per_q(rows, tag):
    a = np.zeros((len(QIDS), len(COLS)))
    for i, q in enumerate(QIDS):
        r = rows.get(q)
        if r is None or r.get("error"):
            a[i, C["err"]] = 1; a[i, C["gold"]] = len({k2(x) for x in samples[i]["ground_truth_paths"]}); continue
        g = GOLD[q]; p = {k2(x) for x in r["predicted_paths"]}
        has_c = r["method"] not in ("llm_only", "text_rag"); c = {k2(x) for x in r["candidates"]} if has_c else set()
        shortlisted = {x["file"] for x in r.get("file_scores") or []} | {f for f, _ in c}
        u = r.get("usage") or {}; ru = r.get("router_usage") or {}
        a[i, C["tp"]] = len(g & p); a[i, C["pred"]] = len(p); a[i, C["gold"]] = len(g); a[i, C["em"]] = g == p
        a[i, C["filehit"]] = bool({f for f, _ in g} & {f for f, _ in p})
        a[i, C["f_tp"]] = len({f for f, _ in g} & {f for f, _ in p}); a[i, C["f_gold"]] = len({f for f, _ in g})
        pv = {k for k in p if classify(k) is None}; pc = pv & c if has_c else pv
        a[i, C["tp_gv"]] = len(g & pv); a[i, C["pred_gv"]] = len(pv); a[i, C["em_gv"]] = g == pv
        a[i, C["tp_cv"]] = len(g & pc); a[i, C["pred_cv"]] = len(pc); a[i, C["em_cv"]] = g == pc
        a[i, C["all_inv"]] = bool(p) and not pv
        for k in p:
            cls = classify(k)
            if cls: a[i, C[cls]] += 1; invalid_log[(tag[0], tag[1], cls, k[0], k[1])] += 1
            elif has_c and k not in c: a[i, C["ooc"]] += 1  # OCR: valid graph edge outside the candidate set; invalid pairs belong to the SHR only
        a[i, C["cand_hit"]] = len(g & c); a[i, C["ncand"]] = len(c); a[i, C["nfiles"]] = len({f for f, _ in c})
        a[i, C["ptok"]] = (u.get("prompt_tokens") or 0) + (ru.get("prompt_tokens") or 0)
        a[i, C["ctok"]] = (u.get("completion_tokens") or 0) + (ru.get("completion_tokens") or 0)
        a[i, C["lat"]] = (r.get("latency") or 0) + (r.get("router_latency") or 0)
        if has_c:
            for k in g - p:
                missed[tag[:2]]["file_not_shortlisted" if k[0] not in shortlisted else "parameter_cut_within_file" if k not in c else "in_candidates_not_selected"] += 1
            missed[tag[:2]]["gold_total"] += len(g)
        preds[tag + (q,)] = frozenset(p)
    return a

def summ(a):
    s = a.sum(0); n = len(a); pr = max(s[C["pred"]], 1); inv = a[:, [C["inv_file"], C["inv_param"], C["inv_assoc"]]].sum(1)
    P = s[C["tp"]] / pr; R = s[C["tp"]] / max(s[C["gold"]], 1)
    def prf(tp, pr_, gd):
        p_, r_ = tp / max(pr_, 1), tp / max(gd, 1); return 2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0
    extra = dict(FileRecall=s[C["f_tp"]] / max(s[C["f_gold"]], 1), F1_gv=prf(s[C["tp_gv"]], s[C["pred_gv"]], s[C["gold"]]), EM_gv=a[:, C["em_gv"]].mean(),
                 P_gv=s[C["tp_gv"]] / max(s[C["pred_gv"]], 1), R_gv=s[C["tp_gv"]] / max(s[C["gold"]], 1),
                 F1_cv=prf(s[C["tp_cv"]], s[C["pred_cv"]], s[C["gold"]]), EM_cv=a[:, C["em_cv"]].mean(), P_cv=s[C["tp_cv"]] / max(s[C["pred_cv"]], 1), R_cv=s[C["tp_cv"]] / max(s[C["gold"]], 1),
                 full_halluc_sample=a[:, C["all_inv"]].mean(), n_pred=s[C["pred"]], n_inv=inv.sum(), n_inv_file=s[C["inv_file"]], n_inv_param=s[C["inv_param"]], n_inv_assoc=s[C["inv_assoc"]], n_ooc=s[C["ooc"]])
    return extra | dict(P=P, R=R, F1=2 * P * R / (P + R) if P + R else 0.0, EM=a[:, C["em"]].mean(), FileHit=a[:, C["filehit"]].mean(),
                SHR=inv.sum() / pr, SHR_file=s[C["inv_file"]] / pr, SHR_param=s[C["inv_param"]] / pr, SHR_assoc=s[C["inv_assoc"]] / pr,
                SHR_sample=(inv > 0).mean(), OCR=s[C["ooc"]] / pr, OCR_sample=(a[:, C["ooc"]] > 0).mean(),
                CandRecall=s[C["cand_hit"]] / max(s[C["gold"]], 1), n_cand=a[:, C["ncand"]].mean(), n_files=a[:, C["nfiles"]].mean(),
                pred_per_q=s[C["pred"]] / n, prompt_tok=a[:, C["ptok"]].mean(), completion_tok=a[:, C["ctok"]].mean(),
                latency=a[:, C["lat"]].mean(), errors=s[C["err"]])

data = defaultdict(dict)  # (method, model) -> {run: array}
for path in sorted(RUNS.glob("*.jsonl")):
    method, model, cfg, run = path.stem.split("__")
    if "permissive" in cfg: continue  # prompt ablation, evaluated by evaluate_ablations.py
    data[(method, model)][int(run[1:])] = per_q(load(path), (method, model, int(run[1:])))
for path in sorted(TABLE_RUNS.glob("*.jsonl")) if TABLE_RUNS.exists() else []:
    _, model, cfg, run = path.stem.split("__"); method = cfg.split("-")[0]; rows = load(path)
    if set(QIDS) <= set(rows): data[(method, model)][int(run[1:])] = per_q(rows, (method, model, int(run[1:])))

res = {"per_run": {}, "mean_std": {}, "by_group": {}, "bootstrap": {}, "missed_gold": {}, "consistency": {}}
table = []
for m in MODELS:
    for meth in METHODS:
        runs = data.get((meth, m))
        if not runs: continue
        per = {r: summ(a) for r, a in runs.items()}
        res["per_run"][f"{meth}|{m}"] = {r: {k: round(float(v), 4) for k, v in d.items()} for r, d in per.items()}
        ms = {k: (float(np.mean([d[k] for d in per.values()])), float(np.std([d[k] for d in per.values()], ddof=1)) if len(per) > 1 else 0.0) for k in next(iter(per.values()))}
        res["mean_std"][f"{meth}|{m}"] = {k: [round(v[0], 4), round(v[1], 4)] for k, v in ms.items()} | {"runs": len(per)}
        table.append([m, meth, len(per)] + [f"{ms[k][0]:.4f}" for k in ["P", "R", "F1", "EM", "FileHit", "SHR", "SHR_sample", "OCR", "CandRecall"]] + [f"{ms['F1'][1]:.4f}", f"{ms['prompt_tok'][0] + ms['completion_tok'][0]:.0f}", f"{ms['latency'][0]:.1f}", f"{ms['pred_per_q'][0]:.2f}", f"{sum(d['errors'] for d in per.values()):.0f}"])
        pooled = np.concatenate(list(runs.values()))
        idx = np.tile(np.arange(len(QIDS)), len(runs))
        res["by_group"][f"{meth}|{m}"] = {g: {k: round(float(v), 4) for k, v in summ(pooled[sel[idx]]).items() if k in ("P", "R", "F1", "EM", "SHR", "CandRecall", "FileRecall")} | {"n": int(sel.sum())}
                                          for g, sel in [("Easy", DIFF == "Easy"), ("Medium", DIFF == "Medium"), ("Hard", DIFF == "Hard"), ("dev", SPLIT == "dev"), ("test", SPLIT == "test")] if sel.any()}
        if len(runs) > 1:
            same = sum(len({preds[(meth, m, r, q)] for r in runs if (meth, m, r, q) in preds}) == 1 for q in QIDS)
            res["consistency"][f"{meth}|{m}"] = round(same / len(QIDS), 4)
        if (meth, m) in missed:
            c = missed[(meth, m)]; tot = c["gold_total"]
            res["missed_gold"][f"{meth}|{m}"] = {k: [int(v), round(v / tot, 4)] for k, v in c.items() if k != "gold_total"}

hdr = ["model", "method", "runs", "P", "R", "F1", "EM", "FileHit", "SHR", "SHR_sample", "OCR", "CandRecall", "F1_std", "tok/q", "lat_s", "pred/q", "errors"]
with (OUT / "main_table.csv").open("w", newline="", encoding="utf-8") as fh: csv.writer(fh).writerows([hdr] + table)
w = [max(len(str(r[i])) for r in [hdr] + table) for i in range(len(hdr))]
for r in [hdr] + table: print("  ".join(str(x).ljust(w[i]) for i, x in enumerate(r)))

rng = np.random.default_rng(20261203); B = rng.integers(0, len(QIDS), size=(5000, len(QIDS)))
def stack(meth, m, runs): return np.stack([data[(meth, m)][r] for r in runs])  # runs x Q x cols
fns = {"F1": lambda x: summ(x)["F1"], "P": lambda x: summ(x)["P"], "R": lambda x: summ(x)["R"], "EM": lambda x: summ(x)["EM"], "SHR": lambda x: summ(x)["SHR"]}
print("\npaired bootstrap (a - b), counts pooled over shared runs, 95% CI, * = excludes 0")
for m in MODELS:
    for a, b in [("hier", "flat"), ("hier", "text_rag"), ("hier", "llm_only"), ("flat", "text_rag"), ("text_rag", "llm_only"), ("router", "flat"), ("router", "hier"), ("gated", "flat"), ("router", "flatn"), ("flatn", "flat"), ("router", "text_rag"), ("gated", "hier"), ("text_rag", "mantable"), ("flat", "mantable"), ("flat", "kgrows"), ("mantable", "text_rag"), ("router", "mantable"), ("hier", "flat")]:
        if (a, m) not in data or (b, m) not in data: continue
        runs = sorted(set(data[(a, m)]) & set(data[(b, m)])); A, Bm = stack(a, m, runs), stack(b, m, runs); out = []
        for name, fn in fns.items():
            pt = fn(A.reshape(-1, len(COLS))) - fn(Bm.reshape(-1, len(COLS)))
            d = np.array([fn(A[:, ix].reshape(-1, len(COLS))) - fn(Bm[:, ix].reshape(-1, len(COLS))) for ix in B[:2000]]); lo, hi = np.percentile(d, [2.5, 97.5])
            res["bootstrap"][f"{m}|{a}-{b}|{name}"] = [round(float(pt), 4), round(float(lo), 4), round(float(hi), 4), len(runs)]
            out.append(f"{name} {pt:+.4f} [{lo:+.4f},{hi:+.4f}]{'*' if lo > 0 or hi < 0 else ' '}")
        print(f"  {m:18s} {a:8s}-{b:8s} (runs={len(runs)}): " + "  ".join(out))

res["bootstrap_group"] = {}
for m in MODELS:  # routing vs direct entity retrieval within each difficulty level
    if ("router", m) not in data or ("flat", m) not in data: continue
    runs = sorted(set(data[("router", m)]) & set(data[("flat", m)])); A, Bm = stack("router", m, runs), stack("flat", m, runs)
    for g in ("Easy", "Medium", "Hard"):
        sel = np.where(DIFF == g)[0]; Bg = np.random.default_rng(11).integers(0, len(sel), size=(2000, len(sel)))
        for name in ("F1", "P", "R", "EM"):
            fn = fns[name]; Ag, Bgm = A[:, sel], Bm[:, sel]
            pt = fn(Ag.reshape(-1, len(COLS))) - fn(Bgm.reshape(-1, len(COLS)))
            d = np.array([fn(Ag[:, ix].reshape(-1, len(COLS))) - fn(Bgm[:, ix].reshape(-1, len(COLS))) for ix in Bg]); lo, hi = np.percentile(d, [2.5, 97.5])
            res["bootstrap_group"][f"{m}|router-flat|{g}|{name}"] = [round(float(pt), 4), round(float(lo), 4), round(float(hi), 4)]

print("\nF1 by difficulty / split (pooled over runs)")
for key, g in res["by_group"].items(): print(f"  {key:32s} " + "  ".join(f"{n} {d['F1']:.4f}" for n, d in g.items()))
print("\nstructural hallucination breakdown (mean over runs): file / parameter / association, sample-level")
for key, d in res["mean_std"].items(): print(f"  {key:32s} SHR {100*d['SHR'][0]:6.2f}%  = file {100*d['SHR_file'][0]:5.2f} + param {100*d['SHR_param'][0]:5.2f} + assoc {100*d['SHR_assoc'][0]:5.2f} | sample {100*d['SHR_sample'][0]:6.2f}% | OCR {100*d['OCR'][0]:5.2f}% (sample {100*d['OCR_sample'][0]:5.2f}%)")
print("\nmissed gold attribution (pooled over runs; share of all gold pairs)")
for key, d in res["missed_gold"].items(): print(f"  {key:32s} " + "  ".join(f"{k} {v[0]} ({100*v[1]:.1f}%)" for k, v in sorted(d.items())))
print("\nidentical prediction set in all runs (share of questions)")
for key, v in res["consistency"].items(): print(f"  {key:32s} {v:.3f}")
with (OUT / "invalid_predictions.csv").open("w", newline="", encoding="utf-8") as fh:
    wr = csv.writer(fh); wr.writerow(["method", "model", "class", "file", "parameter", "count"])
    for (meth, m, cls, f, p), n in sorted(invalid_log.items(), key=lambda x: (x[0][0], x[0][1], -x[1])): wr.writerow([meth, m, cls, f, p, n])
(OUT / "evaluation.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
