"""Evaluate the ablation runs (components, budget sweep, prompt order, permissive prompt) and write LaTeX tables.
Robust to configurations that have not finished yet."""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import run_revision as rr
from swat_qa.retrieval import SWATQAPredictor

ROOT = Path(os.environ.get("EVAL_RUNS", "output/experiment/revision")); ABL = ROOT / "ablation_runs"; RUNS = ROOT / "runs"
OUT = Path(os.environ.get("EVAL_OUT", "output/experiment/revision/eval")); TAB = Path(os.environ.get("TAB_OUT", "Template_for_submissions_to_Scientific_Reports/tables"))
for _d in (OUT, TAB): _d.mkdir(parents=True, exist_ok=True)
MODELS = [("deepseek-v4-flash", "DeepSeek-V4-Flash"), ("qwen3.6-35b", "Qwen3.6-35B-A3B"), ("qwen3.8-27b-w8a8", "Qwen3.8-27B")]
V = SWATQAPredictor(kg_path=rr.KG, retrieval_backend="sparse").views
k2 = lambda x: rr.key_of(V, x["file"], x["parameter"])[:2]
_S = [s for s in json.loads(Path(os.environ.get("EVAL_GOLD", str(rr.DATASET))).read_text(encoding="utf-8")) if os.environ.get("EVAL_SPLIT", "all") in ("all", s["split"])]
QIDS = [s["query_id"] for s in _S]; GOLD = {s["query_id"]: {k2(x) for x in s["ground_truth_paths"]} for s in _S}
RET = {r["label"]: r for r in json.loads(Path("dataset/revision/ablation/retrieval_level.json").read_text())}

def load(path):
    if not path.exists(): return None
    rows = {}
    for line in path.open(encoding="utf-8"):
        try: r = json.loads(line)
        except Exception: continue
        if not r.get("error"): rows[r["query_id"]] = r
    if not set(QIDS) <= set(rows): return None  # unfinished
    a = np.zeros((len(QIDS), 9))
    for i, q in enumerate(QIDS):
        r = rows[q]; g = GOLD[q]; p = {k2(x) for x in r["predicted_paths"]}; c = {k2(x) for x in r["candidates"]}
        u = r.get("usage") or {}
        a[i] = [len(g & p), len(p), len(g), g == p, sum(k not in V.parameters for k in p), sum(k in V.parameters and k not in c for k in p), len(g & c), (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0), len({f for f, _ in c})]
    return a

def m(a):
    s = a.sum(0); P = s[0] / max(s[1], 1); R = s[0] / max(s[2], 1)
    return dict(P=P, R=R, F1=2 * P * R / (P + R) if P + R else 0.0, EM=a[:, 3].mean(), SHR=s[4] / max(s[1], 1), OCR=s[5] / max(s[1], 1), CandR=s[6] / s[2], tok=a[:, 7].mean(), pred=s[1] / len(a), files=a[:, 8].mean())

rng = np.random.default_rng(7); B = rng.integers(0, len(QIDS), size=(2000, len(QIDS)))
def boot(a, b, key="F1"):
    d = np.array([m(a[ix])[key] - m(b[ix])[key] for ix in B]); lo, hi = np.percentile(d, [2.5, 97.5]); return m(a)[key] - m(b)[key], lo, hi

res = {}; f4 = lambda x: f"{x:.4f}"
def cell(a, ref):
    if a is None: return "--"
    d, lo, hi = boot(a, ref) if ref is not None and a is not ref else (0, -1, 1)
    return f4(m(a)["F1"]) + ("$^{*}$" if (lo > 0 or hi < 0) else "")

# ---------- components + order
comp = [("full-n50", "Full scoring"), ("nodense-n50", "\\quad w/o dense similarity"), ("nosparse-n50", "\\quad w/o sparse similarity"), ("nobonus-n50", "\\quad w/o symbolic reward"),
        ("noexpansion-n50", "\\quad w/o term expansion"), ("sparseonly-n50", "Sparse similarity only"), ("denseonly-n50", "Dense similarity only"), ("ordered-n50", "Full scoring, candidates listed by score")]
L = ["\\begin{tabular}{lcccc}", "\\toprule", "\\textbf{Configuration} & \\textbf{Cand. Recall} & " + " & ".join(f"\\textbf{{F1}} ({mn})" for _, mn in MODELS) + " \\\\", "\\midrule"]
for lab, name in comp:
    arrs = {mk: load(ABL / f"entity__{rr.slug(mk)}__{lab}-strict__r1.jsonl") for mk, _ in MODELS}
    refs = {mk: load(ABL / f"entity__{rr.slug(mk)}__full-n50-strict__r1.jsonl") for mk, _ in MODELS}
    res[lab] = {mk: ({k: round(float(v), 4) for k, v in m(a).items()} | ({"dF1_vs_full": [round(float(x), 4) for x in boot(a, refs[mk])], "dEM_vs_full": [round(float(x), 4) for x in boot(a, refs[mk], "EM")], "dP_vs_full": [round(float(x), 4) for x in boot(a, refs[mk], "P")], "dR_vs_full": [round(float(x), 4) for x in boot(a, refs[mk], "R")]} if refs[mk] is not None and lab != "full-n50" else {})) for mk, a in arrs.items() if a is not None}
    L.append(f"{name} & {m(arrs[MODELS[0][0]])['CandR']:.4f} & " + " & ".join(cell(arrs[mk], refs[mk]) for mk, _ in MODELS) + " \\\\")
    if lab in ("full-n50", "noexpansion-n50", "denseonly-n50"): L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}"]; (TAB / "components.tex").write_text("\n".join(L) + "\n")

# ---------- budget
L = ["\\begin{tabular}{rccccc}", "\\toprule", "\\textbf{$N$} & \\textbf{Cand. Recall} & \\textbf{Files} & " + " & ".join(f"\\textbf{{F1}} ({mn})" for _, mn in MODELS) + " \\\\", "\\midrule"]
for n in (10, 20, 30, 50, 80, 100):
    lab = f"full-n{n}"; arrs = {mk: load(ABL / f"entity__{rr.slug(mk)}__{lab}-strict__r1.jsonl") for mk, _ in MODELS}
    refs = {mk: load(ABL / f"entity__{rr.slug(mk)}__full-n50-strict__r1.jsonl") for mk, _ in MODELS}
    res[lab] = {mk: ({k: round(float(v), 4) for k, v in m(a).items()} | ({"dF1_vs_n50": [round(float(x), 4) for x in boot(a, refs[mk])]} if n != 50 and refs[mk] is not None else {})) for mk, a in arrs.items() if a is not None}
    L.append(f"{n} & {m(arrs[MODELS[0][0]])['CandR']:.4f} & {m(arrs[MODELS[0][0]])['files']:.1f} & " + " & ".join(cell(arrs[mk], refs[mk] if n != 50 else None) + f" ({m(arrs[mk])['P']:.2f}/{m(arrs[mk])['R']:.2f})" if arrs[mk] is not None else "--" for mk, _ in MODELS) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]; (TAB / "budget.tex").write_text("\n".join(L) + "\n")

# ---------- prompt mode (run 1 of strict vs permissive)
L = ["\\begin{tabular}{lllcccccc}", "\\toprule", "\\textbf{LLM} & \\textbf{Retrieval} & \\textbf{Prompt} & \\textbf{Precision} & \\textbf{Recall} & \\textbf{F1} & \\textbf{Pairs/q.} & \\textbf{SHR} & \\textbf{OCR} \\\\", "\\midrule"]
for mi, (mk, mn) in enumerate(MODELS):
    first = True
    for meth, name in (("flat", "SWATKG-RAG"), ("hier", "SWATKG-RAG-H")):
        for mode in ("strict", "permissive"):
            a = load(RUNS / f"{meth}__{rr.slug(mk)}__kf10kp5-{mode}__r1.jsonl")
            if a is None: row = ["--"] * 6
            else:
                d = m(a); res[f"{meth}-{mode}|{mk}"] = {k: round(float(v), 4) for k, v in d.items()}
                row = [f4(d["P"]), f4(d["R"]), f4(d["F1"]), f"{d['pred']:.2f}", f"{100 * d['SHR']:.2f}\\%", f"{100 * d['OCR']:.2f}\\%"]
            L.append((f"\\multirow{{4}}{{*}}{{{mn}}}" if first else "") + f" & {name if mode == 'strict' else ''} & {mode.capitalize()} & " + " & ".join(row) + " \\\\"); first = False
    L.append("\\midrule" if mi < 2 else "\\bottomrule")
L.append("\\end{tabular}"); (TAB / "prompt.tex").write_text("\n".join(L) + "\n")
(OUT / "ablations.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
for k, v in res.items(): print(k, json.dumps(v))
