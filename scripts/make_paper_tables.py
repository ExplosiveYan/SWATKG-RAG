"""Generate the LaTeX tables of the revised manuscript from the evaluation outputs."""
from __future__ import annotations
import json, os
from pathlib import Path

EV = json.loads((Path(os.environ.get("EVAL_OUT", "output/experiment/revision/eval")) / "evaluation.json").read_text(encoding="utf-8"))
OUT = Path(os.environ.get("TAB_OUT", "Template_for_submissions_to_Scientific_Reports/tables")); OUT.mkdir(parents=True, exist_ok=True)
MODELS = [("deepseek-v4-flash", "DeepSeek-V4-Flash"), ("qwen3.6-35b", "Qwen3.6-35B-A3B"), ("qwen3.8-27b-w8a8", "Qwen3.8-27B")]
NAMES = {"llm_only": "LLM-only", "text_rag": "Text-RAG", "flat": "SWATKG-RAG", "hier": "SWATKG-RAG-H", "gated": "SWATKG-RAG-G", "router": "SWATKG-RAG-R", "flatn": "SWATKG-RAG ($N{=}100$)"}
ms = EV["mean_std"]
_G = [s for s in json.loads(Path(os.environ.get("EVAL_GOLD", "dataset/revision/swat_qa_golden_v3.json")).read_text()) if os.environ.get("EVAL_SPLIT", "all") in ("all", s["split"])]
NQ = [sum(s["difficulty"] == d for s in _G) for d in ("Easy", "Medium", "Hard")]
f4 = lambda x: f"{x:.4f}"; pct = lambda x: f"{100 * x:.2f}"

def best(vals, hi=True):
    t = max(vals) if hi else min(vals); return [abs(v - t) < 1e-9 for v in vals]

def bold(s, b): return f"\\textbf{{{s}}}" if b else s

# ---- Table: overall
L = ["\\begin{tabular}{llcccccc}", "\\toprule", "\\textbf{LLM} & \\textbf{Method} & \\textbf{Precision} & \\textbf{Recall} & \\textbf{F1} & \\textbf{File Recall} & \\textbf{Exact Match} \\\\", "\\midrule"]
L[0] = "\\begin{tabular}{llccccc}"
for mi, (m, mn) in enumerate(MODELS):
    meths = ["llm_only", "text_rag", "flat", "router"]; cols = ["P", "R", "F1", "FileRecall", "EM"]
    bests = {c: best([ms[f"{k}|{m}"][c][0] for k in meths]) for c in cols}
    for i, k in enumerate(meths):
        d = ms[f"{k}|{m}"]
        cells = [bold(f4(d[c][0]), bests[c][i]) + (f" $\\pm$ {d[c][1]:.4f}" if c == "F1" else "") for c in cols]
        L.append((f"\\multirow{{4}}{{*}}{{{mn}}}" if i == 0 else "") + f" & {NAMES[k]} & " + " & ".join(cells) + " \\\\")
    L.append("\\midrule" if mi < 2 else "\\bottomrule")
L.append("\\end{tabular}"); (OUT / "overall.tex").write_text("\n".join(L) + "\n")

# ---- Table: hallucination
L = ["\\begin{tabular}{llrrrrrrr}", "\\toprule",
     "\\textbf{LLM} & \\textbf{Method} & \\textbf{Pairs} & \\textbf{File} & \\textbf{Param.} & \\textbf{Assoc.} & \\textbf{SHR} & \\textbf{Sample SHR} & \\textbf{OCR} \\\\", "\\midrule"]
for mi, (m, mn) in enumerate(MODELS):
    for i, k in enumerate(["llm_only", "text_rag", "flat", "router"]):
        d = ms[f"{k}|{m}"]
        ocr = pct(d["OCR"][0]) + "\\%" if k in ("flat", "router") else "--"
        L.append((f"\\multirow{{4}}{{*}}{{{mn}}}" if i == 0 else "") + f" & {NAMES[k]} & {d['n_pred'][0]:,.0f} & {pct(d['SHR_file'][0])}\\% & {pct(d['SHR_param'][0])}\\% & {pct(d['SHR_assoc'][0])}\\% & {pct(d['SHR'][0])}\\% & {pct(d['SHR_sample'][0])}\\% & {ocr} \\\\")
    L.append("\\midrule" if mi < 2 else "\\bottomrule")
L.append("\\end{tabular}"); (OUT / "hallucination.tex").write_text("\n".join(L) + "\n")

# ---- Table: difficulty (F1)
bg = EV["by_group"]
L = ["\\begin{tabular}{llccc}", "\\toprule", "\\textbf{LLM} & \\textbf{Method} & \\textbf{Easy} ($n{=}%d$) & \\textbf{Medium} ($n{=}%d$) & \\textbf{Hard} ($n{=}%d$) \\\\" % tuple(NQ), "\\midrule"]
for mi, (m, mn) in enumerate(MODELS):
    meths = ["llm_only", "text_rag", "flat", "router"]
    bests = {g: best([bg[f"{k}|{m}"][g]["F1"] for k in meths]) for g in ("Easy", "Medium", "Hard")}
    for i, k in enumerate(meths):
        L.append((f"\\multirow{{4}}{{*}}{{{mn}}}" if i == 0 else "") + f" & {NAMES[k]} & " + " & ".join(bold(f4(bg[f"{k}|{m}"][g]["F1"]), bests[g][i]) for g in ("Easy", "Medium", "Hard")) + " \\\\")
    L.append("\\midrule" if mi < 2 else "\\bottomrule")
L.append("\\end{tabular}"); (OUT / "difficulty.tex").write_text("\n".join(L) + "\n")

# ---- Table: file-stage variants (run 1 for all, so that every row is one run)
pr = EV["per_run"]
L = ["\\begin{tabular}{llcccccrr}", "\\toprule",
     "\\textbf{LLM} & \\textbf{Variant} & \\textbf{Precision} & \\textbf{Recall} & \\textbf{F1} & \\textbf{EM} & \\textbf{Cand. R.} & \\textbf{Files} & \\textbf{Tokens} \\\\", "\\midrule"]
for mi, (m, mn) in enumerate(MODELS):
    meths = [k for k in ["flat", "flatn", "router", "hier", "gated"] if f"{k}|{m}" in pr]
    if all(ms[f"{k}|{m}"]["runs"] == 3 for k in meths):  # mean of three runs
        rows = [{c: v[0] for c, v in ms[f"{k}|{m}"].items() if isinstance(v, list)} for k in meths]
    else:
        rows = [pr[f"{k}|{m}"]["1"] if "1" in pr[f"{k}|{m}"] else pr[f"{k}|{m}"][1] for k in meths]
    bests = {c: best([r[c] for r in rows]) for c in ("P", "R", "F1", "EM", "CandRecall")}
    for i, (k, d) in enumerate(zip(meths, rows)):
        L.append((f"\\multirow{{{len(meths)}}}{{*}}{{{mn}}}" if i == 0 else "") + f" & {NAMES[k]} & " + " & ".join(bold(f4(d[c]), bests[c][i]) for c in ("P", "R", "F1", "EM", "CandRecall"))
                 + f" & {d['n_files']:.1f} & {d['prompt_tok'] + d['completion_tok']:,.0f} \\\\")
    L.append("\\midrule" if mi < 2 else "\\bottomrule")
L.append("\\end{tabular}"); (OUT / "variants.tex").write_text("\n".join(L) + "\n")

# ---- Table: cost and stability
L = ["\\begin{tabular}{llrrrrc}", "\\toprule",
     "\\textbf{LLM} & \\textbf{Method} & \\textbf{Prompt tok.} & \\textbf{Output tok.} & \\textbf{Latency (s)} & \\textbf{Pairs/q.} & \\textbf{Identical} \\\\", "\\midrule"]
for mi, (m, mn) in enumerate(MODELS):
    for i, k in enumerate(["llm_only", "text_rag", "flat", "router"]):
        d = ms[f"{k}|{m}"]
        L.append((f"\\multirow{{4}}{{*}}{{{mn}}}" if i == 0 else "") + f" & {NAMES[k]} & {d['prompt_tok'][0]:,.0f} & {d['completion_tok'][0]:,.0f} & {d['latency'][0]:.1f} & {d['pred_per_q'][0]:.2f} & {100 * EV['consistency'][f'{k}|{m}']:.1f}\\% \\\\")
    L.append("\\midrule" if mi < 2 else "\\bottomrule")
L.append("\\end{tabular}"); (OUT / "cost.tex").write_text("\n".join(L) + "\n")

# ---- Table: missed gold attribution
mg = EV["missed_gold"]
L = ["\\begin{tabular}{llrrrr}", "\\toprule",
     "\\textbf{LLM} & \\textbf{Method} & \\textbf{Recovered} & \\textbf{File missed} & \\textbf{Pair missed} & \\textbf{Not selected} \\\\", "\\midrule"]
for mi, (m, mn) in enumerate(MODELS):
    for i, k in enumerate(["flat", "router"]):
        d = mg[f"{k}|{m}"]; a, b, c = d["file_not_shortlisted"][1], d["parameter_cut_within_file"][1], d["in_candidates_not_selected"][1]
        L.append((f"\\multirow{{2}}{{*}}{{{mn}}}" if i == 0 else "") + f" & {NAMES[k]} & {pct(1 - a - b - c)}\\% & {pct(a)}\\% & {pct(b)}\\% & {pct(c)}\\% \\\\")
    L.append("\\midrule" if mi < 2 else "\\bottomrule")
L.append("\\end{tabular}"); (OUT / "missed.tex").write_text("\n".join(L) + "\n")
for f in sorted(OUT.glob("*.tex")): print("==", f.name); print(f.read_text())
