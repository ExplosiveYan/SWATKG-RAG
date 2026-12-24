"""Audit predictions rejected by the graph (KG v2) in the revision runs against the manual.

A rejected (file, parameter) is 'documented' if the manual lists the variable in a table of that
file's own chapter (A1) or for that file in the Chapter-1 overview (A2); 'mentioned' if it only
appears in running text of the file's chapter (B); otherwise the rejection is confirmed.
"""
from __future__ import annotations
import csv, json, os, re, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_kg_against_manual as A
import run_revision as rr
from swat_qa.retrieval import SWATQAPredictor
from swat_qa.text import normalize_param_code, safe_text

RUNS = Path(os.environ.get("EVAL_RUNS", "output/experiment/revision")) / "runs"; OUT = Path(os.environ.get("EVAL_OUT", "output/experiment/revision/eval"))
KEEP = {s["query_id"] for s in json.loads(Path(os.environ.get("EVAL_GOLD", str(rr.DATASET))).read_text()) if os.environ.get("EVAL_SPLIT", "all") in ("all", s["split"])}
V = SWATQAPredictor(kg_path=rr.KG, retrieval_backend="sparse").views
lines = A.MANUAL.read_text(encoding="utf-8").splitlines(); full_sq = A.squash("\n".join(lines)); bounds = A.load_sections(lines)
sec_sq, sec_vars_sq, sec_vars_bare = {}, {}, {}
for f, spans in bounds.items():
    txt = "\n".join("\n".join(lines[a:b]) for a, b in spans); raw = A.table_variables(txt)
    sec_sq[f] = A.squash(A.TAG.sub(" ", txt)); sec_vars_sq[f] = {A.squash(v) for v in raw}; sec_vars_bare[f] = {A.bare(v) for v in raw if A.bare(v)}
overview = defaultdict(set)
ch1_end = next(i for i, l in enumerate(lines) if re.match(A.CHAPTER, l) and i > 0)
for var, fil in re.findall(r"<tr><td>([^<]{1,40})</td><td>([^<]{1,40})</td><td>第[^<]{1,6}章</td>", "\n".join(lines[:ch1_end])):
    for one in re.split(r"[,，、/]", fil): overview[A.bare(var)].add(re.sub(r"\s+", "", one).upper())

def grade(file_name, code):
    key = re.sub(r"\s+", "", file_name).upper(); sec = key if bounds.get(key) else None
    sq, br = A.squash(code), A.bare(code)
    if sec:
        if sq in sec_vars_sq[sec] or (br and br in sec_vars_bare[sec]): return "A1"
        if (sq and sq in sec_sq[sec]) or (br and len(br) >= 4 and br in re.sub(r"[^A-Z0-9]", "", sec_sq[sec])): return "B"
    if br and key in overview.get(br, ()): return "A2"
    if sq and sq in full_sq: return "C" if sec else "C_nosection"
    return "D"

pcodes = {k[1] for k in V.parameters}; summary = defaultdict(Counter); rows = []; totals = Counter()
for path in sorted(RUNS.glob("*.jsonl")):
    method, model, cfg, run = path.stem.split("__")
    if "permissive" in cfg: continue  # prompt ablation is not part of the audit
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        if r.get("error") or r["query_id"] not in KEEP: continue
        gold = {rr.key_of(V, x["file"], x["parameter"])[:2] for x in r["gold_paths"]}; seen = set()
        for it in r.get("raw_pairs") or []:
            f0, p0 = safe_text(it.get("file")), safe_text(it.get("parameter")); t = V.canonicalize_tuple(f0, p0); k = (t.file, normalize_param_code(t.parameter))
            if k in seen: continue
            seen.add(k); totals[(method, model)] += 1
            if k in V.parameters: continue
            et = "nonexistent_file" if t.file not in V.files else "wrong_association" if k[1] in pcodes else "nonexistent_parameter"
            g = grade(t.file if t.file in V.files else f0, p0)
            verdict = "documented_in_manual" if g in ("A1", "A2") else "text_mention_needs_review" if g == "B" else "confirmed_invalid"
            summary[(method, model)][verdict] += 1; summary[(method, model)]["rejected"] += 1
            rows.append({"method": method, "model": model, "run": run, "query_id": r["query_id"], "pred_file_raw": f0, "pred_param_raw": p0,
                         "canonical_file": t.file, "error_type": et, "manual_grade": g, "verdict": verdict, "is_gold": int(k in gold)})
with (OUT / "rejected_predictions_audit_v2.csv").open("w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{'method':9s} {'model':18s} {'pred':>6s} {'rejected':>8s} {'confirmed':>9s} {'text-mention':>12s} {'documented':>10s} {'SHR raw':>8s} {'SHR if documented counted valid':>30s}")
out = {}
for (m, mod), c in sorted(summary.items()):
    n = totals[(m, mod)]
    print(f"{m:9s} {mod:18s} {n:6d} {c['rejected']:8d} {c['confirmed_invalid']:9d} {c['text_mention_needs_review']:12d} {c['documented_in_manual']:10d} {100*c['rejected']/n:7.2f}% {100*(c['rejected']-c['documented_in_manual'])/n:29.2f}%")
    out[f"{m}|{mod}"] = dict(c) | {"predictions": n}
(OUT / "rejected_predictions_audit_v2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("\nnot-confirmed rejections, KG methods (distinct file/parameter, count over all runs):")
c = Counter((r["method"], r["canonical_file"], r["pred_param_raw"], r["manual_grade"], r["error_type"]) for r in rows if r["method"] not in ("llm_only", "text_rag") and r["verdict"] != "confirmed_invalid")
for k, n in c.most_common(60): print("  ", n, k)
print("\ntop documented-in-manual rejections, text_rag:")
c = Counter((r["canonical_file"], r["pred_param_raw"], r["manual_grade"], r["error_type"]) for r in rows if r["method"] == "text_rag" and r["verdict"] == "documented_in_manual")
for k, n in c.most_common(40): print("  ", n, k)
