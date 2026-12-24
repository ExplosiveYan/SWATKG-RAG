"""Extra numbers requested by the reviewers, from the main runs (3 runs pooled)."""
from __future__ import annotations
import json, os, sys, statistics as st
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import run_revision as rr
from swat_qa.retrieval import SWATQAPredictor
RUNS = Path(os.environ.get("EVAL_RUNS", "output/experiment/revision")) / "runs"
KEEP = {s["query_id"] for s in json.loads(Path(os.environ.get("EVAL_GOLD", str(rr.DATASET))).read_text()) if os.environ.get("EVAL_SPLIT", "all") in ("all", s["split"])}
V = SWATQAPredictor(kg_path=rr.KG, retrieval_backend="sparse").views
k2 = lambda x: rr.key_of(V, x["file"], x["parameter"])[:2]
by_file = defaultdict(set)
for f, p in V.parameters: by_file[f].add(p)
out = {}
for path in sorted(RUNS.glob("*__r[123].jsonl")):
    method, model, cfg, run = path.stem.split("__")
    if "permissive" in cfg or method not in ("llm_only", "text_rag", "flat", "hier", "router"): continue
    key = f"{method}|{model}"; d = out.setdefault(key, {"ooc": 0, "ooc_gold": 0, "pred": 0, "trunc": 0, "inv": 0, "ptok": [], "ncand": [], "miss": defaultdict(Counter), "gold": Counter(), "irrelevant_valid": 0})
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        if r.get("error") or r["query_id"] not in KEEP: continue
        g = {k2(x) for x in r["gold_paths"]}; p = {k2(x) for x in r["predicted_paths"]}; c = {k2(x) for x in r["candidates"]}
        d["pred"] += len(p); d["ptok"].append((r.get("usage") or {}).get("prompt_tokens") or 0); d["ncand"].append(len(c))
        for k in p:
            if k in V.parameters:
                if c and k not in c: d["ooc"] += 1; d["ooc_gold"] += k in g
                if k not in g: d["irrelevant_valid"] += 1
            else:
                d["inv"] += 1
                if k[0] in by_file and any(q.startswith(k[1]) and 0 < len(q) - len(k[1]) <= 7 for q in by_file[k[0]]): d["trunc"] += 1
        if c:
            files = {f for f, _ in c} | {x["file"] for x in r.get("file_scores") or []}
            for k in g:
                d["gold"][r["difficulty"]] += 1
                if k in p: d["miss"][r["difficulty"]]["recovered"] += 1
                elif k not in V.parameters: d["miss"][r["difficulty"]]["not_in_graph"] += 1
                elif k[0] not in files: d["miss"][r["difficulty"]]["file_missed"] += 1
                elif k not in c: d["miss"][r["difficulty"]]["pair_missed"] += 1
                else: d["miss"][r["difficulty"]]["not_selected"] += 1
res = {}
for key, d in out.items():
    q = lambda a, x: sorted(a)[int(x * (len(a) - 1))]
    res[key] = {"pred": d["pred"], "ooc": d["ooc"], "ooc_gold": d["ooc_gold"], "invalid": d["inv"], "invalid_truncated_code_variant": d["trunc"], "valid_but_not_gold": d["irrelevant_valid"],
                "prompt_tokens_median": st.median(d["ptok"]), "prompt_tokens_p10": q(d["ptok"], .1), "prompt_tokens_p90": q(d["ptok"], .9), "candidates_median": st.median(d["ncand"]), "candidates_min": min(d["ncand"]),
                "miss_by_difficulty": {df: {k: round(v / d["gold"][df], 4) for k, v in c.items()} for df, c in d["miss"].items()}}
    print(key, {k: v for k, v in res[key].items() if k != "miss_by_difficulty"})
    for df in ("Easy", "Medium", "Hard"):
        if df in res[key]["miss_by_difficulty"]: print("     ", df, res[key]["miss_by_difficulty"][df])
(Path(os.environ.get("EVAL_OUT", "output/experiment/revision/eval")) / "extra_analysis.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
