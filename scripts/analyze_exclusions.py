"""Why were questions of the 2,545-question pool excluded? Re-maps the whole pool to the curated graph.
Writes output/experiment/revision/eval/exclusion_analysis.json"""
from __future__ import annotations
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from swat_qa.retrieval import KGEntityViews
from swat_qa.text import normalize_param_code, safe_text

B = json.load(open("dataset/swat_qa_dataset_backup.json", encoding="utf-8"))
gid = {s["query_id"] for s in json.load(open("dataset/revision/swat_qa_golden_v2.json", encoding="utf-8"))}
V = KGEntityViews.from_kg(json.load(open("dataset/revision/swat_kg_v2.json", encoding="utf-8")))
codes = defaultdict(set)
for f, p in V.parameters: codes[p].add(f)
reason, bad, nb = Counter(), Counter(), Counter(); lev = defaultdict(Counter); qreason = Counter(); npairs = nbad = malformed = 0
allp, okp = set(), set(); v2ok = set(); L = defaultdict(lambda: defaultdict(list))
for s in B:
    rs = set(); b = 0
    for x in s["ground_truth_paths"]:
        npairs += 1; f0, p0 = safe_text(x.get("file")), safe_text(x.get("parameter"))
        t = V.canonicalize_tuple(f0, p0); k = (t.file, normalize_param_code(t.parameter))
        if f0 and p0 and k in V.parameters: allp.add(k); continue
        r = ("malformed record" if not (f0 and p0) else "file not in graph" if k[0] not in V.files else "code of another file" if k[1] in codes else "code not in graph")
        b += 1; nbad += 1; reason[r] += 1; rs.add(r); bad[(f0, p0)] += 1
    ok = b == 0; nb[b] += 1; g = "kept" if s["query_id"] in gid else "excluded"
    if ok: v2ok.add(s["query_id"])
    d = lev[s["difficulty"]]; d["pool"] += 1; d["kept446"] += g == "kept"; d["mappable_v2"] += ok
    L[g]["pairs"].append(len(s["ground_truth_paths"])); L[g]["files"].append(len({safe_text(x.get("file")) for x in s["ground_truth_paths"]})); L[g]["chars"].append(len(s["nl_query"])); L[g]["bad"].append(b)
    if g == "excluded": qreason[" + ".join(sorted(rs)) or "fully mappable to the curated graph"] += 1
print("pairs", npairs, "unmappable", nbad, f"{100*nbad/npairs:.1f}%", dict(reason)); print("unmappable pairs per question", sorted(nb.items()))
for d in ("Easy", "Medium", "Hard"): print(d, dict(lev[d]), f"kept {100*lev[d]['kept446']/lev[d]['pool']:.1f}%")
print("excluded questions by reason:", qreason.most_common())
for g in L: print(g, {k: round(sum(v)/len(v), 2) for k, v in L[g].items()}, len(L[g]["pairs"]))
print("fully mappable now", len(v2ok), "in 446", len(v2ok & gid), "446 but not mappable", len(gid - v2ok), "distinct valid pairs in pool", len(allp), "files", len({f for f, _ in allp}))
print("top unmappable:", bad.most_common(60))
ex = [s for s in B if s["query_id"] in v2ok - gid]; print("mappable, not in 446:", len(ex), Counter(s["difficulty"] for s in ex))
json.dump({"pairs": npairs, "unmappable": nbad, "reason_pairs": reason, "by_level": lev, "reason_questions": qreason, "unmappable_per_question": nb,
           "top_unmappable": [[*k, c] for k, c in bad.most_common(300)], "mappable_not_in_446": sorted(v2ok - gid)}, open("output/experiment/revision/eval/exclusion_analysis.json", "w"), ensure_ascii=False, indent=1)
