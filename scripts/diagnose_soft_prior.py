"""Soft file prior / hybrid allocation vs hard file-first cut (candidate recall only, no LLM)."""
import json, os, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swat_qa.retrieval import SWATQAPredictor
from swat_qa.text import normalize_param_code

model = Path(os.environ.get("SWAT_EMBED_MODEL_PATH", "models/Qwen3-Embedding-0.6B"))
P = SWATQAPredictor(kg_path=Path("dataset/revision/swat_kg_v2.json"), index_dir=Path("dataset/revision/kg_index"), embed_model_path=model, retrieval_backend="dense")
V = P.views
samples = json.loads(Path("dataset/revision/swat_qa_golden_v2.json").read_text(encoding="utf-8"))
QV = np.load("output/experiment/revision/query_vectors.npz")["v"]
pkeys = list(V.parameters); fnames = list(V.files)
prow = {P._param_entity_id_to_key[i]: n for n, i in enumerate(P._param_dense_index.ids) if i in P._param_entity_id_to_key}
frow = {P._file_entity_id_to_name[i]: n for n, i in enumerate(P._file_dense_index.ids) if i in P._file_entity_id_to_name}
file_of = defaultdict(list)
for k in pkeys: file_of[k[0]].append(k)

def base(s, qv):
    q = s["nl_query"]; terms = P._build_query_terms(q)
    fs = P._file_index.score_terms(terms); ps = P._parameter_index.score_terms(terms)
    pd = P._param_dense_index.embeddings @ qv; fd = P._file_dense_index.embeddings @ qv
    praw = {k: ps.get(f"{k[0]}::{k[1]}", 0.0) + 1.25 * float(pd[prow[k]]) + P._parameter_match_bonus(q, V.parameters[k]) for k in pkeys}
    top = sorted(praw.items(), key=lambda x: -x[1])
    fsc = {f: fs.get(f, 0.0) + 1.25 * (float(fd[frow[f]]) if f in frow else 0.0) + P._file_match_bonus(q, V.files[f]) for f in fnames}
    for k, sc in top[:80]: fsc[k[0]] += 0.4 * sc
    return praw, top, fsc

def variants(praw, top, fsc):
    out = {}
    order_f = [f for f, _ in sorted(fsc.items(), key=lambda x: -x[1])]
    out["Flat top-50"] = [k for k, _ in top[:50]]
    def quota(kf, kp):
        c = []
        for f in order_f[:kf]:
            c += [k for k, _ in sorted(((k, praw[k]) for k in file_of[f]), key=lambda x: -x[1])[:kp]]
        return c
    out["Hard hierarchy 10x5"] = quota(10, 5)
    for b in (0.05, 0.1, 0.2, 0.4):
        out[f"Soft prior: global top-50 by S_P + {b}*S_F"] = [k for k, _ in sorted(((k, praw[k] + b * fsc[k[0]]) for k in pkeys), key=lambda x: -x[1])[:50]]
    for kf, kp in ((5, 5), (10, 3), (5, 3)):
        h = quota(kf, kp); seen = set(h)
        fill = [k for k, _ in top if k not in seen][: 50 - len(h)]
        out[f"Hybrid: hierarchy {kf}x{kp} + flat fill to 50"] = h + fill
    return out

acc = defaultdict(lambda: defaultdict(float))
for s, qv in zip(samples, QV):
    gold = set()
    for p in s["ground_truth_paths"]:
        t = V.canonicalize_tuple(p["file"], p["parameter"]); gold.add((t.file, normalize_param_code(t.parameter)))
    for name, c in variants(*base(s, qv)).items():
        for grp in ("All", s["difficulty"], s["split"]):
            a = acc[(name, grp)]; a["g"] += len(gold); a["h"] += len(gold & set(c)); a["f"] += len({k[0] for k in c}); a["n"] += 1
names = list(variants(*base(samples[0], QV[0])))
print(f"{'candidate set (50 pairs)':46s}  All   Easy   Med   Hard | dev(21) test(425) | files")
for n in names:
    r = lambda g: acc[(n, g)]["h"] / acc[(n, g)]["g"]
    print(f"{n:46s} {r('All'):.3f} {r('Easy'):.3f} {r('Medium'):.3f} {r('Hard'):.3f} | {r('dev'):.3f}   {r('test'):.3f}    | {acc[(n,'All')]['f']/acc[(n,'All')]['n']:.1f}")

# --- tight budgets: does file-first help when only a few candidates fit? ---
acc2 = defaultdict(lambda: defaultdict(float))
grid = {10: [(2, 5), (5, 2)], 20: [(4, 5), (5, 4), (10, 2)], 30: [(6, 5), (10, 3)], 50: [(10, 5)], 80: [(10, 8), (16, 5)], 150: [(10, 15), (15, 10)]}
for s, qv in zip(samples, QV):
    gold = set()
    for p in s["ground_truth_paths"]:
        t = V.canonicalize_tuple(p["file"], p["parameter"]); gold.add((t.file, normalize_param_code(t.parameter)))
    praw, top, fsc = base(s, qv)
    order_f = [f for f, _ in sorted(fsc.items(), key=lambda x: -x[1])]
    for n, cfgs in grid.items():
        a = acc2[(n, "flat")]; a["g"] += len(gold); a["h"] += len(gold & {k for k, _ in top[:n]})
        for kf, kp in cfgs:
            c = set()
            for f in order_f[:kf]:
                c |= {k for k, _ in sorted(((k, praw[k]) for k in file_of[f]), key=lambda x: -x[1])[:kp]}
            a = acc2[(n, f"hier {kf}x{kp}")]; a["g"] += len(gold); a["h"] += len(gold & c)
print("candidate recall by budget:")
for n, cfgs in grid.items():
    print(f"  N={n:3d}: flat {acc2[(n,'flat')]['h']/acc2[(n,'flat')]['g']:.3f} | " + " | ".join(f"hier {kf}x{kp} {acc2[(n,f'hier {kf}x{kp}')]['h']/acc2[(n,f'hier {kf}x{kp}')]['g']:.3f}" for kf, kp in cfgs))
print("SOFT_DONE")
