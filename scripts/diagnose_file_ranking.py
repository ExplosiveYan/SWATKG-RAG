"""Which signal ranks the gold files best? (no LLM; reuses swat_qa scoring pieces)"""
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
cache = Path("output/experiment/revision/query_vectors.npz")
if cache.exists():
    QV = np.load(cache)["v"]
else:
    assert P._ensure_dense_encoder()
    QV = np.stack([P._encode_query_dense(s["nl_query"]) for s in samples]); cache.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(cache, v=QV)
pkeys = list(V.parameters); fnames = list(V.files)
prow = {P._param_entity_id_to_key[i]: n for n, i in enumerate(P._param_dense_index.ids) if i in P._param_entity_id_to_key}
frow = {P._file_entity_id_to_name[i]: n for n, i in enumerate(P._file_dense_index.ids) if i in P._file_entity_id_to_name}
nparams = defaultdict(int)
for f, _ in pkeys: nparams[f] += 1

def rankings(s, qv):
    q = s["nl_query"]; terms = P._build_query_terms(q)
    fs = P._file_index.score_terms(terms); ps = P._parameter_index.score_terms(terms)
    pd = P._param_dense_index.embeddings @ qv; fd = P._file_dense_index.embeddings @ qv
    praw = {k: ps.get(f"{k[0]}::{k[1]}", 0.0) + 1.25 * float(pd[prow[k]]) + P._parameter_match_bonus(q, V.parameters[k]) for k in pkeys}
    top = sorted(praw.items(), key=lambda x: -x[1])
    ftext = {f: fs.get(f, 0.0) + 1.25 * (float(fd[frow[f]]) if f in frow else 0.0) + P._file_match_bonus(q, V.files[f]) for f in fnames}
    agg = defaultdict(list)
    for k, sc in top[:80]: agg[k[0]].append(sc)
    out = {}
    out["file text only (sparse+dense+name bonus)"] = ftext
    out["file dense only"] = {f: (float(fd[frow[f]]) if f in frow else 0.0) for f in fnames}
    out["as implemented: text + 0.4*SUM(top-80 params)"] = {f: ftext[f] + 0.4 * sum(agg.get(f, [])) for f in fnames}
    out["text + 0.4*MAX param"] = {f: ftext[f] + 0.4 * max(agg.get(f, [0.0])) for f in fnames}
    out["param evidence only: MAX param score (= Flat's implied file order)"] = {f: max((sc for k, sc in praw.items() if k[0] == f), default=-9) for f in fnames}
    out["param evidence only: SUM(top-80 params)"] = {f: sum(agg.get(f, [])) for f in fnames}
    out["param evidence only: mean of top-3 params of the file"] = {f: float(np.mean(sorted((sc for k, sc in praw.items() if k[0] == f), reverse=True)[:3] or [-9])) for f in fnames}
    return out

acc = defaultdict(lambda: defaultdict(float)); big = defaultdict(list)
for s, qv in zip(samples, QV):
    gold_files = {V.canonicalize_file(p["file"]) for p in s["ground_truth_paths"]}
    for name, sc in rankings(s, qv).items():
        order = [f for f, _ in sorted(sc.items(), key=lambda x: -x[1])]
        for grp in ("All", s["difficulty"]):
            a = acc[(name, grp)]; a["g"] += len(gold_files)
            for K in (3, 5, 10, 15):
                a[K] += len(gold_files & set(order[:K]))
        big[name].append(np.mean([nparams[f] for f in order[:5]]))
print(f"{'file-ranking signal':66s} hit@3  hit@5  hit@10 hit@15 | @5 Easy  Med  Hard | avg #params of top-5 files")
for name in rankings(samples[0], QV[0]):
    a = acc[(name, "All")]
    print(f"{name:66s} {a[3]/a['g']:.3f}  {a[5]/a['g']:.3f}  {a[10]/a['g']:.3f}  {a[15]/a['g']:.3f} | {acc[(name,'Easy')][5]/acc[(name,'Easy')]['g']:.3f} {acc[(name,'Medium')][5]/acc[(name,'Medium')]['g']:.3f} {acc[(name,'Hard')][5]/acc[(name,'Hard')]['g']:.3f} | {np.mean(big[name]):.0f}")
print("mean #params per file in KG: %.0f; gold-file sizes: %s" % (np.mean(list(nparams.values())), sorted(((f, nparams[f]) for f in {V.canonicalize_file(p['file']) for s in samples for p in s['ground_truth_paths']}), key=lambda x: -x[1])))
print("FILERANK_DONE")
