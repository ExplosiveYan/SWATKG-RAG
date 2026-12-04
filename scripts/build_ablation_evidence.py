"""Precompute candidate evidence for the entity-retrieval ablations (no LLM, no embedding model:
query vectors are cached). One JSON per configuration, same format as run_revision's evidence cache.

Components switched off one at a time (budget N=50), a score-ordered prompt variant, and a budget sweep.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from swat_qa.retrieval import SWATQAPredictor
from swat_qa.text import normalize_param_code, tokenize_text

KG = Path("dataset/revision/swat_kg_v2.json"); IDX = Path("dataset/revision/kg_index"); OUT = Path("dataset/revision/ablation")
samples = json.loads(Path("dataset/revision/swat_qa_golden_v2.json").read_text(encoding="utf-8"))
QV = {s["nl_query"]: v for s, v in zip(samples, np.load("output/experiment/revision/query_vectors.npz")["v"])}

def predictor(backend="dense"):
    P = SWATQAPredictor(kg_path=KG, index_dir=IDX, embed_model_path=Path("/nonexistent"), retrieval_backend=backend)
    if backend == "dense":
        P._load_dense_indices() if P._param_dense_index is None else None
        assert P._param_dense_index is not None and P._file_dense_index is not None
        P._encode_query_dense = lambda q: QV[q]
    return P

def ordered_context(P, r):
    ents = []
    for f, _ in r.file_scores:
        rec = P.views.files.get(f)
        if rec is not None:
            ents.append({"type": "File", "id": rec.entity_id, "name": rec.name, "alias": rec.attributes.get("alias", []), "description": rec.attributes.get("description")})
    for c in r.candidates:  # already sorted by score
        rec = P.views.parameters.get((c.file, normalize_param_code(c.parameter)))
        if rec is not None:
            ents.append({"type": "Parameter", "id": rec.entity_id, "file": rec.file_name, "parameter": rec.code, "full_name": rec.attributes.get("full_name"),
                         "description": rec.attributes.get("description"), "related_processes": rec.attributes.get("related_processes", [])})
    return json.dumps(ents, ensure_ascii=False, indent=2)

def build(label, P, n, ordered=False):
    ev = {}; hit = tot = nf = nc = 0
    for s in samples:
        r = P.retrieve(query=s["nl_query"], top_k_files=n // 5, top_k_params_per_file=5, retrieval_strategy="flat")
        ev[s["query_id"]] = {"context": ordered_context(P, r) if ordered else P._build_llm_context(r),
                             "candidates": [{"file": c.file, "parameter": c.parameter, "score": round(float(c.score), 6)} for c in r.candidates],
                             "file_scores": [{"file": f, "score": round(float(sc), 6)} for f, sc in r.file_scores]}
        gold = set()
        for p in s["ground_truth_paths"]:
            t = P.views.canonicalize_tuple(p["file"], p["parameter"]); gold.add((t.file, normalize_param_code(t.parameter)))
        cand = {(c.file, normalize_param_code(c.parameter)) for c in r.candidates}
        hit += len(gold & cand); tot += len(gold); nf += len({c.file for c in r.candidates}); nc += len(cand)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{label}.json").write_text(json.dumps(ev, ensure_ascii=False), encoding="utf-8")
    row = {"label": label, "n": n, "candidate_recall": round(hit / tot, 4), "avg_candidates": round(nc / len(samples), 2), "avg_files": round(nf / len(samples), 2),
           "avg_context_chars": round(sum(len(e["context"]) for e in ev.values()) / len(ev))}
    print(row, flush=True); return row

rows = []
P = predictor()
rows.append(build("full-n50", P, 50))
rows.append(build("ordered-n50", P, 50, ordered=True))
for n in (10, 20, 30, 80, 100):
    rows.append(build(f"full-n{n}", P, n))
rows.append(build("nodense-n50", predictor("sparse"), 50))
P = predictor(); P._parameter_index.score_terms = lambda t: {}; P._file_index.score_terms = lambda t: {}
rows.append(build("nosparse-n50", P, 50))
P = predictor(); P._parameter_match_bonus = lambda q, r: 0.0; P._file_match_bonus = lambda q, r: 0.0
rows.append(build("nobonus-n50", P, 50))
P = predictor(); P._build_query_terms = lambda q: tokenize_text(q)
rows.append(build("noexpansion-n50", P, 50))
P = predictor("sparse"); P._parameter_match_bonus = lambda q, r: 0.0; P._file_match_bonus = lambda q, r: 0.0
rows.append(build("sparseonly-n50", P, 50))
P = predictor(); P._parameter_index.score_terms = lambda t: {}; P._file_index.score_terms = lambda t: {}; P._parameter_match_bonus = lambda q, r: 0.0; P._file_match_bonus = lambda q, r: 0.0
rows.append(build("denseonly-n50", P, 50))
(OUT / "retrieval_level.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
