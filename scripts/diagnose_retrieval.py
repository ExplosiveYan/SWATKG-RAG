"""Retrieval-only diagnosis of Flat Entity-RAG vs hierarchical retrieval (no LLM calls).

Re-implements the scoring of swat_qa.retrieval outside the module (the module itself is left
untouched) so that individual design choices can be switched on and off:

  dense     'trunc' = dense similarity only for the global top-160 parameters / top-3Kf files
                      (as implemented);  'full' = dense similarity for every entity
  agg       how parameter evidence is propagated to a file: 'sum' (as implemented),
            'max', 'top3' (mean of the 3 best parameters of the file)
  alloc     'quota'  = top-Kp parameters of every selected file (as implemented)
            'pooled' = all parameters of the selected files, global top-N by S_P + beta*S_F

Outputs candidate recall / purity by difficulty and the gold-file hit rate of the file shortlist.
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swat_qa.group_client import _load_dotenv  # noqa: E402
from swat_qa.retrieval import SWATQAPredictor  # noqa: E402
from swat_qa.text import normalize_param_code  # noqa: E402

_load_dotenv()
KG = Path("dataset/revision/swat_kg_v2.json")
IDX = Path("dataset/revision/kg_index")
DATA = Path("dataset/revision/swat_qa_golden_v2.json")
OUT = Path("output/experiment/revision/retrieval_diagnosis.json")
N_BUDGET = 50


def main() -> None:
    model = Path(os.environ.get("SWAT_EMBED_MODEL_PATH", "models/Qwen3-Embedding-0.6B"))
    P = SWATQAPredictor(kg_path=KG, index_dir=IDX, embed_model_path=model, retrieval_backend="dense")
    assert P._ensure_dense_encoder(), "dense encoder unavailable"
    V = P.views
    samples = json.loads(DATA.read_text(encoding="utf-8"))
    if len(sys.argv) > 1:
        samples = samples[: int(sys.argv[1])]

    pkeys = list(V.parameters)
    fnames = list(V.files)
    pid2key = P._param_entity_id_to_key
    fid2name = P._file_entity_id_to_name
    p_rows = {pid2key[i]: n for n, i in enumerate(P._param_dense_index.ids) if i in pid2key}
    f_rows = {fid2name[i]: n for n, i in enumerate(P._file_dense_index.ids) if i in fid2name}
    PE, FE = P._param_dense_index.embeddings, P._file_dense_index.embeddings
    file_of = defaultdict(list)
    for k in pkeys:
        file_of[k[0]].append(k)
    for f in file_of:  # same tie-breaking order as the module (parameters sorted by code)
        file_of[f].sort(key=lambda k: V.parameters[k].code)

    feats = []
    for s in samples:
        q = s["nl_query"]
        terms = P._build_query_terms(q)
        fs = P._file_index.score_terms(terms)
        ps = P._parameter_index.score_terms(terms)
        qv = P._encode_query_dense(q)
        pd_full = PE @ qv
        fd_full = FE @ qv
        feats.append({
            "p_sparse": {k: ps.get(f"{k[0]}::{k[1]}", 0.0) for k in pkeys},
            "p_dense": {k: float(pd_full[p_rows[k]]) if k in p_rows else 0.0 for k in pkeys},
            "p_bonus": {k: P._parameter_match_bonus(q, V.parameters[k]) for k in pkeys},
            "f_sparse": {f: fs.get(f, 0.0) for f in fnames},
            "f_dense": {f: float(fd_full[f_rows[f]]) if f in f_rows else 0.0 for f in fnames},
            "f_bonus": {f: P._file_match_bonus(q, V.files[f]) for f in fnames},
        })

    def trunc(d, k):
        top = sorted(d.items(), key=lambda x: -x[1])[:k]
        return dict(top)

    stats = defaultdict(int)

    def retrieve(ft, mode, kf=10, kp=5, dense="trunc", agg="sum", alloc="quota", beta=0.1, alpha=0.4, pool=80, n=N_BUDGET, pad=True):
        pden = trunc(ft["p_dense"], pool * 2) if dense == "trunc" else ft["p_dense"]
        fden = trunc(ft["f_dense"], kf * 3) if dense == "trunc" else ft["f_dense"]
        pscore, praw = {}, {}
        for k in pkeys:
            sc = ft["p_sparse"][k] + 1.25 * pden.get(k, 0.0) + ft["p_bonus"][k]
            praw[k] = sc
            if sc > 0:
                pscore[k] = sc
        ranked = sorted(pscore.items(), key=lambda x: -x[1])
        if mode == "flat":
            return [k for k, _ in ranked[:n]], None
        fscore = {f: ft["f_sparse"][f] + 1.25 * fden.get(f, 0.0) + ft["f_bonus"][f] for f in fnames}
        per_file = defaultdict(list)
        for k, sc in ranked[:pool]:
            per_file[k[0]].append(sc)
        for f, lst in per_file.items():
            if agg == "sum":
                g = sum(lst)
            elif agg == "max":
                g = max(lst)
            else:
                g = float(np.mean(sorted(lst, reverse=True)[:3]))
            fscore[f] += alpha * g
        sel = [f for f, _ in sorted(fscore.items(), key=lambda x: -x[1])[:kf]]
        if alloc == "quota":
            cands = []
            for f in sel:
                # as implemented: a parameter with no query evidence at all (praw == 0) still
                # enters through the constant beta*S_F term and fills the per-file quota
                pool_f = file_of[f] if pad else [k for k in file_of[f] if k in pscore]
                local = sorted(((k, praw[k] + beta * fscore[f]) for k in pool_f if praw[k] + beta * fscore[f] > 0), key=lambda x: -x[1])
                cands += [k for k, _ in local[:kp]]
                stats["quota_slots"] += min(kp, len(local))
                stats["zero_evidence_fill"] += sum(1 for k, _ in local[:kp] if praw[k] <= 0)
            return cands, sel
        pooled = sorted(((k, pscore[k] + beta * fscore[k[0]]) for f in sel for k in file_of[f] if k in pscore), key=lambda x: -x[1])
        return [k for k, _ in pooled[:n]], sel

    # sanity: the re-implementation must reproduce the module for the two shipped settings
    for s, ft in list(zip(samples, feats))[:25]:
        for mode, strat in (("flat", "flat"), ("hier", "hierarchical")):
            ref = P.retrieve(query=s["nl_query"], top_k_files=10, top_k_params_per_file=5, retrieval_strategy=strat)
            ref_set = {(c.file, normalize_param_code(c.parameter)) for c in ref.candidates}
            mine, _ = retrieve(ft, mode)
            assert set(mine) == ref_set, (s["query_id"], mode, len(set(mine) ^ ref_set))

    variants = {
        "Flat top-50 (as implemented)": dict(mode="flat"),
        "Hier 10x5 quota (as implemented)": dict(mode="hier", kf=10, kp=5),
        "Hier 5x10 quota": dict(mode="hier", kf=5, kp=10),
        "Hier 5x8 quota (paper text)": dict(mode="hier", kf=5, kp=8),
        "Hier 10x5 quota, no zero-evidence fill": dict(mode="hier", kf=10, kp=5, pad=False),
        "Hier 10x5 quota + full dense": dict(mode="hier", kf=10, kp=5, dense="full"),
        "Hier 5x10 quota + full dense": dict(mode="hier", kf=5, kp=10, dense="full"),
        "Flat top-50 + full dense": dict(mode="flat", dense="full"),
        "Hier Kf=10 pooled-50 (sum)": dict(mode="hier", kf=10, alloc="pooled", dense="full"),
        "Hier Kf=5 pooled-50 (sum)": dict(mode="hier", kf=5, alloc="pooled", dense="full"),
        "Hier Kf=3 pooled-50 (sum)": dict(mode="hier", kf=3, alloc="pooled", dense="full"),
        "Hier Kf=5 pooled-50 (max)": dict(mode="hier", kf=5, alloc="pooled", dense="full", agg="max"),
        "Hier Kf=5 pooled-50 (top3)": dict(mode="hier", kf=5, alloc="pooled", dense="full", agg="top3"),
        "Hier Kf=3 pooled-50 (top3)": dict(mode="hier", kf=3, alloc="pooled", dense="full", agg="top3"),
        "Hier Kf=5 pooled-50 (top3, beta=0.3)": dict(mode="hier", kf=5, alloc="pooled", dense="full", agg="top3", beta=0.3),
        "Hier Kf=10 pooled-50 (top3)": dict(mode="hier", kf=10, alloc="pooled", dense="full", agg="top3"),
    }
    report = {}
    stats.clear()
    for s_, ft_ in zip(samples, feats):
        retrieve(ft_, "hier")
    print("as-implemented hier 10x5: %d of %d candidate slots (%.1f%%) are zero-evidence fillers; dense-truncated" % (
        stats["zero_evidence_fill"], stats["quota_slots"], 100 * stats["zero_evidence_fill"] / max(stats["quota_slots"], 1)))
    n_nodense = n_slots = 0
    for ft_ in feats:
        top160 = set(k for k, _ in sorted(ft_["p_dense"].items(), key=lambda x: -x[1])[:160])
        c_, _ = retrieve(ft_, "hier")
        n_slots += len(c_); n_nodense += sum(1 for k in c_ if k not in top160)
    print("as-implemented hier 10x5: %d of %d candidates (%.1f%%) were ranked without any dense score (outside global top-160)" % (n_nodense, n_slots, 100 * n_nodense / n_slots))
    for name, cfg in variants.items():
        cfg = dict(cfg); mode = cfg.pop("mode")
        acc = defaultdict(lambda: defaultdict(float))
        for s, ft in zip(samples, feats):
            gold = set()
            for p in s["ground_truth_paths"]:
                t = V.canonicalize_tuple(p["file"], p["parameter"])
                gold.add((t.file, normalize_param_code(t.parameter)))
            cands, sel = retrieve(ft, mode, **cfg)
            cset = set(cands)
            gfiles = {f for f, _ in gold}
            cfiles = set(sel) if sel is not None else {f for f, _ in cset}
            for grp in ("All", s["difficulty"], "split:" + s.get("split", "?")):
                a = acc[grp]
                a["gold"] += len(gold); a["hit"] += len(gold & cset); a["cand"] += len(cset); a["n"] += 1
                a["gfiles"] += len(gfiles); a["gfile_hit"] += len(gfiles & cfiles)
                a["miss_file"] += sum(1 for g in gold - cset if g[0] not in cfiles)
                a["miss_cut"] += sum(1 for g in gold - cset if g[0] in cfiles)
                a["nfiles"] += len({f for f, _ in cset})
        report[name] = {grp: {"cand_recall": round(a["hit"] / a["gold"], 4), "cand_purity": round(a["hit"] / max(a["cand"], 1), 4),
                              "gold_file_hit": round(a["gfile_hit"] / a["gfiles"], 4), "avg_cands": round(a["cand"] / a["n"], 1),
                              "avg_files_in_cands": round(a["nfiles"] / a["n"], 1),
                              "missed_file_out": int(a["miss_file"]), "missed_cut_in_file": int(a["miss_cut"])}
                        for grp, a in acc.items()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{'variant':40s} {'All':>6s} {'Easy':>6s} {'Med':>6s} {'Hard':>6s} {'dev':>6s} | purity fileHit cands files | missFile missCut")
    for name, r in report.items():
        a = r["All"]
        print(f"{name:40s} {a['cand_recall']:6.3f} {r['Easy']['cand_recall']:6.3f} {r['Medium']['cand_recall']:6.3f} {r['Hard']['cand_recall']:6.3f} {r.get('split:dev', {}).get('cand_recall', 0):6.3f} | "
              f"{a['cand_purity']:.3f}  {a['gold_file_hit']:.3f}  {a['avg_cands']:5.1f} {a['avg_files_in_cands']:4.1f} | {a['missed_file_out']:5d} {a['missed_cut_in_file']:6d}")
    # how concentrated are gold answers?
    per_q_files = [len({p["file"] for p in s["ground_truth_paths"]}) for s in samples]
    per_file_pairs = [n for s in samples for n in __import__("collections").Counter(p["file"] for p in s["ground_truth_paths"]).values()]
    print("gold files per question: mean %.2f, max %d; gold pairs per gold file: mean %.2f, >5: %d of %d (%.1f%% of gold pairs in such files)" % (
        np.mean(per_q_files), max(per_q_files), np.mean(per_file_pairs), sum(n > 5 for n in per_file_pairs), len(per_file_pairs),
        100 * sum(n for n in per_file_pairs if n > 5) / sum(per_file_pairs)))
    print("DIAG_DONE")


if __name__ == "__main__":
    main()
