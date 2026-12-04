"""Precompute everything the file-layer variants need, so the LLM host needs no embedding model.

Outputs (dataset/revision/pack/):
  ranking.npz   order[int16 Q x P], score[float32 Q x P]  full parameter ranking by S~_P
                (sparse + 1.25*dense over ALL parameters + symbolic bonus)
  pack.json     query_ids, param keys, per-question file order by RRF(file text, max parameter
                evidence), and a static catalogue card for every file that owns parameters
"""
from __future__ import annotations

import html
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swat_qa.retrieval import SWATQAPredictor  # noqa: E402
from swat_qa.text import safe_text  # noqa: E402

OUT = Path("dataset/revision/pack")
MANUAL = Path("dataset/SWAT输入输出手册.md")
RRF_K = 60


def main() -> None:
    model = Path(os.environ.get("SWAT_EMBED_MODEL_PATH", "models/Qwen3-Embedding-0.6B"))
    P = SWATQAPredictor(kg_path=Path("dataset/revision/swat_kg_v2.json"), index_dir=Path("dataset/revision/kg_index"),
                        embed_model_path=model, retrieval_backend="dense")
    V = P.views
    samples = json.loads(Path("dataset/revision/swat_qa_golden_v2.json").read_text(encoding="utf-8"))
    qv_path = Path("output/experiment/revision/query_vectors.npz")
    if qv_path.exists():
        QV = np.load(qv_path)["v"]
    else:
        assert P._ensure_dense_encoder()
        QV = np.stack([P._encode_query_dense(s["nl_query"]) for s in samples]); np.savez_compressed(qv_path, v=QV)
    assert len(QV) == len(samples)

    pkeys = list(V.parameters); fnames = list(V.files)
    prow = {P._param_entity_id_to_key[i]: n for n, i in enumerate(P._param_dense_index.ids) if i in P._param_entity_id_to_key}
    frow = {P._file_entity_id_to_name[i]: n for n, i in enumerate(P._file_dense_index.ids) if i in P._file_entity_id_to_name}
    pe_rows = np.array([prow[k] for k in pkeys])
    owned = defaultdict(list)
    for k in pkeys:
        owned[k[0]].append(k)

    order = np.zeros((len(samples), len(pkeys)), dtype=np.int16)
    score = np.zeros((len(samples), len(pkeys)), dtype=np.float32)
    rrf_files = []
    for qi, (s, qv) in enumerate(zip(samples, QV)):
        q = s["nl_query"]; terms = P._build_query_terms(q)
        fs = P._file_index.score_terms(terms); ps = P._parameter_index.score_terms(terms)
        pd = (P._param_dense_index.embeddings @ qv)[pe_rows]; fd = P._file_dense_index.embeddings @ qv
        raw = np.array([ps.get(f"{k[0]}::{k[1]}", 0.0) + P._parameter_match_bonus(q, V.parameters[k]) for k in pkeys], dtype=np.float32) + 1.25 * pd
        idx = np.argsort(-raw, kind="stable")
        order[qi] = idx; score[qi] = raw[idx]
        text = {f: fs.get(f, 0.0) + 1.25 * (float(fd[frow[f]]) if f in frow else 0.0) + P._file_match_bonus(q, V.files[f]) for f in fnames}
        ev = defaultdict(float)
        for j in idx[:80]:
            f = pkeys[j][0]; ev[f] = max(ev[f], float(raw[j]))
        ev_full = {f: ev.get(f, 0.0) for f in fnames}
        fused = defaultdict(float)
        for sc in (text, ev_full):
            for r, (f, _) in enumerate(sorted(sc.items(), key=lambda x: -x[1]), 1):
                fused[f] += 1.0 / (RRF_K + r)
        rrf_files.append([f for f, _ in sorted(fused.items(), key=lambda x: -x[1]) if owned.get(f)])

    # static catalogue cards
    lines = MANUAL.read_text(encoding="utf-8").splitlines()
    table11 = {}
    for name, content in re.findall(r"<tr><td>([^<]{1,80})</td><td>([^<]{5,400})</td></tr>", "\n".join(lines[66:92])):
        for piece in re.split(r"\s+", re.sub(r"\(.*?\)|（.*?）", " ", html.unescape(name)).strip()):
            if piece:
                table11[V.canonicalize_file(piece)] = content.strip()
    cards = {}
    for f in fnames:
        if not owned.get(f):
            continue
        a = V.files[f].attributes
        procs = Counter()
        for k in owned[f]:
            pr = V.parameters[k].attributes.get("related_processes") or []
            for x in (pr if isinstance(pr, list) else [pr]):
                if safe_text(x):
                    procs[safe_text(x)] += 1
        desc = table11.get(f) or safe_text(a.get("description"))
        cards[f] = {
            "name": f,
            "type": "输出文件" if safe_text(a.get("category")) == "output" else "输入文件",
            "alias": (a.get("alias") or [""])[0],
            "description": desc[:90],
            "scale": safe_text(a.get("applicable_spatial_scale"))[:30],
            "processes": [p for p, _ in procs.most_common(6)],
            "n_parameters": len(owned[f]),
        }

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "ranking.npz", order=order, score=score)
    (OUT / "pack.json").write_text(json.dumps({
        "query_ids": [s["query_id"] for s in samples], "pkeys": [list(k) for k in pkeys],
        "rrf_files": rrf_files, "cards": cards, "rrf_k": RRF_K,
    }, ensure_ascii=False), encoding="utf-8")

    # sanity: candidate recall of the gated variant must match the experiment (0.746)
    from swat_qa.text import normalize_param_code
    hit = tot = 0
    for qi, s in enumerate(samples):
        gold = set()
        for p in s["ground_truth_paths"]:
            t = V.canonicalize_tuple(p["file"], p["parameter"]); gold.add((t.file, normalize_param_code(t.parameter)))
        keep = set(rrf_files[qi][:10]); c = []
        for j in order[qi]:
            if pkeys[j][0] in keep:
                c.append(pkeys[j])
                if len(c) == 50:
                    break
        hit += len(gold & set(c)); tot += len(gold)
    print("files with parameters:", len(cards), "| gated(10 files, top-50) candidate recall: %.4f" % (hit / tot))
    print("PACK_DONE")


if __name__ == "__main__":
    main()
