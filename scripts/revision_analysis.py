"""Re-analysis of existing prediction logs for the Scientific Reports revision.

No LLM calls are made. Everything is recomputed from the saved JSONL predictions
in output/experiment/final and the knowledge graph swat_kg.json.

Usage:
    PYTHONPATH=. python scripts/revision_analysis.py --out output/experiment/revision
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from swat_qa.retrieval import KGEntityViews
from swat_qa.text import normalize_param_code, safe_text

FINAL = Path("output/experiment/final")
METHODS = {
    "LLM-only": FINAL / "llm_only_predictions_golden.jsonl",
    "Text-RAG": FINAL / "text_rag_predictions_golden.jsonl",
    "Flat Entity-RAG": FINAL / "ablation_flat_predictions.jsonl",
    "SWATKG-RAG": FINAL / "ablation_hierarchical_predictions.jsonl",
}


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def key(views, f, p):
    t = views.canonicalize_tuple(safe_text(f), safe_text(p))
    return (t.file, normalize_param_code(t.parameter))


def pair_set(views, items):
    out = set()
    for it in items or []:
        if isinstance(it, dict) and safe_text(it.get("file")) and safe_text(it.get("parameter")):
            out.add(key(views, it["file"], it["parameter"]))
    return out


def candidate_set(views, row):
    ctx = row.get("retrieval_context")
    if not isinstance(ctx, dict) or not ctx.get("candidates"):
        return None
    return pair_set(views, ctx["candidates"])


def metrics(records):
    tp = pr = gd = ftp = fgd = em = 0
    for g, p in records:
        tp += len(g & p); pr += len(p); gd += len(g)
        gf = {f for f, _ in g}; pf = {f for f, _ in p}
        ftp += len(gf & pf); fgd += len(gf)
        em += int(g == p)
    P = tp / pr if pr else 0.0
    R = tp / gd if gd else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    return {"precision": P, "recall": R, "f1": F, "file_hit_rate": ftp / fgd if fgd else 0.0,
            "exact_match": em / len(records) if records else 0.0, "n": len(records),
            "tp": tp, "pred": pr, "gold": gd, "em_count": em}


def classify(views, param_files, k, cands):
    f, p = k
    if f not in views.files:
        return "nonexistent_file"
    if k not in views.parameters:
        return "wrong_association" if p in param_files else "nonexistent_parameter"
    if cands is not None and k not in cands:
        return "valid_out_of_candidate"
    return "ok"


def bootstrap_diff(rows_a, rows_b, metric, n_boot=10000, seed=13):
    """Paired bootstrap over questions: metric(b) - metric(a)."""
    rng = random.Random(seed)
    n = len(rows_a)
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(metrics([rows_b[i] for i in idx])[metric] - metrics([rows_a[i] for i in idx])[metric])
    diffs.sort()
    point = metrics(rows_b)[metric] - metrics(rows_a)[metric]
    return {"diff": point, "ci95": [diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot) - 1]],
            "p_two_sided": 2 * min(sum(d <= 0 for d in diffs), sum(d >= 0 for d in diffs)) / n_boot}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", default="swat_kg.json")
    ap.add_argument("--dataset", default="dataset/swat_qa_dataset_golden.json")
    ap.add_argument("--out", default="output/experiment/revision")
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    kg = json.load(open(args.kg, encoding="utf-8"))
    views = KGEntityViews.from_kg(kg)
    param_files = defaultdict(set)
    for f, p in views.parameters:
        param_files[p].add(f)
    report = {}

    # ---- graph statistics -------------------------------------------------
    ents = kg.get("graph", {}).get("entities", [])
    rels = kg.get("graph", {}).get("relationships", [])
    report["graph"] = {
        "entities_by_type": Counter(e.get("type") for e in ents),
        "relations_by_type": Counter(r.get("type") for r in rels),
        "canonical_files": len(views.files),
        "canonical_file_parameter_pairs": len(views.parameters),
    }

    # ---- load predictions --------------------------------------------------
    data = {}
    for m, path in METHODS.items():
        rows = read_jsonl(path)
        rows.sort(key=lambda r: r["query_id"])
        data[m] = rows
    qids = [r["query_id"] for r in data["SWATKG-RAG"]]
    for m in METHODS:
        assert [r["query_id"] for r in data[m]] == qids, m

    # ---- gold coverage by graph -------------------------------------------
    gold_total = gold_in_graph = 0
    q_all_in_graph = 0
    for r in data["SWATKG-RAG"]:
        g = pair_set(views, r["gold_paths"])
        gold_total += len(g)
        inside = sum(k in views.parameters for k in g)
        gold_in_graph += inside
        q_all_in_graph += int(inside == len(g))
    report["gold_coverage"] = {"gold_pairs": gold_total, "gold_pairs_in_graph": gold_in_graph,
                               "fraction": gold_in_graph / gold_total, "questions_fully_in_graph": q_all_in_graph}

    # ---- structural hallucination (Eq. 35) and OCR (Eq. 36) -----------------
    halluc = {}
    for m, rows in data.items():
        cnt = Counter(); total = 0
        samples_invalid = samples_invalid_or_ocr = fully_invalid = 0
        empty = 0
        for r in rows:
            cands = candidate_set(views, r)
            preds = pair_set(views, r["predicted_paths"])
            total += len(preds)
            labels = [classify(views, param_files, k, cands) for k in preds]
            cnt.update(labels)
            inv = [l for l in labels if l in ("nonexistent_file", "nonexistent_parameter", "wrong_association")]
            samples_invalid += int(bool(inv))
            samples_invalid_or_ocr += int(any(l != "ok" for l in labels))
            fully_invalid += int(bool(preds) and len(inv) == len(preds))
            empty += int(not preds)
        n_inv = cnt["nonexistent_file"] + cnt["nonexistent_parameter"] + cnt["wrong_association"]
        halluc[m] = {
            "predicted_pairs_dedup": total, **dict(cnt),
            "graph_invalid": n_inv, "SHR_eq35": n_inv / total,
            "OCR_eq36": cnt["valid_out_of_candidate"] / total,
            "samples_with_graph_invalid": samples_invalid, "sample_rate_eq35": samples_invalid / len(rows),
            "samples_with_invalid_or_ocr": samples_invalid_or_ocr,
            "fully_invalid_samples": fully_invalid, "empty_predictions": empty,
        }
    report["hallucination"] = halluc

    # ---- task metrics recomputed + post-hoc filters --------------------------
    rec = {}
    post = {}
    for m, rows in data.items():
        recs = [(pair_set(views, r["gold_paths"]), pair_set(views, r["predicted_paths"])) for r in rows]
        rec[m] = recs
        entry = {"as_reported": metrics(recs)}
        entry["graph_valid_filter"] = metrics([(g, {k for k in p if k in views.parameters}) for g, p in recs])
        if m in ("Flat Entity-RAG", "SWATKG-RAG"):
            filt = []
            ocr_total = ocr_gold = 0
            for r, (g, p) in zip(rows, recs):
                c = candidate_set(views, r) or set()
                filt.append((g, p & c))
                ocr = {k for k in p if k in views.parameters and k not in c}
                ocr_total += len(ocr); ocr_gold += len(ocr & g)
            entry["candidate_filter"] = metrics(filt)
            entry["out_of_candidate_valid_pairs"] = ocr_total
            entry["out_of_candidate_valid_pairs_that_are_gold"] = ocr_gold
        post[m] = entry
    report["task_metrics"] = post

    # ---- per-difficulty metrics -------------------------------------------
    diff_of = {r["query_id"]: r["difficulty"] for r in data["SWATKG-RAG"]}
    report["by_difficulty"] = {
        m: {d: metrics([x for q, x in zip(qids, rec[m]) if diff_of[q] == d]) for d in ("Easy", "Medium", "Hard")}
        for m in METHODS
    }

    # ---- paired bootstrap: SWATKG vs flat, flat vs text, etc -----------------
    boots = {}
    pairs = [("Flat Entity-RAG", "SWATKG-RAG"), ("Text-RAG", "SWATKG-RAG"), ("LLM-only", "SWATKG-RAG"),
             ("Text-RAG", "Flat Entity-RAG")]
    for a, b in pairs:
        boots[f"{b} - {a}"] = {mt: bootstrap_diff(rec[a], rec[b], mt, args.n_boot)
                               for mt in ("f1", "precision", "recall", "exact_match")}
    for d in ("Easy", "Medium", "Hard"):
        ra = [x for q, x in zip(qids, rec["Flat Entity-RAG"]) if diff_of[q] == d]
        rb = [x for q, x in zip(qids, rec["SWATKG-RAG"]) if diff_of[q] == d]
        boots[f"SWATKG-RAG - Flat Entity-RAG [{d}]"] = {"f1": bootstrap_diff(ra, rb, "f1", args.n_boot)}
    # exact-match discordant pairs (McNemar counts)
    b_only = sum(int(gb == pb and not ga == pa) for (ga, pa), (gb, pb) in zip(rec["Flat Entity-RAG"], rec["SWATKG-RAG"]))
    a_only = sum(int(ga == pa and not gb == pb) for (ga, pa), (gb, pb) in zip(rec["Flat Entity-RAG"], rec["SWATKG-RAG"]))
    boots["exact_match_discordant"] = {"SWATKG_only_correct": b_only, "Flat_only_correct": a_only}
    report["paired_bootstrap"] = boots

    # ---- missed-gold attribution -------------------------------------------
    attrib = {}
    examples = []
    for m in ("Flat Entity-RAG", "SWATKG-RAG"):
        tab = defaultdict(Counter)
        for r in data[m]:
            d = r["difficulty"]
            g = pair_set(views, r["gold_paths"]); p = pair_set(views, r["predicted_paths"])
            c = candidate_set(views, r) or set()
            shortlist = [views.canonicalize_file(x["file"]) for x in r["retrieval_context"].get("file_scores", [])]
            cand_files = {f for f, _ in c}
            for k in g - p:
                if k not in views.parameters:
                    reason = "gold_not_in_graph"
                elif k in c:
                    reason = "in_candidates_not_selected"
                elif m == "SWATKG-RAG" and k[0] not in cand_files:
                    reason = "file_not_shortlisted"
                elif m == "SWATKG-RAG":
                    reason = "file_shortlisted_param_below_cutoff"
                else:
                    reason = "not_retrieved"
                tab[d][reason] += 1
                tab["All"][reason] += 1
                if m == "SWATKG-RAG" and reason == "file_not_shortlisted" and d != "Easy" and len(examples) < 5:
                    rank = shortlist.index(k[0]) + 1 if k[0] in shortlist else f">{len(shortlist)}"
                    examples.append({"query_id": r["query_id"], "difficulty": d, "query": r["query"],
                                     "missed_gold": k, "gold_file_rank": rank, "shortlist": shortlist})
        attrib[m] = {d: dict(v) for d, v in tab.items()}
    report["missed_gold_attribution"] = attrib
    report["missed_gold_examples"] = examples

    # ---- evidence budget -------------------------------------------------------
    budget = {}
    for m in ("Flat Entity-RAG", "SWATKG-RAG", "LLM-only"):
        cc = [r["retrieval_context"]["candidate_count"] for r in data[m]]
        tk = [r["retrieval_context"]["estimated_token_count"] for r in data[m]]
        files = [len({f for f, _ in (candidate_set(views, r) or set())}) for r in data[m]]
        budget[m] = {"candidate_pairs_median": statistics.median(cc), "candidate_pairs_min": min(cc),
                     "candidate_pairs_max": max(cc), "est_tokens_median": statistics.median(tk),
                     "est_tokens_iqr": statistics.quantiles(tk, n=4) if len(set(tk)) > 1 else [tk[0]] * 3,
                     "distinct_files_median": statistics.median(files)}
    tr = data["Text-RAG"]
    nchunks = [len(r.get("retrieved_chunks") or []) for r in tr]
    budget["Text-RAG"] = {"chunks_median": statistics.median(nchunks)}
    report["evidence_budget"] = budget

    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        return o
    (out / "revision_analysis.json").write_text(json.dumps(conv(report), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(conv(report), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
