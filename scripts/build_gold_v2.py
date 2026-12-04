"""Rebuild the 446-question evaluation set from the expert-verified source answers.

The earlier `filter_golden_dataset.py` rewrote file names through a normalisation table that
folded the input files .sub/.hru into OUTPUT.SUB/OUTPUT.HRU. Here the original answers
(dataset/swat_qa_dataset_backup.json) are re-canonicalised against KG v2 with the fixed rules.

Split: the first 100 questions of the evaluation set (in file order) were written by domain experts
("dev"); the remaining 346 were generated from manual sections and expert-verified ("test").
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from swat_qa.retrieval import KGEntityViews
from swat_qa.text import normalize_param_code

OUT = Path("dataset/revision/swat_qa_golden_v2.json")


def main() -> None:
    views = KGEntityViews.from_kg(json.load(open("dataset/revision/swat_kg_v2.json", encoding="utf-8")))
    backup = {s["query_id"]: s for s in json.load(open("dataset/swat_qa_dataset_backup.json", encoding="utf-8"))}
    old = json.load(open("dataset/swat_qa_dataset_golden.json", encoding="utf-8"))
    stats = Counter(); out = []; not_in_graph = []
    for idx, item in enumerate(old):
        src = backup[item["query_id"]]
        seen, paths = set(), []
        for p in src["ground_truth_paths"]:
            t = views.canonicalize_tuple(p["file"], p["parameter"])
            k = (t.file, normalize_param_code(t.parameter))
            if k in seen:
                continue
            seen.add(k)
            in_graph = k in views.parameters
            stats["gold_pairs"] += 1; stats["gold_pairs_in_graph"] += int(in_graph)
            if not in_graph:
                not_in_graph.append({"query_id": item["query_id"], "file": t.file, "parameter": t.parameter})
            paths.append({"file": t.file, "parameter": t.parameter})
        split = "dev" if idx < 100 else "test"  # first 100 questions are expert-written
        stats[f"split_{split}"] += 1
        out.append({"query_id": item["query_id"], "nl_query": src["nl_query"], "difficulty": src["difficulty"],
                    "split": split, "ground_truth_paths": paths})
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    report = {"questions": len(out), **stats, "difficulty": Counter(s["difficulty"] for s in out),
              "gold_files": Counter(p["file"] for s in out for p in s["ground_truth_paths"]).most_common(),
              "gold_pairs_not_in_graph": not_in_graph}
    (OUT.parent / "golden_v2_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "gold_pairs_not_in_graph"}, ensure_ascii=False))
    print("not in graph:", Counter((x["file"], x["parameter"]) for x in not_in_graph).most_common(20))


if __name__ == "__main__":
    main()
