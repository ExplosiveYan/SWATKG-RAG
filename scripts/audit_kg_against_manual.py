"""Audit the SWAT knowledge graph and graph-rejected predictions against the manual.

Census (not a sample) of every FILE_HAS_PARAMETER edge:
  A  parameter code is a table variable name inside the manual section of its file
  B  code occurs in running text of that section (not as a table variable)
  C  code occurs elsewhere in the manual only
  D  code occurs nowhere in the manual
Coverage: table variable names of each file section that are missing from the graph.
Rejected predictions: every graph-invalid predicted pair is re-checked the same way.

Outputs CSV sheets for human sign-off under output/experiment/revision/audit/.
"""
from __future__ import annotations

import csv
import html
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from swat_qa.retrieval import KGEntityViews
from swat_qa.text import normalize_param_code, safe_text

MANUAL = Path("dataset/SWAT输入输出手册.md")
OUT = Path("output/experiment/revision/audit")
FINAL = Path("output/experiment/final")

# canonical graph file -> list of heading regexes that open its manual section(s)
CHAPTER = r"^# 第.{1,4}章"
SECTION = r"^# 第.{1,3}节"
FILE_SECTIONS = {
    ".FIG": [("chapter", "流域配置")],
    "FILE.CIO": [("chapter", r"FILE\.CIO")],
    ".BSN": [("chapter", r"\.BSN")],
    ".SUB": [("chapter", r"\.SUB")],
    ".PCP": [("chapter", r"\.PCP")],
    ".TMP": [("chapter", r"\.TMP")],
    ".SLR": [("chapter", r"\.SLR")],
    ".WND": [("chapter", r"\.WND")],
    ".HMD": [("chapter", r"\.HMD")],
    ".PET": [("chapter", r"\.PET")],
    ".WGN": [("chapter", r"\.WGN")],
    ".CST": [("chapter", r"\.CST")],
    "CROP.DAT": [("chapter", r"CROP\.DAT")],
    "TILL.DAT": [("chapter", r"TILL\.DAT")],
    "PEST.DAT": [("chapter", r"PEST\.DAT")],
    "FERT.DAT": [("chapter", r"FERT\.DAT")],
    "URBAN.DAT": [("chapter", r"URBAN\.DAT")],
    ".HRU": [("chapter", r"\. ?HRU")],
    ".MGT": [("chapter", r"\.MGT")],
    ".WUS": [("chapter", r"\.WUS")],
    ".SOL": [("chapter", r"\.SOL")],
    ".CHM": [("chapter", r"\.CHM")],
    ".GW": [("chapter", r"\.GW")],
    ".RTE": [("chapter", r"\.RTE")],
    ".WWQ": [("chapter", r"\.WWQ")],
    ".SWQ": [("chapter", r"\.SWQ")],
    ".PND": [("chapter", r"\. ?PND")],
    ".RES": [("chapter", r"\.RES")],
    ".LWQ": [("chapter", r"\.LWQ")],
    ".OPS": [("chapter", r"\.OPS")],
    "SEPTWQ.DAT": [("chapter", r"SEPTWQ\.DAT")],
    ".SEP": [("chapter", r"数据:\.SEP")],
    "ATMO.ATM": [("chapter", r"ATMO")],
    "LUP.DAT": [("chapter", r"LUP\.DAT")],
    "RECHOUR.DAT": [("section", r"rechour\.dat")],
    "RECDAY.DAT": [("section", r"recday\.dat")],
    "RECMON.DAT": [("section", r"recmon\.dat")],
    "RECYEAR.DAT": [("section", r"recyear\.dat")],
    "RECCNST.DAT": [("section", r"reccnst\.dat")],
    "INPUT.STD": [("section", r"input\. ?std")],
    "OUTPUT.STD": [("section", r"output\. ?std")],
    "OUTPUT.HRU": [("section", r"output\. ?hru")],
    "OUTPUT.SUB": [("section", r"output\. ?sub")],
    "OUTPUT.RCH": [("section", r"output\. ?rch")],
    "OUTPUT.WTR": [("section", r"output\. ?wtr")],
    "OUTPUT.RSV": [("section", r"output\. ?rsv")],
    "OUTPUT.SED": [("section", r"output\. ?sed")],
}


def squash(code: str) -> str:
    """Loose form for matching: uppercase, drop whitespace, unify brackets/sub-scripts."""
    s = html.unescape(code).upper()
    s = s.replace("（", "(").replace("）", ")").replace("，", ",").replace("＿", "_")
    s = re.sub(r"\$|\\MATHRM|\\TEXT|\{|\}|\\_", lambda m: "_" if m.group(0) == "\\_" else "", s)
    s = re.sub(r"\s+", "", s)
    return s


def bare(code: str) -> str:
    """Even looser: strip index suffixes such as (1), (LAYER#), (MON) and punctuation."""
    s = squash(code)
    s = re.sub(r"\([^)]*\)", "", s)
    return re.sub(r"[^A-Z0-9]", "", s)


def load_sections(lines):
    chapters = [i for i, l in enumerate(lines) if re.match(CHAPTER, l)]
    sections = [i for i, l in enumerate(lines) if re.match(SECTION, l)]
    bounds = {}
    for name, specs in FILE_SECTIONS.items():
        spans = []
        for level, pat in specs:
            heads = chapters if level == "chapter" else sections
            stops = sorted(set(chapters) | (set(sections) if level == "section" else set()))
            for h in heads:
                if h < chapters[1] and level == "chapter":
                    continue  # chapter 1 is the overview
                if re.search(pat, lines[h], flags=re.I):
                    end = next((s for s in stops if s > h), len(lines))
                    spans.append((h, end))
        bounds[name] = spans
    return bounds


TD_FIRST = re.compile(r"<tr>\s*<td[^>]*>(.*?)</td>", flags=re.S)
TAG = re.compile(r"<[^>]+>")


def table_variables(text: str):
    out = set()
    for cell in TD_FIRST.findall(text):
        raw = TAG.sub("", cell).strip()
        if not raw or len(raw) > 60:
            continue
        for piece in re.split(r"[,，、/;；]|\s{2,}", raw):
            piece = piece.strip()
            if re.search(r"[A-Za-z]", piece) and not re.search(r"[一-鿿]", piece):
                out.add(piece)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = MANUAL.read_text(encoding="utf-8").splitlines()
    full_sq = squash("\n".join(lines))
    full_bare_tokens = None
    bounds = load_sections(lines)

    kg = json.load(open("swat_kg.json", encoding="utf-8"))
    views = KGEntityViews.from_kg(kg)

    sec_text, sec_sq, sec_vars_sq, sec_vars_bare, sec_vars_raw = {}, {}, {}, {}, {}
    for f, spans in bounds.items():
        txt = "\n".join("\n".join(lines[a:b]) for a, b in spans)
        sec_text[f] = txt
        sec_sq[f] = squash(TAG.sub(" ", txt))
        raw_vars = table_variables(txt)
        sec_vars_raw[f] = raw_vars
        sec_vars_sq[f] = {squash(v) for v in raw_vars}
        sec_vars_bare[f] = {bare(v) for v in raw_vars if bare(v)}

    # Chapter-1 overview tables: <variable | file | chapter>
    overview = defaultdict(set)
    ch1_end = next(i for i, l in enumerate(lines) if re.match(CHAPTER, l) and i > 0)
    for var, fil in re.findall(r"<tr><td>([^<]{1,40})</td><td>([^<]{1,40})</td><td>第[^<]{1,6}章</td>", "\n".join(lines[:ch1_end])):
        for one in re.split(r"[,，、/]", fil):
            overview[bare(var)].add(re.sub(r"\s+", "", one).upper())

    FILE_DUPLICATES = {".FERT.DAT": "FERT.DAT", ".TILL.DAT": "TILL.DAT", "SEP": ".SEP"}

    def section_of(file_name: str):
        key = re.sub(r"\s+", "", file_name).upper()
        key = FILE_DUPLICATES.get(key, key)
        return key if key in bounds and bounds[key] else None

    def grade(file_name: str, code: str):
        sec = section_of(file_name)
        sq, br = squash(code), bare(code)
        if sec:
            if sq in sec_vars_sq[sec] or (br and br in sec_vars_bare[sec]):
                return "A1_table_variable_in_file_section"
            if sq and sq in sec_sq[sec]:
                return "B_text_mention_in_file_section"
            if br and len(br) >= 4 and br in re.sub(r"[^A-Z0-9]", "", sec_sq[sec]):
                return "B_text_mention_in_file_section"
        fkey = FILE_DUPLICATES.get(re.sub(r"\s+", "", file_name).upper(), re.sub(r"\s+", "", file_name).upper())
        if br and fkey in overview.get(br, ()):
            return "A2_listed_for_file_in_overview_table"
        if sq and sq in full_sq:
            return "C_elsewhere_in_manual" if sec else "C_no_section_mapped_but_in_manual"
        return "D_not_in_manual"

    # ---------------- 1. edge census ----------------
    rows = []
    raw_edges = {}
    for e in kg["graph"]["entities"]:
        if e.get("type") != "Parameter":
            continue
        a = e.get("attributes", {})
        rf, code = safe_text(a.get("parent_file")).strip(), safe_text(a.get("code")).strip()
        if rf and code:
            raw_edges[(re.sub(r"\s+", "", rf).upper(), normalize_param_code(code))] = (rf, code, a)
    for (fu, _), (rf, code, a) in sorted(raw_edges.items()):
        g = grade(rf, code)
        rows.append({"file": fu, "parameter": code, "grade": g,
                     "kg_source_reference": safe_text(a.get("source_reference")),
                     "kg_full_name": safe_text(a.get("full_name"))})
    with (OUT / "edge_census.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    edge_summary = Counter(r["grade"] for r in rows)
    by_file = defaultdict(Counter)
    for r in rows:
        by_file[r["file"]][r["grade"][0]] += 1

    # ---------------- 2. coverage: manual variables missing from graph ----------------
    kg_by_file_sq = defaultdict(set); kg_by_file_bare = defaultdict(set)
    for (fu, _), (rf, code, a) in raw_edges.items():
        fu = FILE_DUPLICATES.get(fu, fu)
        kg_by_file_sq[fu].add(squash(code))
        kg_by_file_bare[fu].add(bare(code))
    miss_rows = []; cov = {}
    for f in bounds:
        vars_raw = sec_vars_raw[f]
        if not vars_raw:
            cov[f] = (0, 0); continue
        missing = [v for v in sorted(vars_raw)
                   if squash(v) not in kg_by_file_sq[f] and bare(v) not in kg_by_file_bare[f]]
        cov[f] = (len(vars_raw) - len(missing), len(vars_raw))
        miss_rows += [{"file": f, "manual_table_variable": v} for v in missing]
    with (OUT / "manual_variables_missing_from_graph.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "manual_table_variable"]); w.writeheader(); w.writerows(miss_rows)

    # ---------------- 3. graph-rejected predictions ----------------
    methods = {"LLM-only": "llm_only_predictions_golden.jsonl", "Text-RAG": "text_rag_predictions_golden.jsonl",
               "Flat Entity-RAG": "ablation_flat_predictions.jsonl", "SWATKG-RAG": "ablation_hierarchical_predictions.jsonl"}
    param_files = defaultdict(set)
    for f, p in views.parameters:
        param_files[p].add(f)
    rej_rows = []; rej_summary = {}
    for m, fn in methods.items():
        cnt = Counter()
        for line in (FINAL / fn).open(encoding="utf-8"):
            r = json.loads(line)
            seen = set()
            for it in r.get("predicted_paths") or []:
                f0, p0 = safe_text(it.get("file")), safe_text(it.get("parameter"))
                if not f0 or not p0:
                    continue
                t = views.canonicalize_tuple(f0, p0)
                k = (t.file, normalize_param_code(t.parameter))
                if k in seen or k in views.parameters:
                    continue
                seen.add(k)
                if t.file not in views.files:
                    etype = "nonexistent_file"
                elif k[1] in param_files:
                    etype = "wrong_association"
                else:
                    etype = "nonexistent_parameter"
                g = grade(f0, p0)
                verdict = ("documented_in_manual__graph_omission" if g.startswith("A") else
                           "mentioned_in_file_section__needs_review" if g.startswith("B") else
                           "confirmed_invalid")
                cnt[(etype, verdict)] += 1
                rej_rows.append({"method": m, "query_id": r["query_id"], "pred_file_raw": f0, "pred_param_raw": p0,
                                 "canonical_file": t.file, "error_type": etype, "manual_grade": g, "verdict": verdict,
                                 "is_gold": int(k in {(views.canonicalize_tuple(x["file"], x["parameter"]).file,
                                                       normalize_param_code(x["parameter"])) for x in r["gold_paths"]})})
        rej_summary[m] = {f"{a}|{b}": c for (a, b), c in sorted(cnt.items())}
    with (OUT / "rejected_predictions_audit.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rej_rows[0])); w.writeheader(); w.writerows(rej_rows)

    summary = {
        "sections_found": {f: [(a + 1, b) for a, b in s] for f, s in bounds.items()},
        "edges_total": len(rows), "edge_grades": dict(edge_summary),
        "edge_grades_by_file": {f: dict(c) for f, c in sorted(by_file.items())},
        "coverage_manual_table_variables": {f: {"in_graph": a, "manual": b} for f, (a, b) in cov.items()},
        "coverage_total": {"in_graph": sum(a for a, _ in cov.values()), "manual": sum(b for _, b in cov.values())},
        "rejected_predictions": rej_summary,
    }
    (OUT / "audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    json.dump(summary, sys.stdout, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
