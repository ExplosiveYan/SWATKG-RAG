"""Structured-table baselines: same retriever, budget (N=50) and strict prompt as SWATKG-RAG.

  kgrows-n50    identical candidates as SWATKG-RAG, but given to the LLM as plain table rows
                (file | code | name | description) without entity objects or file entities
  mantable-n50  records parsed by a script from the variable tables of the manual (no LLM extraction, no graph):
                file, code, definition. Codes are written in the spelling of the graph where the two differ only
                in case or punctuation, so that both conditions are scored alike.
Evidence: dataset/revision/ablation/<label>.json
"""
from __future__ import annotations
import html, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import audit_kg_against_manual as A
from swat_qa.retrieval import SWATQAPredictor
from swat_qa.text import normalize_param_code, safe_text

KG = Path("dataset/revision/swat_kg_v2.json"); OUT = Path("dataset/revision/ablation"); TK = Path("dataset/revision/manual_table_records.json"); TI = Path("dataset/revision/manual_table_index")
samples = json.loads(Path("dataset/revision/swat_qa_golden_v3.json").read_text(encoding="utf-8"))
QV = {s["nl_query"]: v for s, v in zip(samples, np.load("output/experiment/revision/query_vectors.npz")["v"])}
CJK = re.compile(r"[一-鿿]"); ROW = re.compile(r"<tr>(.*?)</tr>", re.S); CELL = re.compile(r"<td[^>]*>(.*?)</td>", re.S)
clean = lambda c: re.sub(r"\s+", " ", html.unescape(A.TAG.sub(" ", c))).strip()

def key(code):  # spelling-insensitive key: placeholder indices such as (layer #), (mon) are dropped, numeric indices kept
    return re.sub(r"[^A-Z0-9#]", "", re.sub(r"\((?!\d)[^)]*\)?", "", code).upper())

SUPPLEMENTED = [("OUTPUT.RCH", "TOTNkg"), ("OUTPUT.RCH", "TOTPkg"), ("OUTPUT.RCH", "NO3ConcMg/l"), ("OUTPUT.RCH", "WTMPdegc")]  # same four additions as in the graph

def records():
    lines = A.MANUAL.read_text(encoding="utf-8").splitlines(); bounds = A.load_sections(lines)
    kg = json.loads(KG.read_text(encoding="utf-8")); graph = defaultdict(dict)
    for e in kg["graph"]["entities"]:
        if e["type"] == "Parameter": graph[re.sub(r"\s", "", e["attributes"]["parent_file"]).upper()][key(e["attributes"]["code"])] = (e["attributes"]["parent_file"], e["attributes"]["code"])
    names = {re.sub(r"\s", "", e["attributes"]["name"]).upper(): e["attributes"]["name"] for e in kg["graph"]["entities"] if e["type"] == "File"}
    ents, seen = [], {}
    for f, spans in bounds.items():
        if not spans: continue
        fname = names.get(f, f); title = clean(re.sub(r"^#+\s*", "", lines[spans[0][0]]))
        ents.append({"id": f"file:{fname}", "type": "File", "attributes": {"name": fname, "alias": [], "description": title}})
        for a, b in spans:
            for row in ROW.findall("\n".join(lines[a:b])):
                cells = [clean(c) for c in CELL.findall(row)]
                if len(cells) < 2 or not cells[0] or len(cells[0]) > 60: continue
                desc = " ".join(c for c in cells[1:] if c)
                for v in re.split(r"[,，、/;；](?![^()]*\))", cells[0]):
                    v = re.sub(r"[(（][^)）]*[\u4e00-\u9fff][^)）]*[)）]?", "", v).strip()  # e.g. SOL_AWC(土层序号)
                    if not re.search(r"[A-Za-z]", v) or CJK.search(v) or not CJK.search(desc): continue
                    if re.search(r"SECTION|TITLE$", v) and " " in v: continue
                    code = graph.get(f, {}).get(key(v), (fname, v))[1]; k = (fname, normalize_param_code(code))
                    if k in seen:
                        if len(desc) > len(seen[k]["attributes"]["description"]): seen[k]["attributes"]["description"] = desc
                        continue
                    seen[k] = {"id": f"param:{fname}:{code}", "type": "Parameter", "attributes": {"code": code, "full_name": None, "description": desc, "related_processes": [], "parent_file": fname}}
    full = {(e["attributes"]["parent_file"], e["attributes"]["code"]): e["attributes"] for e in kg["graph"]["entities"] if e["type"] == "Parameter"}
    for f, c in SUPPLEMENTED:
        seen[(f, normalize_param_code(c))] = {"id": f"param:{f}:{c}", "type": "Parameter", "attributes": {"code": c, "full_name": None, "description": full[(f, c)]["description"], "related_processes": [], "parent_file": f}}
    return {"metadata": {"source": "variable tables of the manual, parsed by script"}, "graph": {"entities": ents + list(seen.values()), "relationships": [
        {"type": "FILE_HAS_PARAMETER", "source": f"file:{e['attributes']['parent_file']}", "target": e["id"], "attributes": {}} for e in seen.values()]}}

def main():
    t = records(); TK.write_text(json.dumps(t, ensure_ascii=False, indent=1), encoding="utf-8")
    G = SWATQAPredictor(kg_path=KG, retrieval_backend="sparse").views
    pk = {(G.canonicalize_file(e["attributes"]["parent_file"]), normalize_param_code(e["attributes"]["code"])) for e in t["graph"]["entities"] if e["type"] == "Parameter"}
    print("table records", len(pk), "files", len({f for f, _ in pk}), "| also graph edges", len(pk & set(G.parameters)), "| graph edges without table record", len(set(G.parameters) - pk))
    if not (TI / "parameter_embeddings.npz").exists():
        sys.exit("dense index missing: run scripts/build_kg_index.py " + str(TK) + " " + str(TI))
    gold = {s["query_id"]: {(G.canonicalize_file(p["file"]), normalize_param_code(G.canonicalize_tuple(p["file"], p["parameter"]).parameter)) for p in s["ground_truth_paths"]} for s in samples}
    for label, kgp, idx in (("kgrows-n50", KG, Path("dataset/revision/kg_index")), ("mantable-n50", TK, TI)):
        P = SWATQAPredictor(kg_path=kgp, index_dir=idx, embed_model_path=Path("/nonexistent"), retrieval_backend="dense")
        if P._param_dense_index is None: P._load_dense_indices()
        assert P._param_dense_index is not None; P._encode_query_dense = lambda q: QV[q]
        ev = {}; hit = tot = nf = 0
        for s in samples:
            r = P.retrieve(query=s["nl_query"], top_k_files=10, top_k_params_per_file=5, retrieval_strategy="flat")
            if label == "kgrows-n50":
                L = ["file | parameter | full_name | description"]
                for c in r.candidates:
                    a = P.views.parameters[(c.file, normalize_param_code(c.parameter))]; L.append(" | ".join([a.file_name, a.code, safe_text(a.attributes.get("full_name")), safe_text(a.attributes.get("description"))]))
                ctx = "\n".join(L)
            else: ctx = P._build_llm_context(r)
            C = {(G.canonicalize_file(c.file), normalize_param_code(c.parameter)) for c in r.candidates}
            ev[s["query_id"]] = {"context": ctx, "candidates": [{"file": c.file, "parameter": c.parameter, "score": round(float(c.score), 6)} for c in r.candidates], "file_scores": []}
            hit += len(C & gold[s["query_id"]]); tot += len(gold[s["query_id"]]); nf += len({c.file for c in r.candidates})
        (OUT / f"{label}.json").write_text(json.dumps(ev, ensure_ascii=False), encoding="utf-8")
        print(label, "candidate recall %.4f" % (hit / tot), "files %.1f" % (nf / len(samples)), "context chars", round(np.mean([len(e["context"]) for e in ev.values()])))

if __name__ == "__main__": main()
