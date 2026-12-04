"""Deterministic curation of the extracted SWAT knowledge graph (v1 -> v2).

Input : swat_kg.json (LLM-extracted graph, unchanged)
Output: dataset/revision/swat_kg_v2.json + dataset/revision/kg_v2_changelog.json

Every change is listed in the changelog so that v1 and v2 stay comparable.
"""
from __future__ import annotations

import copy
import json
import re
from collections import defaultdict
from pathlib import Path

from swat_qa.text import normalize_param_code

SRC = Path("swat_kg.json")
OUT_DIR = Path("dataset/revision")

# duplicate file entities -> canonical file entity
FILE_MERGE = {"file:.fert.dat": "file:FERT.DAT", "file:.till.dat": "file:TILL.DAT", "file:SEP": "file:.SEP"}

# (parent_file upper, normalized code) -> reason; edges contradicted by the manual
DROP = {
    (".BSN", "GW_REVAP"): "wrong file: documented in .gw (ch. 24), not .bsn",
    (".BSN", "REVAPMN"): "wrong file: documented in .gw (ch. 24), not .bsn",
    (".FIG", "SAVE"): "a .fig command, not a parameter",
    (".FIG", "SAVECONC"): "a .fig command, not a parameter",
    (".FIG", "STRUCTURE命令"): "a .fig command, not a parameter",
    (".BSN", "BACTMINP/BACTMINLP"): "two codes merged in one node; both already exist separately",
    (".FERT.DAT", "BACTKDBD"): "typo variant of FERT.DAT:BACTKDDB under a duplicate file entity",
}
# renamed codes (malformed code string)
RENAME = {(".FIG", "FLOW_OVN,ROUTE命令"): "FLOW_OVN"}
# kept although absent from the 2009 manual tables: real output.rch columns
PROVENANCE_NOTE = {
    ("OUTPUT.RCH", "TOTNKG"), ("OUTPUT.RCH", "TOTPKG"), ("OUTPUT.RCH", "NO3CONCMG/L"), ("OUTPUT.RCH", "WTMPDEGC"),
}


def fkey(name: str) -> str:
    return re.sub(r"\s+", "", str(name or "")).upper()


def main() -> None:
    kg = json.load(SRC.open(encoding="utf-8"))
    ents = copy.deepcopy(kg["graph"]["entities"])
    rels = copy.deepcopy(kg["graph"]["relationships"])
    log = defaultdict(list)
    by_id = {e["id"]: e for e in ents}

    # 1. merge duplicate file entities
    remap = {}
    for dup, canon in FILE_MERGE.items():
        if dup in by_id and canon in by_id:
            canon_name = by_id[canon]["attributes"]["name"]
            for e in ents:
                if e["type"] == "Parameter" and fkey(e["attributes"].get("parent_file")) == fkey(by_id[dup]["attributes"]["name"]):
                    new_id = f"param:{canon_name}:{e['attributes']['code']}"
                    remap[e["id"]] = new_id
                    e["attributes"]["parent_file"] = canon_name
            remap[dup] = canon
            for a in by_id[dup]["attributes"].get("alias") or []:
                if a not in by_id[canon]["attributes"].setdefault("alias", []):
                    by_id[canon]["attributes"]["alias"].append(a)
            log["merged_file_entities"].append({"from": dup, "into": canon})
    ents = [e for e in ents if not (e["type"] == "File" and e["id"] in FILE_MERGE and e["id"] in remap)]
    for e in ents:
        if e["id"] in remap:
            e["id"] = remap[e["id"]]
    for r in rels:
        r["source"] = remap.get(r["source"], r["source"])
        r["target"] = remap.get(r["target"], r["target"])

    # 2. drop / rename / annotate parameter nodes
    kept, dropped_ids = [], set()
    orig_parent = {}
    for e in kg["graph"]["entities"]:
        if e["type"] == "Parameter":
            orig_parent[remap.get(e["id"], e["id"])] = fkey(e["attributes"].get("parent_file"))
    for e in ents:
        if e["type"] != "Parameter":
            kept.append(e); continue
        a = e["attributes"]
        raw_code = re.sub(r"\s+", "", str(a.get("code") or "")).upper()
        k_now = (fkey(a.get("parent_file")), raw_code)
        k_orig = (orig_parent.get(e["id"], k_now[0]), raw_code)
        reason = DROP.get(k_now) or DROP.get(k_orig)
        if reason:
            dropped_ids.add(e["id"]); log["dropped_parameter_nodes"].append({"id": e["id"], "reason": reason}); continue
        if k_now in RENAME:
            new_code = RENAME[k_now]
            log["renamed_codes"].append({"id": e["id"], "from": a["code"], "to": new_code})
            a["code"] = new_code
        if k_now in PROVENANCE_NOTE:
            a["source_reference"] = "SWAT output.rch column header (not tabulated in the 2009 I/O manual)"
            a["notes"] = "supplemented output variable"
            log["provenance_annotated"].append(e["id"])
        kept.append(e)
    ents = kept

    # 3. de-duplicate parameter nodes that share (file, normalized code)
    groups = defaultdict(list)
    for e in ents:
        if e["type"] == "Parameter":
            groups[(fkey(e["attributes"].get("parent_file")), normalize_param_code(e["attributes"].get("code")))].append(e)
    alias_of = {}
    for key, members in groups.items():
        if len(members) == 1:
            continue
        members.sort(key=lambda e: (-len(str(e["attributes"].get("description") or "")), -len(str(e["attributes"].get("full_name") or "")), e["id"]))
        keep = members[0]
        for other in members[1:]:
            alias_of[other["id"]] = keep["id"]
            for field in ("full_name", "description", "units"):
                if not keep["attributes"].get(field) and other["attributes"].get(field):
                    keep["attributes"][field] = other["attributes"][field]
            log["merged_duplicate_parameter_nodes"].append({"from": other["id"], "into": keep["id"]})
    ents = [e for e in ents if e["id"] not in alias_of]

    # 4. relations: re-point, drop dangling, de-duplicate
    ids = {e["id"] for e in ents}
    seen, new_rels = set(), []
    for r in rels:
        s, t = alias_of.get(r["source"], r["source"]), alias_of.get(r["target"], r["target"])
        if s in dropped_ids or t in dropped_ids or s not in ids or t not in ids:
            log["dropped_relations"].append({"type": r["type"], "source": r["source"], "target": r["target"]}); continue
        k = (r["type"], s, t)
        if k in seen:
            continue
        seen.add(k)
        r["source"], r["target"] = s, t
        new_rels.append(r)
    log_counts = {"relations_before": len(rels), "relations_after": len(new_rels),
                  "duplicate_relations_removed": len(rels) - len(new_rels) - len(log["dropped_relations"])}

    # 5. every parameter must have exactly one FILE_HAS_PARAMETER edge from its parent file
    file_id_by_name = {fkey(e["attributes"].get("name")): e["id"] for e in ents if e["type"] == "File"}
    has_edge = {(r["source"], r["target"]) for r in new_rels if r["type"] == "FILE_HAS_PARAMETER"}
    for e in ents:
        if e["type"] != "Parameter":
            continue
        fid = file_id_by_name.get(fkey(e["attributes"].get("parent_file")))
        if fid and (fid, e["id"]) not in has_edge:
            new_rels.append({"type": "FILE_HAS_PARAMETER", "source": fid, "target": e["id"],
                             "attributes": {"role": None, "cardinality": None, "notes": "restored from parent_file"}})
            log["restored_file_has_parameter"].append(e["id"])
    # drop FILE_HAS_PARAMETER edges that disagree with parent_file
    final_rels = []
    for r in new_rels:
        if r["type"] == "FILE_HAS_PARAMETER":
            p = next((e for e in ents if e["id"] == r["target"]), None)
            if p is None or file_id_by_name.get(fkey(p["attributes"].get("parent_file"))) != r["source"]:
                log["dropped_inconsistent_file_edges"].append({"source": r["source"], "target": r["target"]}); continue
        final_rels.append(r)

    out = {"metadata": dict(kg.get("metadata", {}), revision="v2", derived_from=str(SRC)),
           "graph": {"entities": ents, "relationships": final_rels}}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "swat_kg_v2.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    from collections import Counter
    summary = {
        "entities_v1": dict(Counter(e["type"] for e in kg["graph"]["entities"])),
        "entities_v2": dict(Counter(e["type"] for e in ents)),
        "relations_v1": dict(Counter(r["type"] for r in kg["graph"]["relationships"])),
        "relations_v2": dict(Counter(r["type"] for r in final_rels)),
        **log_counts,
        **{k: (len(v)) for k, v in log.items()},
    }
    (OUT_DIR / "kg_v2_changelog.json").write_text(json.dumps({"summary": summary, "details": log}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
