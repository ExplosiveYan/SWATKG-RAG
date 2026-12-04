"""File-layer variants of SWATKG-RAG (LLM stage only; retrieval comes from the precomputed pack).

  gated    files  = top-Kf by RRF(file text, max parameter evidence)
           pairs  = global top-N parameters by S~_P restricted to those files (no per-file quota)
  flatn    pairs  = global top-N parameters by S~_P over all files (Flat Entity-RAG on the same
           ranking; used as an equal-token-budget control for the router)
  router   stage 1: the LLM picks the files from a catalogue of file cards (static description
                    + the 3 best-matching parameters of each file for this question)
           stage 2: global top-N parameters by S~_P restricted to the picked files

Both use the same strict candidate-only selection prompt as flat / hier in run_revision.py.
No embedding model is loaded here.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_revision as rr  # noqa: E402
from swat_qa.group_client import NO_THINKING_FLAGS, GroupChatClient, _load_dotenv  # noqa: E402
from swat_qa.retrieval import SWATQAPredictor  # noqa: E402
from swat_qa.schema import CandidatePath, RetrievalResult  # noqa: E402
from swat_qa.text import parse_llm_json, safe_text  # noqa: E402

PACK = Path("dataset/revision/pack")

ROUTER_SYSTEM_PROMPT = """
你是 SWAT 模型文件路由助手。
根据用户问题，从给定的 SWAT 文件目录中选出回答该问题需要用到的文件。

要求：
1. 只能从目录中选择，文件名必须与目录中某一项的 `name` 完全一致。
2. 只选回答问题确实需要的文件，通常 1 到 4 个，最多 8 个。
3. 注意区分输入文件（设置或查看模型参数）与输出文件（查看模拟结果）；同名参数可能出现在不同文件中。
4. 目录中每个文件的 `matched_parameters` 是该文件内与问题最相近的几个参数，仅供参考，不代表该文件一定相关。
5. 输出必须是一个严格合法的 JSON 对象，结构固定为：
{
  "files": ["OUTPUT.RCH"],
  "reason": "不超过30字"
}
6. 只输出 JSON，不要输出解释、注释或 Markdown。
""".strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="gated,router")
    ap.add_argument("--models", required=True)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--first-run", type=int, default=1)
    ap.add_argument("--kf", type=int, default=10)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--max-router-files", type=int, default=8)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=Path("output/experiment/revision/runs"))
    args = ap.parse_args()
    _load_dotenv()

    samples = json.loads(rr.DATASET.read_text(encoding="utf-8"))
    pack = json.loads((PACK / "pack.json").read_text(encoding="utf-8"))
    rk = np.load(PACK / "ranking.npz")
    order, score = rk["order"], rk["score"]
    pkeys = [tuple(k) for k in pack["pkeys"]]
    qrow = {q: i for i, q in enumerate(pack["query_ids"])}
    assert [s["query_id"] for s in samples] == pack["query_ids"], "pack does not match the dataset"
    if args.limit:
        samples = samples[: args.limit]

    P = SWATQAPredictor(kg_path=rr.KG, retrieval_backend="sparse")  # views + context builder only
    V = P.views
    cards: Dict[str, Dict[str, Any]] = pack["cards"]
    args.out.mkdir(parents=True, exist_ok=True)
    local = threading.local()

    def client():
        if not hasattr(local, "c"):
            local.c = GroupChatClient()
        return local.c

    def candidates_in(qi: int, files: List[str], n: int):
        keep = set(files); out = []
        for j, sc in zip(order[qi], score[qi]):
            k = pkeys[j]
            if k[0] in keep and sc > 0:
                rec = V.parameters[k]
                out.append(CandidatePath(file=k[0], parameter=rec.code, score=float(sc),
                                         full_name=safe_text(rec.attributes.get("full_name")),
                                         description=safe_text(rec.attributes.get("description"))))
                if len(out) == n:
                    break
        return out

    def evidence(qi: int, files: List[str]):
        cands = candidates_in(qi, files, args.n)
        retrieval = RetrievalResult(file_scores=[(f, float(len(files) - r)) for r, f in enumerate(files)], candidates=cands)
        return {"context": P._build_llm_context(retrieval),
                "candidates": [{"file": c.file, "parameter": c.parameter, "score": round(c.score, 6)} for c in cands],
                "file_scores": [{"file": f, "score": float(len(files) - r)} for r, f in enumerate(files)]}

    def catalogue(qi: int) -> str:
        best: Dict[str, List[str]] = {}
        for j, sc in zip(order[qi], score[qi]):
            k = pkeys[j]
            lst = best.setdefault(k[0], [])
            if len(lst) < 3 and sc > 0:
                rec = V.parameters[k]
                lst.append(f"{rec.code} {safe_text(rec.attributes.get('full_name'))}".strip())
        rows = []
        for f in pack["rrf_files"][qi]:  # catalogue listed in retrieval order; every file with parameters is present
            c = cards[f]
            rows.append({"name": c["name"], "type": c["type"], "alias": c["alias"], "description": c["description"],
                         "scale": c["scale"], "processes": c["processes"], "matched_parameters": best.get(f, [])})
        return "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)

    def route(model: str, s: Dict[str, Any], qi: int):
        msgs = [{"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                {"role": "user", "content": f"用户问题：{s['nl_query']}\n\nSWAT 文件目录（每行一个文件，JSON）：\n{catalogue(qi)}\n\n请只输出一个合法的 JSON 对象。"}]
        info: Dict[str, Any] = {"router_raw": None, "router_files": [], "router_invalid": [], "router_usage": None,
                                "router_latency": None, "router_fallback": False, "router_prompt_chars": sum(len(m["content"]) for m in msgs)}
        for _ in range(3):
            try:
                resp = client().chat.completions.create(model=model, messages=msgs, temperature=0.0, extra_body=NO_THINKING_FLAGS)
                info["router_raw"] = resp.choices[0].message.content; info["router_usage"] = resp.usage; info["router_latency"] = round(resp.latency, 3)
                payload = parse_llm_json(info["router_raw"])
                files, invalid = [], []
                for x in payload.get("files", []) or []:
                    f = V.canonicalize_file(safe_text(x))
                    (files if f in cards and f not in files else invalid).append(f)
                info["router_files"] = files[: args.max_router_files]; info["router_invalid"] = [f for f in invalid if f not in cards]
                break
            except Exception as exc:  # noqa: BLE001
                info["router_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        if not info["router_files"]:  # nothing usable: fall back to the retrieval ranking
            info["router_fallback"] = True
            info["router_files"] = pack["rrf_files"][qi][: args.kf]
        return info

    def work(variant: str, model: str, s: Dict[str, Any]):
        qi = qrow[s["query_id"]]
        extra: Dict[str, Any] = {}
        if variant == "gated":
            files = pack["rrf_files"][qi][: args.kf]
        elif variant == "flatn":  # no file stage: global top-N over all files (budget control)
            files = list(dict.fromkeys(c.file for c in candidates_in(qi, pack["rrf_files"][qi], args.n)))
        else:
            extra = route(model, s, qi)
            files = extra["router_files"]
        ev = evidence(qi, files)
        row = rr.run_one(client(), V, model, "hier", "strict", s, ev, 0.0)
        row["method"] = variant
        row.update(extra)
        return row

    for variant in [v.strip() for v in args.variants.split(",") if v.strip()]:
        cfg = f"kf{args.kf}n{args.n}-strict" if variant == "gated" else f"n{args.n}-strict"
        for model in [m.strip() for m in args.models.split(",") if m.strip()]:
            for run in range(args.first_run, args.first_run + args.runs):
                path = args.out / f"{variant}__{rr.slug(model)}__{cfg}__r{run}.jsonl"
                done: Dict[str, Dict[str, Any]] = {}
                if path.exists():
                    for line in path.open(encoding="utf-8"):
                        try:
                            r = json.loads(line)
                        except Exception:
                            continue
                        if not r.get("error"):
                            done[r["query_id"]] = r
                todo = [s for s in samples if s["query_id"] not in done]
                print(f"[{time.strftime('%H:%M:%S')}] {path.name}: {len(done)} done, {len(todo)} to run", flush=True)
                if todo:
                    with path.open("w", encoding="utf-8") as fh:
                        for r in done.values():
                            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                        with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
                            for i, row in enumerate(pool.map(lambda s: work(variant, model, s), todo), 1):
                                fh.write(json.dumps(row, ensure_ascii=False) + "\n"); fh.flush()
                                if not row.get("error"):
                                    done[row["query_id"]] = row
                                if i % 50 == 0:
                                    print(f"    {i}/{len(todo)}", flush=True)
                rows = list(done.values())
                msg = f"    -> {rr.quick_metrics(V, rows)} errors={len(samples) - len(rows)}"
                if variant == "router" and rows:
                    gf = hit = nsel = fb = 0
                    for r in rows:
                        g = {V.canonicalize_file(p["file"]) for p in r["gold_paths"]}
                        sel = set(r.get("router_files") or [])
                        gf += len(g); hit += len(g & sel); nsel += len(sel); fb += int(bool(r.get("router_fallback")))
                    msg += f" | router: gold-file recall={hit / gf:.3f} file precision={hit / max(nsel, 1):.3f} avg files={nsel / len(rows):.2f} fallback={fb}"
                print(msg, flush=True)
    print("VARIANTS_DONE", flush=True)


if __name__ == "__main__":
    main()
