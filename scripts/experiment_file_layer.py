"""Can a stronger file layer make file-first retrieval competitive? (retrieval only, no LLM)

File-ranking signals compared
  text0    file text as shipped (name, alias, one-line description, scales, scenarios)
  profile  neighbourhood-aggregated file profile: shipped text + manual Table 1-1 / section intro
           + codes, full names and processes of all parameters the file contains
  evidence parameter evidence propagated to the file: sum (shipped), size-normalised sum, max
  fusion   shipped additive rule  S_F = text + 0.4*evidence   or reciprocal-rank fusion (k=60)

No setting is tuned on the evaluation questions: weights are the shipped ones, RRF uses the
conventional k=60, size normalisation is 1/sqrt(|Gamma(f)|).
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
from swat_qa.retrieval import SparseKeywordIndex, SWATQAPredictor  # noqa: E402
from swat_qa.text import normalize_param_code, safe_text, tokenize_text  # noqa: E402

REV = Path("output/experiment/revision")
MANUAL = Path("dataset/SWAT输入输出手册.md")
model = Path(os.environ.get("SWAT_EMBED_MODEL_PATH", "models/Qwen3-Embedding-0.6B"))
P = SWATQAPredictor(kg_path=Path("dataset/revision/swat_kg_v2.json"), index_dir=Path("dataset/revision/kg_index"),
                    embed_model_path=model, retrieval_backend="dense")
V = P.views
samples = json.loads(Path("dataset/revision/swat_qa_golden_v2.json").read_text(encoding="utf-8"))
QV = np.load(REV / "query_vectors.npz")["v"]
pkeys = list(V.parameters); fnames = list(V.files)
prow = {P._param_entity_id_to_key[i]: n for n, i in enumerate(P._param_dense_index.ids) if i in P._param_entity_id_to_key}
frow = {P._file_entity_id_to_name[i]: n for n, i in enumerate(P._file_dense_index.ids) if i in P._file_entity_id_to_name}
file_of = defaultdict(list)
for k in pkeys:
    file_of[k[0]].append(k)
nsize = {f: max(len(file_of[f]), 1) for f in fnames}

# ---------------------------------------------------------------- file profiles
lines = MANUAL.read_text(encoding="utf-8").splitlines()
TAG = re.compile(r"<[^>]+>")
table11 = {}
for name, content in re.findall(r"<tr><td>([^<]{1,80})</td><td>([^<]{5,400})</td></tr>", "\n".join(lines[66:92])):
    for piece in re.split(r"\s+", re.sub(r"\(.*?\)|（.*?）", " ", html.unescape(name)).strip()):
        if piece:
            table11[V.canonicalize_file(piece)] = content.strip()


def section_intro(pattern: str, level: str) -> str:
    head = r"^# 第.{1,4}章" if level == "chapter" else r"^# 第.{1,3}节"
    for i, l in enumerate(lines):
        if i > 556 and re.match(head, l) and re.search(pattern, l, flags=re.I):
            body = [TAG.sub(" ", x).strip() for x in lines[i + 1: i + 12] if x.strip() and not x.startswith("#") and "<table" not in x]
            return " ".join(body)[:400]
    return ""


def profile_text(f: str) -> str:
    rec = V.files[f]; a = rec.attributes
    ext = f.lstrip(".").split(".")[-1] if f.startswith(".") else f
    if f.startswith("OUTPUT."):
        intro = section_intro(r"output\.? ?" + f.split(".")[1], "section")
    elif f.startswith("REC"):
        intro = section_intro(re.escape(f.lower()), "section")
    else:
        intro = section_intro(r"数据[:：]\s*\.? ?" + re.escape(ext) + r"\b|数据[:：]\s*" + re.escape(f), "chapter")
    params = [V.parameters[k] for k in file_of[f]]
    procs = Counter()
    for r in params:
        pr = r.attributes.get("related_processes") or []
        for x in (pr if isinstance(pr, list) else [pr]):
            if safe_text(x):
                procs[safe_text(x)] += 1
    kind = "输出文件 模拟结果 输出变量" if safe_text(a.get("category")) == "output" else "输入文件 模型参数 配置"
    parts = [
        f"文件 {f}", " ".join(safe_text(x) for x in a.get("alias") or []), kind,
        safe_text(a.get("description")), table11.get(f, ""), intro,
        "空间尺度 " + safe_text(a.get("applicable_spatial_scale")),
        "涉及过程 " + " ".join(p for p, _ in procs.most_common(12)),
        "包含参数 " + "；".join(f"{r.code} {safe_text(r.attributes.get('full_name'))}" for r in params),
    ]
    return "\n".join(p for p in parts if p.strip())


profiles = {f: profile_text(f) for f in fnames}
(REV / "file_profiles.json").write_text(json.dumps(profiles, ensure_ascii=False, indent=1), encoding="utf-8")
prof_sparse = SparseKeywordIndex({f: tokenize_text(t) for f, t in profiles.items()})
cache = REV / "file_profile_vectors.npz"
if cache.exists() and list(np.load(cache, allow_pickle=True)["names"]) == fnames:
    PV = np.load(cache, allow_pickle=True)["v"]
else:
    assert P._ensure_dense_encoder()
    PV = P._dense_encoder.encode([profiles[f][:1500] for f in fnames], batch_size=4, show_progress_bar=False,
                                 convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    np.savez_compressed(cache, v=PV, names=np.array(fnames, dtype=object))

OUT_WORDS = ("输出", "结果", "产出", "产量", "负荷", "统计", "模拟值", "变化趋势", "对比分析", "通量", "浓度变化")
IN_WORDS = ("设置", "配置", "参数", "率定", "校准", "调整", "修改", "初始", "敏感性", "输入")


def rrf(*scores, k=60):
    out = defaultdict(float)
    for sc in scores:
        for r, (f, _) in enumerate(sorted(sc.items(), key=lambda x: -x[1]), 1):
            out[f] += 1.0 / (k + r)
    return dict(out)


def file_rankers(s, qv):
    q = s["nl_query"]; terms = P._build_query_terms(q)
    fs = P._file_index.score_terms(terms); ps = P._parameter_index.score_terms(terms); fps = prof_sparse.score_terms(terms)
    pd = P._param_dense_index.embeddings @ qv; fd = P._file_dense_index.embeddings @ qv; fpd = PV @ qv
    praw = {k: ps.get(f"{k[0]}::{k[1]}", 0.0) + 1.25 * float(pd[prow[k]]) + P._parameter_match_bonus(q, V.parameters[k]) for k in pkeys}
    top = sorted(praw.items(), key=lambda x: -x[1])
    bonus = {f: P._file_match_bonus(q, V.files[f]) for f in fnames}
    text0 = {f: fs.get(f, 0.0) + 1.25 * (float(fd[frow[f]]) if f in frow else 0.0) + bonus[f] for f in fnames}
    prof = {f: fps.get(f, 0.0) + 1.25 * float(fpd[i]) + bonus[f] for i, f in enumerate(fnames)}
    agg = defaultdict(list)
    for k, sc in top[:80]:
        agg[k[0]].append(sc)
    ev_sum = {f: sum(agg.get(f, [])) for f in fnames}
    ev_norm = {f: sum(agg.get(f, [])) / np.sqrt(nsize[f]) for f in fnames}
    ev_max = {f: max(agg.get(f, [0.0])) for f in fnames}
    io = (sum(w in q for w in OUT_WORDS) > 0) - (sum(w in q for w in IN_WORDS) > 0)  # +1 output-ish, -1 input-ish
    cat = {f: (0.5 * io if safe_text(V.files[f].attributes.get("category")) == "output" else -0.5 * io) for f in fnames}
    R = {
        "A  shipped: text0 + 0.4*sum": {f: text0[f] + 0.4 * ev_sum[f] for f in fnames},
        "B  text0 only": text0,
        "C  profile only": prof,
        "D  profile + 0.4*sum": {f: prof[f] + 0.4 * ev_sum[f] for f in fnames},
        "E  text0 + 0.4*size-normalised sum": {f: text0[f] + 0.4 * ev_norm[f] for f in fnames},
        "F  profile + 0.4*size-normalised sum": {f: prof[f] + 0.4 * ev_norm[f] for f in fnames},
        "G  RRF(text0, max evidence)": rrf(text0, ev_max),
        "H  RRF(profile, max evidence)": rrf(prof, ev_max),
        "I  RRF(profile, size-normalised sum)": rrf(prof, ev_norm),
        "J  RRF(profile, max evidence, norm sum)": rrf(prof, ev_max, ev_norm),
        "K  J + input/output cue (rule-based)": {f: v + 0.004 * (1 if cat[f] > 0 else -1 if cat[f] < 0 else 0) for f, v in rrf(prof, ev_max, ev_norm).items()},
    }
    return R, praw, top


def gold_of(s):
    g = set()
    for p in s["ground_truth_paths"]:
        t = V.canonicalize_tuple(p["file"], p["parameter"]); g.add((t.file, normalize_param_code(t.parameter)))
    return g


def quota(order, praw, kf, kp):
    c = set()
    for f in order[:kf]:
        c |= {k for k, _ in sorted(((k, praw[k]) for k in file_of[f]), key=lambda x: -x[1])[:kp]}
    return c


def filtered_flat(order, top, kf, n=50):
    keep = set(order[:kf])
    return {k for k, _ in [x for x in top if x[0][0] in keep][:n]}


acc = defaultdict(lambda: defaultdict(float))
names = None
for s, qv in zip(samples, QV):
    R, praw, top = file_rankers(s, qv)
    names = list(R)
    gold = gold_of(s); gfiles = {f for f, _ in gold}
    groups = ("All", s["difficulty"], s["split"])
    flat = {k for k, _ in top[:50]}
    for g in groups:
        a = acc[("flat", g)]; a["g"] += len(gold); a["flat"] += len(gold & flat)
    # oracle: the shortlist is exactly the gold files, padded with the shipped ranking
    shipped = [f for f, _ in sorted(R[names[0]].items(), key=lambda x: -x[1])]
    oracle = list(gfiles) + [f for f in shipped if f not in gfiles]
    for g in groups:
        a = acc[("oracle", g)]; a["g"] += len(gold)
        a["q10x5"] += len(gold & quota(oracle, praw, 10, 5)); a["q5x10"] += len(gold & quota(oracle, praw, 5, 10))
        a["ff5"] += len(gold & filtered_flat(oracle, top, 5)); a["ffexact"] += len(gold & filtered_flat(oracle, top, len(gfiles)))
    for name, sc in R.items():
        order = [f for f, _ in sorted(sc.items(), key=lambda x: -x[1])]
        for g in groups:
            a = acc[(name, g)]; a["g"] += len(gold); a["gf"] += len(gfiles)
            for K in (3, 5, 8, 10):
                a[f"hit{K}"] += len(gfiles & set(order[:K]))
            a["q10x5"] += len(gold & quota(order, praw, 10, 5)); a["q5x10"] += len(gold & quota(order, praw, 5, 10))
            a["q8x6"] += len(gold & quota(order, praw, 8, 6))
            for K in (5, 8, 10):
                a[f"ff{K}"] += len(gold & filtered_flat(order, top, K))
            a["nfiles_ff8"] += len({k[0] for k in filtered_flat(order, top, 8)}); a["n"] += 1

r = lambda key, m, d="g": acc[key][m] / acc[key][d]
print("== 1. file ranking: share of gold files inside the top-K files")
print(f"{'file ranker':42s} hit@3 hit@5 hit@8 hit@10 | @5: Easy  Med   Hard | dev   test")
for nme in names:
    print(f"{nme:42s} {r((nme,'All'),'hit3','gf'):.3f} {r((nme,'All'),'hit5','gf'):.3f} {r((nme,'All'),'hit8','gf'):.3f} {r((nme,'All'),'hit10','gf'):.3f}  |     {r((nme,'Easy'),'hit5','gf'):.3f} {r((nme,'Medium'),'hit5','gf'):.3f} {r((nme,'Hard'),'hit5','gf'):.3f} | {r((nme,'dev'),'hit5','gf'):.3f} {r((nme,'test'),'hit5','gf'):.3f}")
print("\n== 2. candidate recall at a 50-pair budget (Flat top-50 = %.3f; Easy %.3f Med %.3f Hard %.3f; dev %.3f test %.3f)" % tuple(r(("flat", g), "flat") for g in ("All", "Easy", "Medium", "Hard", "dev", "test")))
print(f"{'file ranker':42s} quota  quota  quota | flat restricted to top-K files     | best cfg by difficulty (ff8)")
print(f"{'':42s} 10x5   5x10   8x6   | K=5    K=8    K=10   files@8      | Easy  Med   Hard  dev   test")
for nme in names:
    k = (nme, "All")
    print(f"{nme:42s} {r(k,'q10x5'):.3f}  {r(k,'q5x10'):.3f}  {r(k,'q8x6'):.3f} | {r(k,'ff5'):.3f}  {r(k,'ff8'):.3f}  {r(k,'ff10'):.3f}  {acc[k]['nfiles_ff8']/acc[k]['n']:.1f}          | {r((nme,'Easy'),'ff8'):.3f} {r((nme,'Medium'),'ff8'):.3f} {r((nme,'Hard'),'ff8'):.3f} {r((nme,'dev'),'ff8'):.3f} {r((nme,'test'),'ff8'):.3f}")
o = ("oracle", "All")
print("\n== 3. upper bound with a perfect file stage (shortlist = gold files, padded with the shipped ranking)")
print(f"quota 10x5 {r(o,'q10x5'):.3f} | quota 5x10 {r(o,'q5x10'):.3f} | flat restricted to gold files + pad to 5: {r(o,'ff5'):.3f} | flat restricted to exactly the gold files: {r(o,'ffexact'):.3f}")
for g in ("Easy", "Medium", "Hard"):
    o = ("oracle", g); print(f"   {g:6s}: quota 10x5 {r(o,'q10x5'):.3f} | exactly gold files {r(o,'ffexact'):.3f} | Flat {r(('flat', g), 'flat'):.3f}")
print("profile length (chars): median %d" % int(np.median([len(t) for t in profiles.values()])))
print("EXP_DONE")
