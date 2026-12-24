# SWATKG-RAG

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24806832.svg)](https://doi.org/10.5281/zenodo.24806832)

Code for the paper *Mitigating Hallucinations in Large Language Models for SWAT Model Parameter Understanding through Knowledge Graph Constraints* (submitted to *Scientific Reports*).

SWATKG-RAG answers questions about the Soil and Water Assessment Tool (SWAT) by predicting sets of file–parameter pairs. It extracts a knowledge graph of SWAT files, parameters, and scenarios from the SWAT input/output documentation, retrieves file-conditioned parameter entities from the graph with sparse, dense, and symbolic matching, restricts a large language model (LLM) to selecting among these candidates, and validates the predicted pairs against the graph.

This repository contains the code and, in [`data/`](data/), the curated knowledge graph and a sample of 90 benchmark questions with their gold-standard answers. The code starts from the LLM-extracted knowledge graph (`swat_kg.json`); the LLM extraction step itself is not part of this release. The complete benchmark, the audit sheets, and the model outputs will be made public upon acceptance of the paper (see [Data](#data)).

## Repository structure

| Path | Content |
|---|---|
| `swat_qa/` | Core package: knowledge-graph views, sparse/dense/symbolic retrieval (`retrieval.py`), text normalization (`text.py`), evaluation (`evaluation.py`), LLM clients (`client.py`, `group_client.py`), question generation (`generation.py`, `generate_cli.py`) |
| `rag/` | Text-chunk retrieval baseline (Text-RAG): chunking, embedding index, retrieval |
| `scripts/` | Pipeline of the revised experiments (graph curation, benchmark rebuild, retrieval, LLM runs, evaluation, audits, tables, figures) |
| `tests/` | Unit tests |
| `*.py` (root) | Helper scripts used to assemble the first version of the benchmark |

## Installation

Python 3.11 or later.

```bash
pip install -r requirements.txt
export PYTHONPATH=.
```

Dense retrieval uses [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B). Download it and point to it with

```bash
export SWAT_EMBED_MODEL_PATH=/path/to/Qwen3-Embedding-0.6B
```

(the default is `models/Qwen3-Embedding-0.6B`).

### LLM access

The experiments of the paper call three locally deployed open-weight LLMs (DeepSeek-V4-Flash, Qwen3.6-35B-A3B, Qwen3.8-27B with 8-bit quantization) through an internal gateway, configured with environment variables (or a `.env` file):

```bash
export GROUP_API_BASE_URL=...   # base URL of the gateway
export GROUP_API_KEY=...
export GROUP_API_USERNAME=...
```

`swat_qa/client.py` also supports OpenAI-compatible endpoints (`DEEPSEEK_API_KEY`/`DEEPSEEK_BASE_URL`, `OPENAI_API_KEY`/`OPENAI_BASE_URL`, and others). No credentials are stored in this repository.

## Data

The folder [`data/`](data/) contains the curated knowledge graph used in all experiments and a sample of 90 benchmark questions (30 per difficulty level); see [`data/README.md`](data/README.md). The complete benchmark, the audit sheets of the graph, and the complete model outputs will be made public upon acceptance of the paper; until then, they are available from the corresponding author on reasonable request. The scripts expect the following layout:

| Path | Content |
|---|---|
| `dataset/SWAT输入输出手册.md` | SWAT Input/Output File Documentation, Version 2009, converted to Markdown. The documentation is published by its copyright holders and is not redistributed. |
| `swat_kg.json` | Knowledge graph extracted by the LLM (before curation) |
| `dataset/swat_qa_dataset_backup.json` | Verified source answers of the benchmark |
| `dataset/revision/swat_kg_v2.json` | Curated knowledge graph used in all experiments (created by `scripts/build_kg_v2.py`) |
| `dataset/revision/swat_qa_golden_v3.json` | The benchmark: 437 questions with gold-standard pairs and labels for the development subset (100) and the test set (337) |
| `dataset/revision/swat_qa_golden_v2.json` | Questions of the source pool whose gold-standard pairs can be mapped to the graph (created by `scripts/build_gold_v2.py`; the starting point of the benchmark) |
| `dataset/revision/swat_qa_coverage_v1.json` | The 60 supplementary questions on further files and parameters |

Results are written to `output/experiment/revision/`.

## Reproducing the experiments

```bash
# 1. Curate the extracted graph and map the question pool to it
python scripts/build_kg_v2.py
python scripts/build_gold_v2.py

# 2. Dense entity index and the text-chunk index of the baseline
python scripts/build_kg_index.py
python -m rag.cli build-index --document-path dataset/SWAT输入输出手册.md \
    --output-dir rag/index/manual_qwen3_0.6b --embed-model-path "$SWAT_EMBED_MODEL_PATH"

# 3. Main comparison: LLM-only, Text-RAG, SWATKG-RAG (flat entity retrieval, N=50),
#    SWATKG-RAG-H (hierarchical, Kf=10, Kp=5); three runs, temperature 0, strict prompt
for r in 1 2 3; do
  python scripts/run_revision.py --models deepseek-v4-flash,qwen3.6-35b,qwen3.8-27b-w8a8 \
      --first-run $r --runs 1
done

# 4. File-first variants (rank-fused gating, LLM file routing, equal-budget control)
python scripts/build_retrieval_pack.py
python scripts/run_variants.py --variants gated,router,flatn --models deepseek-v4-flash,qwen3.6-35b,qwen3.8-27b-w8a8

# 5. Ablations: scoring components, candidate order, budget sweep, permissive prompt
python scripts/build_ablation_evidence.py
python scripts/run_from_evidence.py --labels <labels> --models <models>
python scripts/run_revision.py --methods flat,hier --prompt-mode permissive --models <models>

# 6. Structured-table baselines: Table-RAG (records parsed from the variable tables of the
#    documentation) and Graph-as-rows (the candidates of SWATKG-RAG as plain table rows).
#    The first call writes the table records and asks for their index; the second builds the evidence.
python scripts/build_table_baseline.py
python scripts/build_kg_index.py dataset/revision/manual_table_records.json dataset/revision/manual_table_index
python scripts/build_table_baseline.py
python scripts/run_from_evidence.py --labels mantable-n50,kgrows-n50 --models <models> --runs 3 \
    --out output/experiment/revision/table_runs

# 7. Evaluation on the test questions, audits, tables, and figures
export EVAL_SPLIT=test                    # omit to evaluate all 437 questions
python scripts/evaluate_revision.py
python scripts/evaluate_ablations.py
python scripts/evaluate_test_split.py     # bootstrap confidence intervals, test set and all questions
python scripts/reweight_to_pool.py        # results weighted to the difficulty mix of the question pool
python scripts/evaluate_coverage_set.py   # supplementary questions
python scripts/analyze_exclusions.py      # questions excluded from the pool
python scripts/audit_kg_against_manual.py
python scripts/audit_rejected_v2.py
python scripts/make_paper_tables.py
python scripts/plot_revision_figures.py
```

The evaluation scripts read the benchmark, the run records, and the output folder from the environment variables `EVAL_GOLD`, `EVAL_RUNS`, and `EVAL_OUT` when these are set.

Two rates describe structural errors, and no predicted pair is counted in both. The structural hallucination rate (SHR) is the share of predicted pairs that are not edges of the graph. The out-of-candidate rate (OCR) is the share of predicted pairs that are edges of the graph but were not among the candidates offered to the LLM.

The Windows batch files in `scripts/` (`run_main.bat`, `run_variants*.bat`, `run_ablations.bat`, `run_ablate_prompt.bat`, `run_flatn.bat`, `run_table_*.bat`) are the launchers used for the reported runs. Every LLM call is logged as one JSON line containing the question, the gold answer, the retrieved candidates with their scores, the prompt size, the raw model output, the normalized prediction, and the token usage.

Unit tests:

```bash
PYTHONPATH=. python -m unittest discover -s tests
```

Some tests read the knowledge graph or the benchmark and fail when the data files are absent.

## Changes

**1.2.0**

- `scripts/evaluate_revision.py`: correction of the out-of-candidate rate (OCR). Versions 1.0.0 and 1.1.0 also counted predicted pairs that are not edges of the graph, so the reported OCR was too high. These pairs belong to the SHR only. No other metric is affected.
- `data/swat_qa_sample90.json`: updated to the final benchmark. The gold-standard answers of 55 questions and the wording of 6 questions were corrected, and 12 Easy questions that are no longer part of the benchmark were replaced. Please do not use the sample of version 1.1.0.
- Added the structured-table baselines and the scripts for confidence intervals, the supplementary questions, and the analysis of excluded questions.

**1.1.0** Added the knowledge graph and the 90-question sample.

**1.0.0** First release.

## Citation

If you use this code, please cite the paper and this software release (see `CITATION.cff`).

## License

MIT License, see `LICENSE`.
