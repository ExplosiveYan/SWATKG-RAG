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
| `dataset/revision/swat_qa_golden_v2.json` | The 446 benchmark questions with gold-standard pairs and development/test labels (created by `scripts/build_gold_v2.py`) |

Results are written to `output/experiment/revision/`.

## Reproducing the experiments

```bash
# 1. Curate the extracted graph and rebuild the benchmark against it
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

# 6. Evaluation, audits, tables, and figures
python scripts/evaluate_revision.py
python scripts/evaluate_ablations.py
python scripts/audit_kg_against_manual.py
python scripts/audit_rejected_v2.py
python scripts/make_paper_tables.py
python scripts/plot_revision_figures.py
```

The Windows batch files in `scripts/` (`run_main.bat`, `run_variants*.bat`, `run_ablations.bat`, `run_ablate_prompt.bat`, `run_flatn.bat`) are the launchers used for the reported runs. Every LLM call is logged as one JSON line containing the question, the gold answer, the retrieved candidates with their scores, the prompt size, the raw model output, the normalized prediction, and the token usage.

Unit tests:

```bash
PYTHONPATH=. python -m unittest discover -s tests
```

Some tests read the knowledge graph or the benchmark and fail when the data files are absent.

## Citation

If you use this code, please cite the paper and this software release (see `CITATION.cff`).

## License

MIT License, see `LICENSE`.
