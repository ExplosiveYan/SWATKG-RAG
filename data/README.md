# Data

This folder contains the public part of the data of the paper *Mitigating Hallucinations in Large Language Models for SWAT Model Parameter Understanding through Knowledge Graph Constraints*.

| File | Content |
|---|---|
| `swat_kg.json` | The curated SWAT knowledge graph used in all experiments (revision v2) |
| `swat_qa_sample90.json` | 90 questions of the benchmark, 30 per difficulty level, with their gold-standard answers |

The complete benchmark (437 questions with development and test labels), the audit sheets of the knowledge graph, and the complete model outputs of all runs will be made public upon acceptance of the paper; until then, they are available from the corresponding author on reasonable request.

## Knowledge graph (`swat_kg.json`)

The graph was extracted from the *SWAT Input/Output File Documentation, Version 2009* (Arnold et al., Texas Water Resources Institute TR-365) and curated as described in the paper.

| Entity type | Count | Main attributes |
|---|---:|---|
| `File` | 52 | `name`, `alias`, `category` (input/output), `description`, spatial and temporal scales |
| `Parameter` | 1,192 | `code`, `parent_file`, `full_name`, `description`, `units`, `data_type`, `value_range`, `related_processes`, `source_reference` |
| `Scenario` | 75 | `name`, `description`, `spatial_scale`, `temporal_scale`, `process_focus` |

| Relation type | Count |
|---|---:|
| `FILE_HAS_PARAMETER` | 1,192 |
| `PARAMETER_SUPPORTS_SCENARIO` | 195 |
| `FILE_SUPPORTS_SCENARIO` | 86 |

Every parameter entity is conditioned on its parent file: its identifier is `param:<file>:<code>`, for example `param:OUTPUT.RCH:TOTNkg`. The `FILE_HAS_PARAMETER` relations define the feasible space Ω of 1,192 valid file–parameter pairs that is used to constrain and to validate predictions. Four reach-output variables of later SWAT revisions (`TOTNkg`, `TOTPkg`, `NO3ConcMg/l`, `WTMPdegc` of `OUTPUT.RCH`) are marked with the note `supplemented output variable`.

File names, parameter codes, identifiers, and relations are those used in the experiments. The descriptive text attributes are given in English in this release.

## Benchmark sample (`swat_qa_sample90.json`)

A sample of 30 Easy, 30 Medium, and 30 Hard questions of the final benchmark (23 from the development subset and 67 from the test set). The answers and part of the questions differ from the sample of release 1.1.0, which this file replaces. It includes the three example questions of Table 2 of the paper (`Q_0014`, `Q_AUTO_E3F1FB`, `Q_0103`).

```json
{
  "query_id": "Q_0001",
  "difficulty": "Easy",
  "question": "What is the sediment yield of each subbasin?",
  "ground_truth_paths": [{"file": "OUTPUT.SUB", "parameter": "SYLD"}]
}
```

`ground_truth_paths` is the gold-standard set of file–parameter pairs. File names and parameter codes follow the graph; they are matched case-insensitively after the normalization described in the paper (`swat_qa/text.py`).

Difficulty levels: Easy questions name files, parameter codes, or terms close to the documentation; Medium questions describe processes without naming the target parameters; Hard questions describe composite tasks that span several processes and files.
