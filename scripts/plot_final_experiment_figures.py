from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ERROR_TYPES = (
    "nonexistent_file",
    "nonexistent_parameter",
    "wrong_file_parameter_owner",
    "candidate_outside_output",
)

ERROR_LABELS = {
    "nonexistent_file": "Nonexistent file",
    "nonexistent_parameter": "Nonexistent parameter",
    "wrong_file_parameter_owner": "Invalid file-parameter association",
    "candidate_outside_output": "Out-of-candidate valid pair",
}

ERROR_COLORS = {
    "nonexistent_file": "#D55E00",
    "nonexistent_parameter": "#E69F00",
    "wrong_file_parameter_owner": "#009E73",
    "candidate_outside_output": "#0072B2",
}

METHOD_ORDER = (
    "LLM-only",
    "Text RAG",
    "Flat Entity-RAG",
    "Hierarchical KG-RAG",
)

METHOD_LABELS = {
    "LLM-only": "LLM-only",
    "Text RAG": "Text-RAG",
    "Flat Entity-RAG": "Flat\nEntity-RAG",
    "Hierarchical KG-RAG": "SWATKG-RAG",
}

DIFFICULTY_ORDER = ("Easy", "Medium", "Hard")

EVAL_REPORTS = (
    ("LLM-only", "llm_only_eval_golden.json"),
    ("Text RAG", "text_rag_eval_golden.json"),
    ("Flat Entity-RAG", "ablation_flat_eval.json"),
    ("Hierarchical KG-RAG", "ablation_hierarchical_eval.json"),
)

PERFORMANCE_METRICS = (
    ("f1", "F1 score"),
    ("exact_match", "Exact match"),
)


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 12,
            "axes.titlesize": 12,
            "axes.labelsize": 12,
            "legend.fontsize": 12,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> Mapping[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def ordered_present_methods(methods: Iterable[str]) -> List[str]:
    method_set = set(methods)
    ordered = [method for method in METHOD_ORDER if method in method_set]
    ordered.extend(sorted(method for method in method_set if method not in set(ordered)))
    return ordered


def plot_hallucination_type_stacked_bar(input_dir: Path, output_path: Path) -> None:
    rows = read_csv_rows(input_dir / "hallucination_type_rows.csv")
    method_error_rates: Dict[str, Dict[str, float]] = {}

    for row in rows:
        method = row["method"]
        error_type = row["error_type"]
        method_error_rates.setdefault(method, {kind: 0.0 for kind in ERROR_TYPES})
        method_error_rates[method][error_type] = float(row["rate"]) * 100.0

    methods = ordered_present_methods(method_error_rates)
    x_positions = np.arange(len(methods))
    bottoms = np.zeros(len(methods))

    fig, ax = plt.subplots(figsize=(7.2, 4.15), constrained_layout=True)
    for error_type in ERROR_TYPES:
        values = np.array([method_error_rates[method].get(error_type, 0.0) for method in methods])
        ax.bar(
            x_positions,
            values,
            bottom=bottoms,
            width=0.62,
            color=ERROR_COLORS[error_type],
            edgecolor="white",
            linewidth=0.6,
            label=ERROR_LABELS[error_type],
        )
        bottoms += values

    for x_pos, total_rate in zip(x_positions, bottoms):
        ax.text(
            x_pos,
            total_rate + 1.2,
            f"{total_rate:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#172033",
        )

    ax.set_title("Structural hallucination type distribution")
    ax.set_ylabel("Share of predicted pairs (%)")
    ax.set_xticks(x_positions)
    ax.set_xticklabels([METHOD_LABELS.get(method, method) for method in methods])
    y_limit = min(100.0, max(20.0, float(np.max(bottoms)) * 1.22))
    ax.set_ylim(0, y_limit)
    ax.yaxis.grid(True, color="#E5E7EB", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, ncol=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def _rounded_vmax(values: np.ndarray) -> float:
    max_value = float(np.max(values))
    if max_value <= 0:
        return 1.0
    return min(1.0, max(0.05, math.ceil(max_value * 20.0) / 20.0))


def _difficulty_matrix(input_dir: Path, metric: str) -> Tuple[List[str], np.ndarray]:
    methods: List[str] = []
    rows: List[List[float]] = []
    for method, file_name in EVAL_REPORTS:
        report_path = input_dir / file_name
        if not report_path.exists():
            continue
        report = read_json(report_path)
        difficulty_breakdown = report.get("difficulty_breakdown", {})
        methods.append(method)
        rows.append(
            [
                float(difficulty_breakdown.get(difficulty, {}).get(metric, 0.0))
                for difficulty in DIFFICULTY_ORDER
            ]
        )
    return methods, np.array(rows, dtype=float)


def plot_difficulty_performance_heatmap(input_dir: Path, output_path: Path) -> None:
    fig, axes = plt.subplots(
        1,
        len(PERFORMANCE_METRICS),
        figsize=(8.8, 3.3),
        constrained_layout=True,
    )
    if len(PERFORMANCE_METRICS) == 1:
        axes = [axes]

    for ax, (metric, title) in zip(axes, PERFORMANCE_METRICS):
        methods, values = _difficulty_matrix(input_dir, metric)
        vmax = _rounded_vmax(values)
        image = ax.imshow(values, cmap="YlGnBu", vmin=0.0, vmax=vmax, aspect="auto")

        ax.set_title(title)
        ax.set_xticks(np.arange(len(DIFFICULTY_ORDER)))
        ax.set_xticklabels(DIFFICULTY_ORDER)
        ax.set_yticks(np.arange(len(methods)))
        ax.set_yticklabels([METHOD_LABELS.get(method, method).replace("\n", " ") for method in methods])
        ax.tick_params(axis="both", length=0)

        for row_idx in range(values.shape[0]):
            for col_idx in range(values.shape[1]):
                value = values[row_idx, col_idx]
                text_color = "white" if value >= vmax * 0.62 else "#172033"
                ax.text(
                    col_idx,
                    row_idx,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=8,
                    fontweight="bold" if value == np.max(values) else "normal",
                )

        ax.set_xlabel("Question difficulty")
        if ax is axes[0]:
            ax.set_ylabel("Method")

        colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.035)
        colorbar.ax.tick_params(labelsize=7)

    fig.suptitle("Performance across question difficulty levels", fontsize=11, y=1.05)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render final SWAT-KG experiment figures as publication-ready PDF files."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("output/experiment/final"),
        help="Directory containing final experiment CSV/JSON outputs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/experiment/final"),
        help="Directory where PDF figures will be written.",
    )
    parser.add_argument(
        "--hallucination-output",
        default="structural_hallucination_type_stacked_bar.pdf",
        help="Filename for the hallucination type stacked bar PDF.",
    )
    parser.add_argument(
        "--heatmap-output",
        default="difficulty_performance_heatmap.pdf",
        help="Filename for the difficulty performance heatmap PDF.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_matplotlib()

    hallucination_pdf = args.output_dir / args.hallucination_output
    heatmap_pdf = args.output_dir / args.heatmap_output

    plot_hallucination_type_stacked_bar(args.input_dir, hallucination_pdf)
    plot_difficulty_performance_heatmap(args.input_dir, heatmap_pdf)

    print(f"Wrote {hallucination_pdf}")
    print(f"Wrote {heatmap_pdf}")


if __name__ == "__main__":
    main()
