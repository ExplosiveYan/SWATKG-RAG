"""Figures of the revised manuscript, drawn from EVAL_OUT/evaluation.json (default: output/experiment/revision/eval)."""
from __future__ import annotations
import json, os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

EV = json.loads((Path(os.environ.get("EVAL_OUT", "output/experiment/revision/eval")) / "evaluation.json").read_text(encoding="utf-8"))
PIC = Path("Template_for_submissions_to_Scientific_Reports/pic"); PIC.mkdir(parents=True, exist_ok=True)
MODELS = [("deepseek-v4-flash", "DeepSeek-V4-Flash"), ("qwen3.6-35b", "Qwen3.6-35B-A3B"), ("qwen3.8-27b-w8a8", "Qwen3.8-27B")]
METHODS = [("llm_only", "LLM-only"), ("text_rag", "Text-RAG"), ("flat", "SWATKG-RAG"), ("router", "SWATKG-RAG-R")]
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
TYPES = [("SHR_file", "Nonexistent file", "#2a78d6"), ("SHR_param", "Nonexistent parameter", "#eb6834"), ("SHR_assoc", "Incorrect file–parameter association", "#1baf7a")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": INK2,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})


def hallucination_bars():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.1), sharey=True, sharex=True)
    for ax, (m, mn) in zip(axes, MODELS):
        for i, (k, kn) in enumerate(METHODS):
            d = EV["mean_std"][f"{k}|{m}"]; left = 0.0
            for key, _, col in TYPES:
                v = 100 * d[key][0]
                ax.barh(i, v, left=left, height=0.56, color=col, edgecolor=SURF, linewidth=1.0)
                left += v
            tot = 100 * d["SHR"][0]
            ax.text(left + 1.5, i, f"{tot:.1f}%" if tot >= 1 else f"{tot:.2f}%", va="center", ha="left", color=INK, fontsize=7.5)
        ax.set_title(mn, fontsize=8.5, color=INK, loc="left", pad=6)
        ax.set_xlim(0, 112); ax.set_xticks([0, 25, 50, 75, 100]); ax.invert_yaxis()
        ax.xaxis.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True); ax.tick_params(length=0)
        ax.set_yticks(range(len(METHODS))); ax.set_yticklabels([n for _, n in METHODS])
    axes[1].set_xlabel("Share of predicted file–parameter pairs (%)")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in TYPES], labels=[n for _, n, _ in TYPES], loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.24), handlelength=1.1, handleheight=0.9, columnspacing=1.8, labelcolor=INK2)
    fig.subplots_adjust(wspace=0.08)
    fig.savefig(PIC / "structural_hallucination_type_stacked_bar.pdf", bbox_inches="tight"); fig.savefig(PIC / "structural_hallucination_type_stacked_bar.png", dpi=200, bbox_inches="tight"); plt.close(fig)


def difficulty_heatmap():
    cmap = LinearSegmentedColormap.from_list("blue", ["#f3f8fe", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    rows = [(m, mn, k, kn) for m, mn in MODELS for k, kn in METHODS]; cols = ["Easy", "Medium", "Hard"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 4.3), sharey=True)
    for ax, (metric, title) in zip(axes, [("F1", "Pair-level F1"), ("EM", "Exact Match")]):
        M = np.array([[EV["by_group"][f"{k}|{m}"][c][metric] for c in cols] for m, _, k, _ in rows])
        im = ax.imshow(M, cmap=cmap, vmin=0, vmax=0.9, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=7.5, color="#ffffff" if M[i, j] > 0.42 else INK)
        ax.set_xticks(range(3)); ax.set_xticklabels(cols); ax.xaxis.tick_top(); ax.tick_params(length=0)
        ax.set_title(title, fontsize=8.5, color=INK, pad=18)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([kn for *_, kn in rows])
        for b in (3.5, 7.5): ax.axhline(b, color=SURF, linewidth=3)
        ax.set_xticks(np.arange(-.5, 3, 1), minor=True); ax.set_yticks(np.arange(-.5, len(rows), 1), minor=True)
        ax.grid(which="minor", color=SURF, linewidth=1.2); ax.tick_params(which="minor", length=0)
        for sp in ax.spines.values(): sp.set_visible(False)
    for g, (_, mn) in enumerate(MODELS):
        axes[0].text(-0.62, (g * 4 + 1.5) / 12, mn, transform=axes[0].transAxes if False else axes[0].get_yaxis_transform(), rotation=90, ha="center", va="center", fontsize=8, color=INK) if False else None
        axes[0].annotate(mn, xy=(-0.50, 1 - (g * 4 + 2) / 12), xycoords="axes fraction", rotation=90, ha="center", va="center", fontsize=8, color=INK)
    cb = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02); cb.outline.set_visible(False); cb.ax.tick_params(length=0, labelsize=7, colors=MUTED)
    fig.savefig(PIC / "difficulty_performance_heatmap.pdf", bbox_inches="tight"); fig.savefig(PIC / "difficulty_performance_heatmap.png", dpi=200, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    hallucination_bars(); difficulty_heatmap(); print("figures written")
