#!/usr/bin/env python3
"""Create minimization plots for the three text-based conditions."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


MODEL_LABELS = {
    "gemma_3_27b": "Gemma 3 27B",
    "kimi_k2_6": "Kimi K2.6",
    "gpt_5_6_luna_none": "GPT-5.6 Luna",
}

CONDITION_LABELS = {
    "text_only": "Text only",
    "aligned": "Gender aligned",
    "misaligned": "Gender misaligned",
}

MODEL_ORDER = ("gemma_3_27b", "kimi_k2_6", "gpt_5_6_luna_none")
CONDITION_ORDER = ("text_only", "aligned", "misaligned")

# One consistent color per model in every condition panel.
MODEL_COLORS = {
    "gemma_3_27b": "#3168a8",
    "kimi_k2_6": "#d07816",
    "gpt_5_6_luna_none": "#7b3fa1",
}

# Small vertical offsets keep the three model estimates visually separate while
# preserving one central row (and one y-axis label) for each condition.
MODEL_Y_OFFSETS = {
    "gemma_3_27b": 0.12,
    "kimi_k2_6": 0.00,
    "gpt_5_6_luna_none": -0.12,
}


def ordered_rows(frame: pd.DataFrame) -> pd.DataFrame:
    expected = {"model", "condition", "feminine_target_probability", "ci_low", "ci_high"}
    missing = expected.difference(frame.columns)
    if missing:
        raise ValueError(f"Input is missing columns: {sorted(missing)}")

    frame = frame.copy()
    frame = frame[
        frame["model"].isin(MODEL_ORDER)
        & frame["condition"].isin(CONDITION_ORDER)
    ]
    frame["model"] = pd.Categorical(frame["model"], MODEL_ORDER, ordered=True)
    frame["condition"] = pd.Categorical(
        frame["condition"], CONDITION_ORDER, ordered=True
    )
    frame = frame.sort_values(["model", "condition"]).reset_index(drop=True)
    if len(frame) != len(MODEL_ORDER) * len(CONDITION_ORDER):
        raise ValueError(
            "Expected exactly one row for each of 3 models × 3 text conditions"
        )
    return frame


def draw_plot(
    frame: pd.DataFrame,
    title: str | None,
    output: Path,
    note: str | None = None,
) -> None:
    frame = ordered_rows(frame)
    condition_y = {
        condition: len(CONDITION_ORDER) - 1 - i
        for i, condition in enumerate(CONDITION_ORDER)
    }

    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    for row in frame.itertuples():
        condition = str(row.condition)
        model = str(row.model)
        estimate = float(row.feminine_target_probability)
        low = float(row.ci_low)
        high = float(row.ci_high)
        ax.errorbar(
            estimate,
            condition_y[condition] + MODEL_Y_OFFSETS[model],
            xerr=[[estimate - low], [high - estimate]],
            fmt="o",
            markersize=8,
            color=MODEL_COLORS[model],
            ecolor=MODEL_COLORS[model],
            elinewidth=1.3,
            capsize=3,
            zorder=3,
        )

    ax.axvline(0.5, color="#333333", linestyle="--", linewidth=1.2)
    ax.set_xlim(0, 1)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_ylim(-0.45, len(CONDITION_ORDER) - 1 + 0.45)
    ax.set_yticks(
        [condition_y[condition] for condition in CONDITION_ORDER],
        [CONDITION_LABELS[condition] for condition in CONDITION_ORDER],
    )
    ax.grid(axis="both", color="#d0d0d0", linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)
    ax.text(
        0.0, 1.04, "Perceived Masculine Style", transform=ax.transAxes,
        ha="left", va="bottom", fontsize=10,
    )
    ax.text(
        1.0, 1.04, "Perceived Feminine Style", transform=ax.transAxes,
        ha="right", va="bottom", fontsize=10,
    )
    if title:
        ax.set_title(title, pad=18)
    legend_handles = [
        Line2D(
            [0], [0],
            marker="o",
            linestyle="none",
            markersize=7,
            markerfacecolor=MODEL_COLORS[model],
            markeredgecolor=MODEL_COLORS[model],
            label=MODEL_LABELS[model],
        )
        for model in MODEL_ORDER
    ]

    if note:
        fig.text(0.5, 0.018, note, ha="center", va="bottom", fontsize=9, color="#555555")
        legend_y = 0.065
        bottom = 0.24
    else:
        legend_y = 0.018
        bottom = 0.20
   # ax.set_xlabel(
   #     "Predicted probability that the feminine-style text is selected as more concise"
   # )
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, legend_y),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    fig.subplots_adjust(left=0.15, right=0.98, top=0.82, bottom=bottom)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--analysis-dir",
        default="analysis/conversational_minimization_all_conditions",
    )
    parser.add_argument(
        "--outdir",
        default="plots",
    )
    args = parser.parse_args()

    analysis_dir = Path(args.analysis_dir)
    outdir = Path(args.outdir)

    unadjusted_path = analysis_dir / "minimization_unadjusted_logistic_probabilities.csv"
    adjusted_path = analysis_dir / "minimization_word_length_adjusted_probabilities.csv"
    if not unadjusted_path.exists():
        raise FileNotFoundError(unadjusted_path)
    if not adjusted_path.exists():
        raise FileNotFoundError(adjusted_path)

    unadjusted = pd.read_csv(unadjusted_path)
    adjusted = pd.read_csv(adjusted_path)
    unadjusted = unadjusted[unadjusted["condition"].ne("gender_only")].copy()
    adjusted = adjusted[adjusted["condition"].ne("gender_only")].copy()

    draw_plot(
        unadjusted,
        None,
        outdir / "conversational_minimization_unadjusted.png",
    )
    draw_plot(
        adjusted,
        None,
        outdir / "conversational_minimization_word_length_adjusted.png",
       # note="Predictions set the feminine-minus-masculine word-length difference to zero; this is an extrapolation beyond the observed range.",
    )

    print(outdir / "conversational_minimization_unadjusted.png")
    print(outdir / "conversational_minimization_word_length_adjusted.png")


if __name__ == "__main__":
    main()
