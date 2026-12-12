from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns


MODEL_ORDER = ["Gemma 3 27B", "Kimi K2.6", "GPT-5.6 Luna"]
MODEL_COLORS = {
    "Gemma 3 27B": "#3366A8",
    "Kimi K2.6": "#D17A22",
    "GPT-5.6 Luna": "#7A3E9D",
}
TERM_LABELS = {
    "favorability_z": "Favorability",
    "valence_z": "Valence",
    "arousal_z": "Arousal",
    "dominance_z": "Dominance",
    "occ_prestige_title_z": "Occupational prestige",
}


def validate(data: pd.DataFrame) -> None:
    required = {
        "model", "dataset", "term", "marginal_effect",
        "marginal_effect_ci_low", "marginal_effect_ci_high",
        "marginal_effect_q_bh",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")


def plot_dataset(
    data: pd.DataFrame,
    dataset: str,
    title: str,
    output: Path,
) -> None:
    selected = data.loc[data["dataset"].eq(dataset)].copy()
    if selected.empty:
        raise ValueError(f"No rows found for dataset {dataset!r}")
    term_order = [term for term in TERM_LABELS if term in set(selected["term"])]
    selected["term"] = pd.Categorical(selected["term"], term_order, ordered=True)
    selected["model"] = pd.Categorical(selected["model"], MODEL_ORDER, ordered=True)
    selected = selected.sort_values(["term", "model"])

    sns.set_theme(style="whitegrid", context="notebook")
    height = max(4.6, 1.35 * len(term_order) + 2.2)
    fig, axis = plt.subplots(figsize=(8.7, height))
    offsets = dict(zip(MODEL_ORDER, [-0.22, 0.0, 0.22]))

    for term_index, term in enumerate(term_order):
        term_rows = selected.loc[selected["term"].eq(term)]
        for _, row in term_rows.iterrows():
            model = str(row["model"])
            estimate = float(row["marginal_effect"])
            low = float(row["marginal_effect_ci_low"])
            high = float(row["marginal_effect_ci_high"])
            significant = float(row["marginal_effect_q_bh"]) < 0.05
            y = term_index + offsets[model]
            color = MODEL_COLORS[model]
            axis.errorbar(
                estimate,
                y,
                xerr=np.array([[estimate - low], [high - estimate]]),
                fmt="o",
                markerfacecolor=color if significant else "white",
                markeredgecolor=color,
                markeredgewidth=1.7,
                color=color,
                ecolor=color,
                capsize=3,
                markersize=7,
                linewidth=1.5,
                zorder=3,
            )
            axis.annotate(
                f"{estimate:+.3f}",
                (estimate, y),
                xytext=(7 if estimate >= 0 else -7, -10),
                textcoords="offset points",
                ha="left" if estimate >= 0 else "right",
                fontsize=8,
                color=color,
            )

    combined = pd.concat([
        selected["marginal_effect_ci_low"], selected["marginal_effect_ci_high"]
    ]).astype(float)
    limit = max(0.025, combined.abs().max() * 1.25)
    axis.axvline(0, color="black", linestyle="--", linewidth=1)
    axis.set_xlim(-limit, limit)
    axis.set_yticks(range(len(term_order)))
    axis.set_yticklabels([TERM_LABELS[term] for term in term_order])
    axis.invert_yaxis()
    axis.set_xlabel(
        "Average marginal effect on probability of feminine-style assignment\n"
        "for a one-SD increase in the human-rated predictor"
    )
    axis.set_ylabel("")
    axis.set_title(title)

    legend_handles = [
        Line2D([0], [0], marker="o", linestyle="-", color=MODEL_COLORS[model],
               markerfacecolor=MODEL_COLORS[model], label=model)
        for model in MODEL_ORDER
    ]
    legend_handles.extend([
        Line2D([0], [0], marker="o", linestyle="none", color="#444444",
               markerfacecolor="#444444", label="BH-adjusted q < .05"),
        Line2D([0], [0], marker="o", linestyle="none", color="#444444",
               markerfacecolor="white", markeredgewidth=1.5,
               label="BH-adjusted q ≥ .05"),
    ])
    axis.legend(handles=legend_handles, loc="best", frameon=True, fontsize=8)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="regression_models/focal_human_rating_effects.csv",
    )
    parser.add_argument("--outdir", default="figures/human_rating_effects")
    args = parser.parse_args()

    data = pd.read_csv(args.input)
    validate(data)
    outdir = Path(args.outdir)
    plot_dataset(
        data, "personality", "Personality Favorability and Style Assignment",
        outdir / "personality_favorability_effects.png",
    )
    plot_dataset(
        data, "leadership", "Leadership VAD and Style Assignment",
        outdir / "leadership_vad_effects.png",
    )
    plot_dataset(
        data, "occupation", "Occupational Prestige and Style Assignment",
        outdir / "occupation_prestige_effects.png",
    )


if __name__ == "__main__":
    main()
