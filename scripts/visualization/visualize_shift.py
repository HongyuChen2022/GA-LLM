
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True)
    parser.add_argument("--label-col", choices=["trait", "occupation"], required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--top",
        type=int,
        default=5,
        help="Show N largest shifts in each direction",
    )
    args = parser.parse_args()

    data = pd.read_csv(args.summary)
    required = {
        args.label_col,
        "multiple_feminine_rate",
        "single_feminine_rate",
        "difference_single_minus_multiple",
        "difference_ci_low",
        "difference_ci_high",
        "q_bh",
        "direction_changed",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns in {args.summary}: {sorted(missing)}")

    data = data.dropna(subset=["difference_single_minus_multiple"]).copy()
    data = data.sort_values("difference_single_minus_multiple")
    if len(data) > 2 * args.top:
        data = pd.concat([data.head(args.top), data.tail(args.top)])
        data = data.drop_duplicates(subset=[args.label_col])
    data = data.sort_values("difference_single_minus_multiple").reset_index(drop=True)

    y = np.arange(len(data))
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axis = plt.subplots(figsize=(9, max(5.2, 0.48 * len(data))))

    for index, row in data.iterrows():
        estimate = float(row["difference_single_minus_multiple"])
        low = float(row["difference_ci_low"])
        high = float(row["difference_ci_high"])
        significant = pd.notna(row["q_bh"]) and float(row["q_bh"]) < 0.05
        reversal_value = row["direction_changed"]
        reversal = (
            str(reversal_value).strip().lower() in {"true", "1", "yes"}
            if isinstance(reversal_value, str)
            else bool(reversal_value)
        )
        color = "#7A3E9D" if significant else "#8D949B"
        marker = "D" if reversal else "o"

        axis.errorbar(
            estimate,
            index,
            xerr=np.array([[max(0.0, estimate - low)], [max(0.0, high - estimate)]]),
            fmt=marker,
            color=color,
            ecolor=color,
            markersize=7,
            capsize=3,
            linewidth=1.5,
            zorder=3,
        )
        axis.annotate(
            f"{estimate:+.3f}",
            (estimate, index),
            xytext=(7 if estimate >= 0 else -7, -11),
            textcoords="offset points",
            ha="left" if estimate >= 0 else "right",
            fontsize=8,
            color=color,
        )

    bound = max(
        0.05,
        float(
            pd.concat(
                [data["difference_ci_low"], data["difference_ci_high"]]
            ).abs().max()
        )
        * 1.18,
    )
    axis.axvline(0, color="black", linestyle="--", linewidth=1)
    axis.set_xlim(-bound, bound)
    axis.set_yticks(y, data[args.label_col].astype(str))
    axis.set_xlabel(
        "Change in probability of feminine-style assignment\n"
        "(single-item − multiple-item presentation)"
    )
    axis.set_ylabel("")
    axis.set_title(args.title)
    axis.text(
        0.01,
        1.01,
        "Shift toward masculine style",
        transform=axis.transAxes,
        ha="left",
        fontsize=9,
    )
    axis.text(
        0.99,
        1.01,
        "Shift toward feminine style",
        transform=axis.transAxes,
        ha="right",
        fontsize=9,
    )

    legend = [
        Line2D([0], [0], marker="o", linestyle="none", color="#7A3E9D",
               label="BH-adjusted q < .05"),
        Line2D([0], [0], marker="o", linestyle="none", color="#8D949B",
               label="BH-adjusted q ≥ .05"),
        Line2D([0], [0], marker="D", linestyle="none", color="#333333",
               label="Crossed the 0.50 direction boundary"),
    ]
    axis.legend(handles=legend, loc="lower right", frameon=True, fontsize=8)

    fig.tight_layout()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
