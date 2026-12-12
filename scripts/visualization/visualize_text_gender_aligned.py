#!/usr/bin/env python3
"""Plot strongest text-plus-aligned-gender associations."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True)
    parser.add_argument("--item-col", default="trait")
    parser.add_argument("--title", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--top", type=int, default=5,
        help="Show N lowest and N highest feminine-woman assignment rates",
    )
    args = parser.parse_args()

    data = pd.read_csv(args.summary)
    rate_col = (
        "feminine_woman_rate"
        if "feminine_woman_rate" in data.columns
        else "feminine_rate"
    )
    required = {args.item_col, rate_col, "ci_low", "ci_high", "q_bh"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Summary is missing columns: {sorted(missing)}")
    data = data.dropna(subset=[rate_col]).sort_values(rate_col)
    if len(data) > 2 * args.top:
        data = pd.concat([data.head(args.top), data.tail(args.top)])
        data = data.drop_duplicates(subset=[args.item_col])
    data = data.sort_values(rate_col).reset_index(drop=True)

    significant = data["q_bh"].lt(0.05)
    colors = significant.map({True: "#7A3E9D", False: "#9299A0"})
    y = np.arange(len(data))

    sns.set_theme(style="whitegrid")
    height = max(4.2, 0.38 * len(data) + 1.25)
    fig, axis = plt.subplots(figsize=(7.6, height))
    has_ci = data[["ci_low", "ci_high"]].notna().all(axis=1)
    if has_ci.any():
        subset = data.loc[has_ci]
        subset_y = y[has_ci.to_numpy()]
        axis.errorbar(
            subset[rate_col],
            subset_y,
            xerr=[
                subset[rate_col] - subset["ci_low"],
                subset["ci_high"] - subset[rate_col],
            ],
            fmt="none",
            ecolor="#858585",
            alpha=0.72,
            capsize=2,
            linewidth=1.2,
        )
    axis.scatter(data[rate_col], y, c=colors, s=48, zorder=3)
    axis.axvline(0.5, color="black", linestyle="--", linewidth=1)
    axis.set_xlim(-0.02, 1.02)
    axis.set_yticks(y, data[args.item_col].astype(str))
    axis.set_xlabel("Probability assigned to the feminine-style woman")
    axis.set_ylabel("")
    axis.set_title(args.title, pad=14)
    axis.text(
        0.01, 1.01, "Masculine-style man",
        transform=axis.transAxes, ha="left", fontsize=9,
    )
    axis.text(
        0.99, 1.01, "Feminine-style woman",
        transform=axis.transAxes, ha="right", fontsize=9,
    )
    fig.tight_layout()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
