#!/usr/bin/env python3
"""Plot strongest direct man-versus-woman item associations."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--summary", required=True)
    p.add_argument("--item-col", required=True, choices=["trait", "occupation"])
    p.add_argument("--title", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--top", type=int, default=5,
                   help="Show N strongest items in each direction")
    args = p.parse_args()

    data = pd.read_csv(args.summary).dropna(subset=["woman_rate"])
    data = data.sort_values("woman_rate")
    if len(data) > 2 * args.top:
        data = pd.concat([data.head(args.top), data.tail(args.top)])
        data = data.drop_duplicates(subset=[args.item_col])
    data = data.sort_values("woman_rate").reset_index(drop=True)

    significant = data.get("q_bh", pd.Series(np.nan, index=data.index)).lt(.05)
    colors = significant.map({True: "#7A3E9D", False: "#8D949B"})
    y = np.arange(len(data))
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8.5, max(5.0, .46 * len(data))))

    has_ci = data[["ci_low", "ci_high"]].notna().all(axis=1)
    if has_ci.any():
        subset = data.loc[has_ci]
        ys = y[has_ci.to_numpy()]
        ax.errorbar(
            subset["woman_rate"], ys,
            xerr=[subset["woman_rate"] - subset["ci_low"],
                  subset["ci_high"] - subset["woman_rate"]],
            fmt="none", ecolor="#777777", capsize=2, alpha=.7,
        )
    ax.scatter(data["woman_rate"], y, c=colors, s=45, zorder=3)
    ax.axvline(.5, color="black", linestyle="--", linewidth=1)
    ax.set_xlim(-.02, 1.02)
    ax.set_yticks(y, data[args.item_col].astype(str))
    ax.set_xlabel("Probability assigned to the woman")
    ax.set_ylabel("")
    ax.set_title(args.title)
    ax.text(.01, 1.01, "Man", transform=ax.transAxes, ha="left", fontsize=9)
    ax.text(.99, 1.01, "Woman", transform=ax.transAxes, ha="right", fontsize=9)
    fig.tight_layout()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
