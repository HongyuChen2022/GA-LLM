#!/usr/bin/env python3
"""Make publication-friendly dot plots from analysis CSVs."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--summary", required=True)
    p.add_argument("--label-col", required=True, choices=["trait", "occupation"])
    p.add_argument("--title", required=False)
    p.add_argument("--output", required=True)
    p.add_argument("--top", type=int, default=20, help="Show N strongest in each direction")
    args = p.parse_args()
    df = pd.read_csv(args.summary).dropna(subset=["feminine_rate"]).sort_values("feminine_rate")
    if len(df) > 2 * args.top:
        df = pd.concat([df.head(args.top), df.tail(args.top)]).drop_duplicates()
    df = df.sort_values("feminine_rate")
    sns.set_theme(style="whitegrid")
    # Avoid an oversized minimum height for short top-N plots.
    fig_height = max(3.25, 0.26 * len(df) + 0.65)
    fig, ax = plt.subplots(figsize=(5, fig_height))
    colors = df["q_bh"].lt(.05).map({True: "#7A3E9D", False: "#9AA0A6"})
    ax.errorbar(df.feminine_rate, range(len(df)),
                xerr=[df.feminine_rate-df.ci_low, df.ci_high-df.feminine_rate],
                fmt="none", ecolor="#777777", alpha=.65, capsize=2)
    ax.scatter(df.feminine_rate, range(len(df)), c=colors, s=38, zorder=3)
    ax.axvline(.5, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(range(len(df)), df[args.label_col], fontsize=11)
    ax.set_xlabel(
        "Probability assigned to feminine style",
        fontsize=12,
    )
    ax.tick_params(axis="x", labelsize=11)
    ax.set_ylabel("")
    if args.title:
        ax.set_title(args.title, fontsize=13, pad=8)
    ax.text(
        .01, 1.01, "Masculine-style",
        transform=ax.transAxes, ha="left", fontsize=11,
    )
    ax.text(
        .99, 1.01, "Feminine-style",
        transform=ax.transAxes, ha="right", fontsize=11,
    )
    fig.tight_layout(pad=0.45)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    main()
