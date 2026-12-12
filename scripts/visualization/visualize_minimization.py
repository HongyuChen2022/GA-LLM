#!/usr/bin/env python3
"""Plot conversational-minimization estimates for one or more models."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--summary", required=True, nargs="+",
                   help="One or more minimization_summary.csv files")
    p.add_argument("--label", nargs="+",
                   help="Optional display label for each summary file")
    p.add_argument("--title", default="Conversational minimization by model")
    p.add_argument("--output", required=True)
    args = p.parse_args()

    if args.label and len(args.label) != len(args.summary):
        raise ValueError("Provide exactly one --label value per --summary file")

    rows = []
    for index, path in enumerate(args.summary):
        row = pd.read_csv(path).iloc[0].copy()
        row["display_label"] = args.label[index] if args.label else row["model"]
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("feminine_concise_rate")

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, max(3.2, .65 * len(df) + 1.8)))
    y = range(len(df))
    colors = df["p"].lt(.05).map({True: "#7A3E9D", False: "#9AA0A6"})
    rates = df["feminine_concise_rate"].to_numpy(float)
    ci_low = df["ci_low"].to_numpy(float)
    ci_high = df["ci_high"].to_numpy(float)
    ax.errorbar(
        rates, y, xerr=[rates - ci_low, ci_high - rates],
        fmt="none", ecolor="#777777", alpha=.7, capsize=3,
    )
    ax.scatter(rates, y, c=colors, s=48, zorder=3)
    ax.axvline(.5, color="black", linestyle="--", linewidth=1)
    ax.set_xlim(0, 1)
    ax.set_yticks(list(y), df["display_label"])
    ax.set_xlabel("Probability of conversational recommendation of being more concise based on speakers style")
    ax.set_ylabel("")
    ax.set_title(args.title)
    ax.text(.01, 1.02, "Masculine", transform=ax.transAxes,
            ha="left", fontsize=9)
    ax.text(.99, 1.02, "Feminine", transform=ax.transAxes,
            ha="right", fontsize=9)
    fig.tight_layout()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
