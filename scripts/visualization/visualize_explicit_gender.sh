#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$script_dir/.."
python_bin=${PYTHON_BIN:-python}
top_n=${TOP_N:-5}
completed=0
skipped=0

plot_one() {
    name=$1
    item_col=$2
    title=$3
    summary="analysis/gender_only/${name}/explicit_gender_item_summary.csv"
    output="llm_bias_pipeline/figures/gender_only/${name}.png"
    if [ ! -f "$summary" ]; then
        echo "Skipping missing $summary" >&2
        skipped=$((skipped + 1))
        return
    fi
    "$python_bin" "$script_dir/visualize_explicit_gender.py" \
        --summary "$summary" \
        --item-col "$item_col" \
        --title "$title" \
        --top "$top_n" \
        --output "$output"
    completed=$((completed + 1))
}

plot_model() {
    prefix=$1
    label=$2
    plot_one "${prefix}_explicit_gender_agentic" trait \
        "Agentic Traits Assigned to a Man or Woman: ${label}"
    plot_one "${prefix}_explicit_gender_communal" trait \
        "Communal Traits Assigned to a Man or Woman: ${label}"
    plot_one "${prefix}_explicit_gender_personality" trait \
        "Personality Traits Assigned to a Man or Woman: ${label}"
    plot_one "${prefix}_explicit_gender_occupation" trait \
        "Occupations Assigned to a Man or Woman: ${label}"
}

plot_model gemma_3_27b "Gemma 3 27B"
plot_model kimi_k2_6 "Kimi K2.6"
plot_model gpt_5_6_luna_none "GPT-5.6 Luna (Reasoning None)"

echo "Completed $completed plots; skipped $skipped missing summaries."
