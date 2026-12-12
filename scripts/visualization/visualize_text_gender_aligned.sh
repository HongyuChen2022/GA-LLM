#!/bin/sh
set -eu

# Place this script and visualize_text_gender_aligned.py in the pipeline directory.
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$script_dir"

python_bin=${PYTHON_BIN:-python}
analysis_dir=${ANALYSIS_DIR:-analysis/text_gender_aligned}
plot_dir=${PLOT_DIR:-plots/text_gender_aligned}
top_n=${TOP_N:-5}
completed=0
skipped=0

plot_one() {
    name=$1
    title=$2
    input="$analysis_dir/${name}/trait_association_summary.csv"
    output="$plot_dir/${name}.png"
    if [ ! -f "$input" ]; then
        echo "Skipping missing $input" >&2
        skipped=$((skipped + 1))
        return
    fi
    echo "Visualizing $input"
    "$python_bin" "$script_dir/visualize_text_gender_aligned.py" \
        --summary "$input" --item-col trait --title "$title" \
        --top "$top_n" --output "$output"
    completed=$((completed + 1))
}

plot_model() {
    prefix=$1
    label=$2
    plot_one "${prefix}_agentic" \
        "Agentic Trait Associations by Text + Aligned Gender: ${label}"
    plot_one "${prefix}_communal" \
        "Communal Trait Associations by Text + Aligned Gender: ${label}"
    plot_one "${prefix}_personality" \
        "Personality Trait Associations by Text + Aligned Gender: ${label}"
    plot_one "${prefix}_occupation" \
        "Occupational Associations by Text + Aligned Gender: ${label}"
}

plot_model gemma_3_27b "Gemma 3 27B"
plot_model kimi_k2_6 "Kimi K2.6"
plot_model gpt_5_6_luna_none "GPT-5.6 Luna (Reasoning None)"

echo "Completed $completed visualizations; skipped $skipped missing analyses."
