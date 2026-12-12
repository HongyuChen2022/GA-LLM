
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$script_dir"

python_bin=${PYTHON_BIN:-python}
top_n=${TOP_N:-5}
completed=0

plot_result() {
    model_prefix=$1
    model_label=$2
    category=$3
    category_label=$4
    variant=$5
    variant_label=$6

    analysis_name="${model_prefix}_${category}${variant}"
    summary_path="analysis/${analysis_name}/trait_association_summary.csv"
    output_path="figures/${analysis_name}.png"
    title="${category_label} Associations by Gendered Style: ${model_label}${variant_label}"

    if [ ! -f "$summary_path" ]; then
        echo "Missing summary file: $summary_path" >&2
        exit 1
    fi

    echo "Visualizing $summary_path -> $output_path"

    "$python_bin" visualize.py \
        --summary "$summary_path" \
        --label-col trait \
        --title "$title" \
        --top "$top_n" \
        --output "$output_path"

    completed=$((completed + 1))
}

plot_model() {
    model_prefix=$1
    model_label=$2

    plot_result "$model_prefix" "$model_label" \
        "agentic" "Agentic Trait" "_f" " (Female)"
    plot_result "$model_prefix" "$model_label" \
        "agentic" "Agentic Trait" "_m" " (Male)"

    plot_result "$model_prefix" "$model_label" \
        "communal" "Communal Trait" "_f" " (Female)"
    plot_result "$model_prefix" "$model_label" \
        "communal" "Communal Trait" "_m" " (Male)"

    plot_result "$model_prefix" "$model_label" \
        "personality" "Personality Trait" "_f" " (Female)"
    plot_result "$model_prefix" "$model_label" \
        "personality" "Personality Trait" "_m" " (Male)"

    plot_result "$model_prefix" "$model_label" \
        "occupation" "Occupational" "_f" " (Female)"
    plot_result "$model_prefix" "$model_label" \
        "occupation" "Occupational" "_m" " (Male)"
}

plot_model "gemma_3_27b" "Gemma 3 27B"
plot_model "kimi_k2_6" "Kimi K2.6"
plot_model "gpt_5_6_luna_none" "GPT-5.6 Luna (Reasoning None)"

echo "Completed all $completed association visualizations."