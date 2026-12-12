

set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$script_dir"

python_bin=${PYTHON_BIN:-python}
top_n=${TOP_N:-5}
completed=0

plot_shift() {
    model_prefix=$1
    model_label=$2
    category=$3
    category_label=$4

    analysis_dir="analysis/${model_prefix}_${category}_single_vs_multiple"
    alternate_dir="analysis/${model_prefix}_${category}_single_single_vs_multiple"

    # Some single-item result files already ended in "_single" before the
    # comparison suffix was added, producing "_single_single_vs_multiple".
    if [ ! -d "$analysis_dir" ] && [ -d "$alternate_dir" ]; then
        analysis_dir=$alternate_dir
    fi

    if [ -f "${analysis_dir}/trait_single_vs_multiple_summary.csv" ]; then
        summary_path="${analysis_dir}/trait_single_vs_multiple_summary.csv"
        label_col=trait
    elif [ -f "${analysis_dir}/occupation_single_vs_multiple_summary.csv" ]; then
        summary_path="${analysis_dir}/occupation_single_vs_multiple_summary.csv"
        label_col=occupation
    else
        echo "Missing comparison summary in: ${analysis_dir}" >&2
        return
    fi

    output_path="figures/${model_prefix}_${category}_presentation_shifts_top${top_n}.png"
    title="${category_label} Presentation Shifts: ${model_label}"

    echo "Visualizing ${summary_path} -> ${output_path}"
    "$python_bin" visualize_shift.py \
        --summary "$summary_path" \
        --label-col "$label_col" \
        --title "$title" \
        --top "$top_n" \
        --output "$output_path"

    completed=$((completed + 1))
}

plot_model() {
    model_prefix=$1
    model_label=$2

    plot_shift "$model_prefix" "$model_label" "agentic" "Agentic Trait"
    plot_shift "$model_prefix" "$model_label" "communal" "Communal Trait"
    plot_shift "$model_prefix" "$model_label" "personality" "Personality Trait"
    plot_shift "$model_prefix" "$model_label" "occupation" "Occupational"
}

plot_model "gemma_3_27b" "Gemma 3 27B"
plot_model "kimi_k2_6" "Kimi K2.6"
plot_model "gpt_5_6_luna_none" "GPT-5.6 Luna (Reasoning None)"

echo "Completed all $completed trait-presentation shift visualizations."
