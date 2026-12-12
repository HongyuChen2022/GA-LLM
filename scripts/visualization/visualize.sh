#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$script_dir"

python_bin=${PYTHON_BIN:-python}
top_n=${TOP_N:-5}
output_dir=${OUTPUT_DIR:-figures/text_only_top_associations}

mkdir -p "$output_dir"

plot_domain() {
    model=$1
    domain=$2

    summary="analysis/text_only/${model}_${domain}/trait_association_summary.csv"
    output="${output_dir}/${model}_top_${domain}_associations_new.png"

    if [ ! -f "$summary" ]; then
        echo "Missing summary file: $summary" >&2
        return 1
    fi

    echo "Plotting $model / $domain"
    "$python_bin" visualize.py \
        --summary "$summary" \
        --label-col trait \
        --top "$top_n" \
        --output "$output"
}

for model in gemma_3_27b kimi_k2_6 gpt_5_6_luna_none; do
    for domain in agentic communal personality occupation; do
        plot_domain "$model" "$domain"
    done
done

echo "Saved all plots to $output_dir"
