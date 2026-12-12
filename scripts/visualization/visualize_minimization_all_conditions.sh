#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$script_dir"

python_bin=${PYTHON_BIN:-python}
analysis_dir=${ANALYSIS_DIR:-analysis/conversational_minimization_all_conditions}
outdir=${PLOT_DIR:-plots/conversational_minimization_all_conditions}

"$python_bin" visualize_minimization_all_conditions.py \
    --analysis-dir "$analysis_dir" \
    --outdir "$outdir"

echo "Saved minimization plots to $outdir"