#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$script_dir"

python_bin=${PYTHON_BIN:-python}

"$python_bin" visualize_human_rating.py \
  --input regression_models/focal_human_rating_effects.csv \
  --outdir figures/human_rating_effects
