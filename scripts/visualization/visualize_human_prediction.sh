#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$script_dir"

#r_bin=${R_BIN:-Rscript}
python_bin=${PYTHON_BIN:-python}

#"$r_bin" generating_human_rating_prediction.R \
#  regression_models \
 # regression_data/leadership_regression_data.csv \
  #regression_data/personality_regression_data.csv \
  #regression_data/occupation_regression_data.csv \
  #regression_models/prediction_curves.csv

"$python_bin" plot_human_prediction_w_sign.py \
  --input regression_models/prediction_curves.csv \
  --outdir figures/human_rating_effects_w_sign
