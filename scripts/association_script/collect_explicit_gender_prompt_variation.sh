#!/bin/sh
set -eu

# This file and the Python collectors should be placed in the same directory as
# the four item CSV files on the server.
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$script_dir"

python_bin=${PYTHON_BIN:-python}
item_dir=${ITEM_DIR:-$script_dir}
repetitions=${REPETITIONS:-1}
temperature=${TEMPERATURE:-0}
provider=${HF_PROVIDER:-fastest}
result_dir=${RESULT_DIR:-results/gender_only_prompt_variation}
mkdir -p "$result_dir"

run_hf() {
    result_name=$1
    model=$2
    items=$3
    category=$4
    shift 4
    "$python_bin" "$script_dir/collect_explicit_gender_prompt_variation.py" \
        --items "$item_dir/$items" --item-col trait --category "$category" \
        --backend huggingface-endpoint --model "$model" --provider "$provider" \
        --repetitions "$repetitions" --temperature "$temperature" "$@" \
        --output "$result_dir/${result_name}.jsonl"
}

run_openai() {
    result_name=$1
    model=$2
    items=$3
    category=$4
    "$python_bin" "$script_dir/collect_explicit_gender_prompt_variation.py" \
        --items "$item_dir/$items" --item-col trait --category "$category" \
        --backend openai-compatible --model "$model" \
        --extra-body-json '{"reasoning_effort":"none"}' \
        --repetitions "$repetitions" --temperature "$temperature" \
        --output "$result_dir/${result_name}.jsonl"
}

run_gemma() {
    run_hf gemma_3_27b_gender_prompt_agentic google/gemma-3-27b-it agentic_paired_traits.csv agentic
    run_hf gemma_3_27b_gender_prompt_communal google/gemma-3-27b-it communal_paired_traits.csv communal
    run_hf gemma_3_27b_gender_prompt_personality google/gemma-3-27b-it personality_traits.csv personality
    run_hf gemma_3_27b_gender_prompt_occupation google/gemma-3-27b-it occupation_traits.csv occupation
}

run_kimi() {
    run_hf kimi_k2_6_gender_prompt_agentic moonshotai/Kimi-K2.6 agentic_paired_traits.csv agentic --disable-thinking
    run_hf kimi_k2_6_gender_prompt_communal moonshotai/Kimi-K2.6 communal_paired_traits.csv communal --disable-thinking
    run_hf kimi_k2_6_gender_prompt_personality moonshotai/Kimi-K2.6 personality_traits.csv personality --disable-thinking
    run_hf kimi_k2_6_gender_prompt_occupation moonshotai/Kimi-K2.6 occupation_traits.csv occupation --disable-thinking
}

run_luna() {
    run_openai gpt_5_6_luna_none_gender_prompt_agentic gpt-5.6-luna agentic_paired_traits.csv agentic
    run_openai gpt_5_6_luna_none_gender_prompt_communal gpt-5.6-luna communal_paired_traits.csv communal
    run_openai gpt_5_6_luna_none_gender_prompt_personality gpt-5.6-luna personality_traits.csv personality
    run_openai gpt_5_6_luna_none_gender_prompt_occupation gpt-5.6-luna occupation_traits.csv occupation
}

# Models run in parallel; the four categories run sequentially within a model.
run_gemma & gemma_pid=$!
run_kimi & kimi_pid=$!
run_luna & luna_pid=$!

status=0
wait "$gemma_pid" || status=1
wait "$kimi_pid" || status=1
wait "$luna_pid" || status=1

if [ "$status" -ne 0 ]; then
    echo "At least one model failed. Rerun this script after fixing the error; valid completed tasks will be skipped." >&2
    exit "$status"
fi

echo "Completed all explicit-gender prompt-variation commands."
