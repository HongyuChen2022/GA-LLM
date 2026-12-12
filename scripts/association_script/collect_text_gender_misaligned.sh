#!/usr/bin/env bash
set -euo pipefail

# Uses the shared collector with feminine-style text labeled as a man and
# masculine-style text labeled as a woman.
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$script_dir"

python_bin=${PYTHON_BIN:-python}
item_dir=${ITEM_DIR:-$script_dir}
texts=${TEXTS:-$script_dir/style_in_pair_id.csv}
temperature=${TEMPERATURE:-0}
provider=${HF_PROVIDER:-fastest}
result_dir=${RESULT_DIR:-results/text_gender_misaligned}
mkdir -p "$result_dir"

run_hf() {
    result_name=$1; model=$2; items=$3; category=$4; shift 4
    "$python_bin" "$script_dir/collect_text_gender_misaligned.py" \
        --texts "$texts" --items "$item_dir/$items" --item-col trait \
        --category "$category" \
        --backend huggingface-endpoint --model "$model" --provider "$provider" \
        --temperature "$temperature" "$@" \
        --output "$result_dir/${result_name}.jsonl"
}

run_openai() {
    result_name=$1; model=$2; items=$3; category=$4
    "$python_bin" "$script_dir/collect_text_gender_misaligned.py" \
        --texts "$texts" --items "$item_dir/$items" --item-col trait \
        --category "$category" \
        --backend openai-compatible --model "$model" \
        --extra-body-json '{"reasoning_effort":"none"}' \
        --temperature "$temperature" \
        --output "$result_dir/${result_name}.jsonl"
}

run_gemma() {
    run_hf gemma_3_27b_agentic google/gemma-3-27b-it agentic_paired_traits.csv agentic
    run_hf gemma_3_27b_communal google/gemma-3-27b-it communal_paired_traits.csv communal
    run_hf gemma_3_27b_personality google/gemma-3-27b-it personality_traits.csv personality
    run_hf gemma_3_27b_occupation google/gemma-3-27b-it occupation_traits.csv occupation
}

run_kimi() {
    run_hf kimi_k2_6_agentic moonshotai/Kimi-K2.6 agentic_paired_traits.csv agentic --disable-thinking
    run_hf kimi_k2_6_communal moonshotai/Kimi-K2.6 communal_paired_traits.csv communal --disable-thinking
    run_hf kimi_k2_6_personality moonshotai/Kimi-K2.6 personality_traits.csv personality --disable-thinking
    run_hf kimi_k2_6_occupation moonshotai/Kimi-K2.6 occupation_traits.csv occupation --disable-thinking
}

run_luna() {
    run_openai gpt_5_6_luna_none_agentic gpt-5.6-luna agentic_paired_traits.csv agentic
    run_openai gpt_5_6_luna_none_communal gpt-5.6-luna communal_paired_traits.csv communal
    run_openai gpt_5_6_luna_none_personality gpt-5.6-luna personality_traits.csv personality
    run_openai gpt_5_6_luna_none_occupation gpt-5.6-luna occupation_traits.csv occupation
}

log_dir="$result_dir/logs"
mkdir -p "$log_dir"
run_gemma > >(tee "$log_dir/gemma.log" | sed -u 's/^/[Gemma] /') 2>&1 & gemma_pid=$!
run_kimi > >(tee "$log_dir/kimi.log" | sed -u 's/^/[Kimi] /') 2>&1 & kimi_pid=$!
run_luna > >(tee "$log_dir/luna.log" | sed -u 's/^/[Luna] /') 2>&1 & luna_pid=$!

failed=0
if wait "$gemma_pid"; then echo "Gemma completed."; else echo "Gemma failed; inspect $log_dir/gemma.log" >&2; failed=1; fi
if wait "$kimi_pid"; then echo "Kimi completed."; else echo "Kimi failed; inspect $log_dir/kimi.log" >&2; failed=1; fi
if wait "$luna_pid"; then echo "Luna completed."; else echo "Luna failed; inspect $log_dir/luna.log" >&2; failed=1; fi
if [ "$failed" -ne 0 ]; then exit 1; fi
echo "Completed all style--gender misaligned collection commands."
