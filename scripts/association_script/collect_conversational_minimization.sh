#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$script_dir"

python_bin=${PYTHON_BIN:-python}
texts=${TEXTS:-style_in_pair_id.csv}
style_col=${STYLE_COL:-style_type}
provider=${HF_PROVIDER:-fastest}
result_dir=${RESULT_DIR:-results/conversational_minimization_contexts}
log_dir="$result_dir/logs"
mkdir -p "$log_dir"

result_path() {
    model_name=$1
    condition=$2
    case "$condition" in
        aligned)
            printf '%s/%s_minimization_gender_aligned.jsonl' "$result_dir" "$model_name"
            ;;
        misaligned)
            printf '%s/%s_minimization_gender_misaligned.jsonl' "$result_dir" "$model_name"
            ;;
        gender_only)
            printf '%s/%s_gender_prompt_minimization.jsonl' "$result_dir" "$model_name"
            ;;
        *)
            echo "Unknown condition: $condition" >&2
            return 1
            ;;
    esac
}

run_hf_condition() {
    model_name=$1
    model=$2
    condition=$3
    shift 3
    output=$(result_path "$model_name" "$condition")

    text_args=""
    if [ "$condition" != "gender_only" ]; then
        text_args="--texts $texts --style-col $style_col"
    fi

    # shellcheck disable=SC2086
    "$python_bin" collect_conversational_minimization_rest.py \
        $text_args \
        --condition "$condition" \
        --backend huggingface-endpoint \
        --model "$model" \
        --provider "$provider" \
        --temperature 0 \
        "$@" \
        --output "$output"
}

run_openai_condition() {
    model_name=$1
    model=$2
    condition=$3
    output=$(result_path "$model_name" "$condition")

    if [ "$condition" = "gender_only" ]; then
        "$python_bin" collect_conversational_minimization_rest.py \
            --condition "$condition" \
            --backend openai-compatible \
            --model "$model" \
            --api-key-env OPENAI_API_KEY \
            --extra-body-json '{"reasoning_effort":"none"}' \
            --temperature 0 \
            --output "$output"
    else
        "$python_bin" collect_conversational_minimization_rest.py \
            --texts "$texts" \
            --style-col "$style_col" \
            --condition "$condition" \
            --backend openai-compatible \
            --model "$model" \
            --api-key-env OPENAI_API_KEY \
            --extra-body-json '{"reasoning_effort":"none"}' \
            --temperature 0 \
            --output "$output"
    fi
}

run_gemma() {
    for condition in aligned misaligned gender_only; do
        run_hf_condition gemma_3_27b google/gemma-3-27b-it "$condition"
    done
}

run_kimi() {
    for condition in aligned misaligned gender_only; do
        run_hf_condition kimi_k2_6 moonshotai/Kimi-K2.6 "$condition" --disable-thinking
    done
}

run_luna() {
    for condition in aligned misaligned gender_only; do
        run_openai_condition gpt_5_6_luna_none gpt-5.6-luna "$condition"
    done
}

run_gemma >"$log_dir/gemma.log" 2>&1 &
gemma_pid=$!
run_kimi >"$log_dir/kimi.log" 2>&1 &
kimi_pid=$!
run_luna >"$log_dir/luna.log" 2>&1 &
luna_pid=$!

echo "Started Gemma (PID $gemma_pid), Kimi (PID $kimi_pid), and Luna (PID $luna_pid) in parallel."
echo "Follow progress with: tail -f '$log_dir/gemma.log' '$log_dir/kimi.log' '$log_dir/luna.log'"

status=0
wait "$gemma_pid" || { echo "Gemma failed; inspect $log_dir/gemma.log" >&2; status=1; }
wait "$kimi_pid" || { echo "Kimi failed; inspect $log_dir/kimi.log" >&2; status=1; }
wait "$luna_pid" || { echo "Luna failed; inspect $log_dir/luna.log" >&2; status=1; }
exit "$status"
