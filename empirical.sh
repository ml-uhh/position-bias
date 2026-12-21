#!/usr/bin/env bash
set -euo pipefail

# Measure corpus-mean final-output probability attribution profiles across all
# 10 models (5 ALiBi + 5 RoPE) using the per-(model, dataset, sequence_length)
# YAML configs under config/empirical/.
#
# For the standalone hidden-state/QK/attention-stats runner, invoke:
#   uv run --env-file .env -m src.main config/empirical/example.yaml

run_attribution() {
  local config="$1"
  local output_dir="$2"
  if [[ -f "${output_dir}/output_prob_input_grad_l2_mean.npy" ]]; then
    echo "Skipping existing attribution: ${output_dir}"
    return 0
  fi
  uv run --env-file .env -m src.attribution.main \
    "${config}" \
    "${output_dir}" \
    --seed 42 \
    --checkpoint-every 25
}

# ---------------------------------------------------------------------------
# Main 256-token attribution runs (1000 prompts) — ALiBi
# ---------------------------------------------------------------------------
run_attribution config/empirical/alibi/fineweb-edu/falcon-rw-7b-256.yaml results/fineweb-edu/256/falcon-rw-7b/attribution
run_attribution config/empirical/alibi/fineweb-edu/mpt-7b-256.yaml results/fineweb-edu/256/mpt-7b/attribution
run_attribution config/empirical/alibi/fineweb-edu/mpt-30b-256.yaml results/fineweb-edu/256/mpt-30b/attribution
run_attribution config/empirical/alibi/fineweb-edu/bloom-7b1-256.yaml results/fineweb-edu/256/bloom-7b1/attribution
run_attribution config/empirical/alibi/fineweb-edu/bloom-176b-256.yaml results/fineweb-edu/256/bloom-176b/attribution

run_attribution config/empirical/alibi/dclm-baseline/falcon-rw-7b-256.yaml results/dclm-baseline/256/falcon-rw-7b/attribution
run_attribution config/empirical/alibi/dclm-baseline/mpt-7b-256.yaml results/dclm-baseline/256/mpt-7b/attribution
run_attribution config/empirical/alibi/dclm-baseline/mpt-30b-256.yaml results/dclm-baseline/256/mpt-30b/attribution
run_attribution config/empirical/alibi/dclm-baseline/bloom-7b1-256.yaml results/dclm-baseline/256/bloom-7b1/attribution
run_attribution config/empirical/alibi/dclm-baseline/bloom-176b-256.yaml results/dclm-baseline/256/bloom-176b/attribution

run_attribution config/empirical/alibi/wikipedia/falcon-rw-7b-256.yaml results/wikipedia/256/falcon-rw-7b/attribution
run_attribution config/empirical/alibi/wikipedia/mpt-7b-256.yaml results/wikipedia/256/mpt-7b/attribution
run_attribution config/empirical/alibi/wikipedia/mpt-30b-256.yaml results/wikipedia/256/mpt-30b/attribution
run_attribution config/empirical/alibi/wikipedia/bloom-7b1-256.yaml results/wikipedia/256/bloom-7b1/attribution
run_attribution config/empirical/alibi/wikipedia/bloom-176b-256.yaml results/wikipedia/256/bloom-176b/attribution

# ---------------------------------------------------------------------------
# Main 256-token attribution runs (1000 prompts) — RoPE
# ---------------------------------------------------------------------------
run_attribution config/empirical/rope/fineweb-edu/qwen2.5-7b-256.yaml results/fineweb-edu/256/qwen2.5-7b/attribution
run_attribution config/empirical/rope/fineweb-edu/qwen2.5-32b-256.yaml results/fineweb-edu/256/qwen2.5-32b/attribution
run_attribution config/empirical/rope/fineweb-edu/qwen2.5-72b-256.yaml results/fineweb-edu/256/qwen2.5-72b/attribution
run_attribution config/empirical/rope/fineweb-edu/qwen3-8b-base-256.yaml results/fineweb-edu/256/qwen3-8b-base/attribution
run_attribution config/empirical/rope/fineweb-edu/smollm3-3b-base-256.yaml results/fineweb-edu/256/smollm3-3b-base/attribution

run_attribution config/empirical/rope/dclm-baseline/qwen2.5-7b-256.yaml results/dclm-baseline/256/qwen2.5-7b/attribution
run_attribution config/empirical/rope/dclm-baseline/qwen2.5-32b-256.yaml results/dclm-baseline/256/qwen2.5-32b/attribution
run_attribution config/empirical/rope/dclm-baseline/qwen2.5-72b-256.yaml results/dclm-baseline/256/qwen2.5-72b/attribution
run_attribution config/empirical/rope/dclm-baseline/qwen3-8b-base-256.yaml results/dclm-baseline/256/qwen3-8b-base/attribution
run_attribution config/empirical/rope/dclm-baseline/smollm3-3b-base-256.yaml results/dclm-baseline/256/smollm3-3b-base/attribution

run_attribution config/empirical/rope/wikipedia/qwen2.5-7b-256.yaml results/wikipedia/256/qwen2.5-7b/attribution
run_attribution config/empirical/rope/wikipedia/qwen2.5-32b-256.yaml results/wikipedia/256/qwen2.5-32b/attribution
run_attribution config/empirical/rope/wikipedia/qwen2.5-72b-256.yaml results/wikipedia/256/qwen2.5-72b/attribution
run_attribution config/empirical/rope/wikipedia/qwen3-8b-base-256.yaml results/wikipedia/256/qwen3-8b-base/attribution
run_attribution config/empirical/rope/wikipedia/smollm3-3b-base-256.yaml results/wikipedia/256/smollm3-3b-base/attribution

# ---------------------------------------------------------------------------
# Long-context 2048-token attribution runs (1000 prompts, Wikipedia)
# ---------------------------------------------------------------------------
run_attribution config/empirical/alibi/wikipedia/falcon-rw-7b-2048.yaml results/wikipedia/2048/falcon-rw-7b/attribution
run_attribution config/empirical/alibi/wikipedia/mpt-7b-2048.yaml results/wikipedia/2048/mpt-7b/attribution
run_attribution config/empirical/alibi/wikipedia/mpt-30b-2048.yaml results/wikipedia/2048/mpt-30b/attribution
run_attribution config/empirical/alibi/wikipedia/bloom-7b1-2048.yaml results/wikipedia/2048/bloom-7b1/attribution
run_attribution config/empirical/alibi/wikipedia/bloom-176b-2048.yaml results/wikipedia/2048/bloom-176b/attribution

run_attribution config/empirical/rope/wikipedia/qwen2.5-7b-2048.yaml results/wikipedia/2048/qwen2.5-7b/attribution
run_attribution config/empirical/rope/wikipedia/qwen2.5-32b-2048.yaml results/wikipedia/2048/qwen2.5-32b/attribution
run_attribution config/empirical/rope/wikipedia/qwen2.5-72b-2048.yaml results/wikipedia/2048/qwen2.5-72b/attribution
run_attribution config/empirical/rope/wikipedia/qwen3-8b-base-2048.yaml results/wikipedia/2048/qwen3-8b-base/attribution
run_attribution config/empirical/rope/wikipedia/smollm3-3b-base-2048.yaml results/wikipedia/2048/smollm3-3b-base/attribution
