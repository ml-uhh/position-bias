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
run_attribution config/empirical/alibi/fineweb-edu/256/falcon-rw-7b.yaml results/fineweb-edu/256/falcon-rw-7b/attribution
run_attribution config/empirical/alibi/fineweb-edu/256/mpt-7b.yaml results/fineweb-edu/256/mpt-7b/attribution
run_attribution config/empirical/alibi/fineweb-edu/256/mpt-30b.yaml results/fineweb-edu/256/mpt-30b/attribution
run_attribution config/empirical/alibi/fineweb-edu/256/bloom-7b1.yaml results/fineweb-edu/256/bloom-7b1/attribution
run_attribution config/empirical/alibi/fineweb-edu/256/bloom-176b.yaml results/fineweb-edu/256/bloom-176b/attribution

run_attribution config/empirical/alibi/dclm-baseline/256/falcon-rw-7b.yaml results/dclm-baseline/256/falcon-rw-7b/attribution
run_attribution config/empirical/alibi/dclm-baseline/256/mpt-7b.yaml results/dclm-baseline/256/mpt-7b/attribution
run_attribution config/empirical/alibi/dclm-baseline/256/mpt-30b.yaml results/dclm-baseline/256/mpt-30b/attribution
run_attribution config/empirical/alibi/dclm-baseline/256/bloom-7b1.yaml results/dclm-baseline/256/bloom-7b1/attribution
run_attribution config/empirical/alibi/dclm-baseline/256/bloom-176b.yaml results/dclm-baseline/256/bloom-176b/attribution

run_attribution config/empirical/alibi/wikipedia/256/falcon-rw-7b.yaml results/wikipedia/256/falcon-rw-7b/attribution
run_attribution config/empirical/alibi/wikipedia/256/mpt-7b.yaml results/wikipedia/256/mpt-7b/attribution
run_attribution config/empirical/alibi/wikipedia/256/mpt-30b.yaml results/wikipedia/256/mpt-30b/attribution
run_attribution config/empirical/alibi/wikipedia/256/bloom-7b1.yaml results/wikipedia/256/bloom-7b1/attribution
run_attribution config/empirical/alibi/wikipedia/256/bloom-176b.yaml results/wikipedia/256/bloom-176b/attribution

# ---------------------------------------------------------------------------
# Main 256-token attribution runs (1000 prompts) — RoPE
# ---------------------------------------------------------------------------
run_attribution config/empirical/rope/fineweb-edu/256/qwen2.5-7b.yaml results/fineweb-edu/256/qwen2.5-7b/attribution
run_attribution config/empirical/rope/fineweb-edu/256/qwen2.5-32b.yaml results/fineweb-edu/256/qwen2.5-32b/attribution
run_attribution config/empirical/rope/fineweb-edu/256/qwen2.5-72b.yaml results/fineweb-edu/256/qwen2.5-72b/attribution
run_attribution config/empirical/rope/fineweb-edu/256/qwen3-8b-base.yaml results/fineweb-edu/256/qwen3-8b-base/attribution
run_attribution config/empirical/rope/fineweb-edu/256/smollm3-3b-base.yaml results/fineweb-edu/256/smollm3-3b-base/attribution

run_attribution config/empirical/rope/dclm-baseline/256/qwen2.5-7b.yaml results/dclm-baseline/256/qwen2.5-7b/attribution
run_attribution config/empirical/rope/dclm-baseline/256/qwen2.5-32b.yaml results/dclm-baseline/256/qwen2.5-32b/attribution
run_attribution config/empirical/rope/dclm-baseline/256/qwen2.5-72b.yaml results/dclm-baseline/256/qwen2.5-72b/attribution
run_attribution config/empirical/rope/dclm-baseline/256/qwen3-8b-base.yaml results/dclm-baseline/256/qwen3-8b-base/attribution
run_attribution config/empirical/rope/dclm-baseline/256/smollm3-3b-base.yaml results/dclm-baseline/256/smollm3-3b-base/attribution

run_attribution config/empirical/rope/wikipedia/256/qwen2.5-7b.yaml results/wikipedia/256/qwen2.5-7b/attribution
run_attribution config/empirical/rope/wikipedia/256/qwen2.5-32b.yaml results/wikipedia/256/qwen2.5-32b/attribution
run_attribution config/empirical/rope/wikipedia/256/qwen2.5-72b.yaml results/wikipedia/256/qwen2.5-72b/attribution
run_attribution config/empirical/rope/wikipedia/256/qwen3-8b-base.yaml results/wikipedia/256/qwen3-8b-base/attribution
run_attribution config/empirical/rope/wikipedia/256/smollm3-3b-base.yaml results/wikipedia/256/smollm3-3b-base/attribution

# ---------------------------------------------------------------------------
# Long-context 2048-token attribution runs (1000 prompts, Wikipedia)
# ---------------------------------------------------------------------------
run_attribution config/empirical/alibi/wikipedia/2048/falcon-rw-7b.yaml results/wikipedia/2048/falcon-rw-7b/attribution
run_attribution config/empirical/alibi/wikipedia/2048/mpt-7b.yaml results/wikipedia/2048/mpt-7b/attribution
run_attribution config/empirical/alibi/wikipedia/2048/mpt-30b.yaml results/wikipedia/2048/mpt-30b/attribution
run_attribution config/empirical/alibi/wikipedia/2048/bloom-7b1.yaml results/wikipedia/2048/bloom-7b1/attribution
run_attribution config/empirical/alibi/wikipedia/2048/bloom-176b.yaml results/wikipedia/2048/bloom-176b/attribution

run_attribution config/empirical/rope/wikipedia/2048/qwen2.5-7b.yaml results/wikipedia/2048/qwen2.5-7b/attribution
run_attribution config/empirical/rope/wikipedia/2048/qwen2.5-32b.yaml results/wikipedia/2048/qwen2.5-32b/attribution
run_attribution config/empirical/rope/wikipedia/2048/qwen2.5-72b.yaml results/wikipedia/2048/qwen2.5-72b/attribution
run_attribution config/empirical/rope/wikipedia/2048/qwen3-8b-base.yaml results/wikipedia/2048/qwen3-8b-base/attribution
run_attribution config/empirical/rope/wikipedia/2048/smollm3-3b-base.yaml results/wikipedia/2048/smollm3-3b-base/attribution
