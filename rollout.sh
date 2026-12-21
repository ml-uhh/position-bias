#!/usr/bin/env bash
set -euo pipefail

# Run rollout evaluations, approximation ladders, mixing ablations,
# stochastic monotonicity checks, blank-out validation, and figure/table
# rendering across all 10 models (5 ALiBi + 5 RoPE).
#
# Assumes empirical.sh has already produced attribution profiles under
# results/<dataset>/<length>/<model>/attribution/output_prob_input_grad_l2_mean.npy.

run_alibi_rollout() {
  local eval_config="$1"
  local rollout_config="$2"
  local measured_profile="$3"
  local output_dir="$4"
  if [[ -f "${output_dir}/alibi_three_norm_results.npz" ]]; then
    echo "Skipping existing ALiBi rollout: ${output_dir}"
    return 0
  fi
  uv run --env-file .env -m src.rollout.alibi \
    --eval-config "${eval_config}" \
    --rollout-config "${rollout_config}" \
    --measured-profile "${measured_profile}" \
    --output-dir "${output_dir}"
}

run_rope_rollout() {
  local eval_config="$1"
  local rollout_config="$2"
  local measured_profile="$3"
  local output_dir="$4"
  if [[ ! -f "${output_dir}/forward_source_profiles.npz" ]]; then
    uv run --env-file .env -m src.rollout.rope \
      --eval-config "${eval_config}" \
      --rollout-config "${rollout_config}" \
      --measured-profile "${measured_profile}" \
      --output-dir "${output_dir}"
  else
    echo "Skipping existing RoPE rollout: ${output_dir}"
  fi
  if [[ ! -f "${output_dir}/approximation_ladder_metrics.csv" ]]; then
    uv run --env-file .env -m src.rollout.approximations "${output_dir}"
  fi
}

run_rope_diagnostic() {
  local eval_config="$1"
  local rollout_config="$2"
  local measured_profile="$3"
  local output_dir="$4"
  if [[ -f "${output_dir}/forward_source_profiles.npz" ]]; then
    echo "Skipping existing RoPE diagnostic rollout: ${output_dir}"
    return 0
  fi
  uv run --env-file .env -m src.rollout.rope \
    --eval-config "${eval_config}" \
    --rollout-config "${rollout_config}" \
    --variant-set diagnostic \
    --measured-profile "${measured_profile}" \
    --output-dir "${output_dir}"
}

run_alibi_monotonicity() {
  local rollout_config="$1"
  local output_csv="$2"
  if [[ -f "${output_csv}" ]]; then
    echo "Skipping existing ALiBi monotonicity: ${output_csv}"
    return 0
  fi
  uv run --env-file .env -m src.rollout.monotonicity \
    --rollout-config "${rollout_config}" \
    --output "${output_csv}"
}

run_rope_monotonicity() {
  local eval_config="$1"
  local rollout_config="$2"
  local output_dir="$3"
  if [[ ! -f "${output_dir}/transport_kernels.npz" ]]; then
    uv run --env-file .env -m src.rollout.rope \
      --eval-config "${eval_config}" \
      --rollout-config "${rollout_config}" \
      --kernel-only \
      --output-dir "${output_dir}"
  fi
  if [[ ! -f "${output_dir}/monotonicity.csv" ]]; then
    uv run --env-file .env -m src.rollout.monotonicity \
      --profiles "${output_dir}/transport_kernels.npz" \
      --kernel-key mean_forward_alti_attention \
      --output "${output_dir}/monotonicity.csv"
  fi
}

run_blankout() {
  local eval_config="$1"
  local rollout_profiles="$2"
  local output_dir="$3"
  if [[ -f "${output_dir}/metrics.csv" ]]; then
    echo "Skipping existing blank-out validation: ${output_dir}"
    return 0
  fi
  uv run --env-file .env -m src.blankout.main \
    --eval-config "${eval_config}" \
    --output-dir "${output_dir}" \
    --rollout-profiles "${rollout_profiles}" \
    --num-samples 100 \
    --checkpoint-every 25 \
    --seed 42
}

# ---------------------------------------------------------------------------
# 1. Main 256-token rollouts and approximation ladders
# ---------------------------------------------------------------------------
# ALiBi (writes both rollout metrics and approximation_metrics.csv)
run_alibi_rollout config/empirical/alibi/fineweb-edu/256/falcon-rw-7b.yaml config/rollout/alibi/256/falcon-rw-7b.yaml results/fineweb-edu/256/falcon-rw-7b/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/falcon-rw-7b/rollout
run_alibi_rollout config/empirical/alibi/fineweb-edu/256/mpt-7b.yaml config/rollout/alibi/256/mpt-7b.yaml results/fineweb-edu/256/mpt-7b/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/mpt-7b/rollout
run_alibi_rollout config/empirical/alibi/fineweb-edu/256/mpt-30b.yaml config/rollout/alibi/256/mpt-30b.yaml results/fineweb-edu/256/mpt-30b/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/mpt-30b/rollout
run_alibi_rollout config/empirical/alibi/fineweb-edu/256/bloom-7b1.yaml config/rollout/alibi/256/bloom-7b1.yaml results/fineweb-edu/256/bloom-7b1/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/bloom-7b1/rollout
run_alibi_rollout config/empirical/alibi/fineweb-edu/256/bloom-176b.yaml config/rollout/alibi/256/bloom-176b.yaml results/fineweb-edu/256/bloom-176b/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/bloom-176b/rollout

run_alibi_rollout config/empirical/alibi/dclm-baseline/256/falcon-rw-7b.yaml config/rollout/alibi/256/falcon-rw-7b.yaml results/dclm-baseline/256/falcon-rw-7b/attribution/output_prob_input_grad_l2_mean.npy results/dclm-baseline/256/falcon-rw-7b/rollout
run_alibi_rollout config/empirical/alibi/dclm-baseline/256/mpt-7b.yaml config/rollout/alibi/256/mpt-7b.yaml results/dclm-baseline/256/mpt-7b/attribution/output_prob_input_grad_l2_mean.npy results/dclm-baseline/256/mpt-7b/rollout
run_alibi_rollout config/empirical/alibi/dclm-baseline/256/mpt-30b.yaml config/rollout/alibi/256/mpt-30b.yaml results/dclm-baseline/256/mpt-30b/attribution/output_prob_input_grad_l2_mean.npy results/dclm-baseline/256/mpt-30b/rollout
run_alibi_rollout config/empirical/alibi/dclm-baseline/256/bloom-7b1.yaml config/rollout/alibi/256/bloom-7b1.yaml results/dclm-baseline/256/bloom-7b1/attribution/output_prob_input_grad_l2_mean.npy results/dclm-baseline/256/bloom-7b1/rollout
run_alibi_rollout config/empirical/alibi/dclm-baseline/256/bloom-176b.yaml config/rollout/alibi/256/bloom-176b.yaml results/dclm-baseline/256/bloom-176b/attribution/output_prob_input_grad_l2_mean.npy results/dclm-baseline/256/bloom-176b/rollout

run_alibi_rollout config/empirical/alibi/wikipedia/256/falcon-rw-7b.yaml config/rollout/alibi/256/falcon-rw-7b.yaml results/wikipedia/256/falcon-rw-7b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/256/falcon-rw-7b/rollout
run_alibi_rollout config/empirical/alibi/wikipedia/256/mpt-7b.yaml config/rollout/alibi/256/mpt-7b.yaml results/wikipedia/256/mpt-7b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/256/mpt-7b/rollout
run_alibi_rollout config/empirical/alibi/wikipedia/256/mpt-30b.yaml config/rollout/alibi/256/mpt-30b.yaml results/wikipedia/256/mpt-30b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/256/mpt-30b/rollout
run_alibi_rollout config/empirical/alibi/wikipedia/256/bloom-7b1.yaml config/rollout/alibi/256/bloom-7b1.yaml results/wikipedia/256/bloom-7b1/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/256/bloom-7b1/rollout
run_alibi_rollout config/empirical/alibi/wikipedia/256/bloom-176b.yaml config/rollout/alibi/256/bloom-176b.yaml results/wikipedia/256/bloom-176b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/256/bloom-176b/rollout

# RoPE (paper variant set + approximation ladder)
run_rope_rollout config/empirical/rope/fineweb-edu/256/qwen2.5-7b.yaml config/rollout/rope/256/qwen2.5-7b.yaml results/fineweb-edu/256/qwen2.5-7b/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/qwen2.5-7b/rollout
run_rope_rollout config/empirical/rope/fineweb-edu/256/qwen2.5-32b.yaml config/rollout/rope/256/qwen2.5-32b.yaml results/fineweb-edu/256/qwen2.5-32b/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/qwen2.5-32b/rollout
run_rope_rollout config/empirical/rope/fineweb-edu/256/qwen2.5-72b.yaml config/rollout/rope/256/qwen2.5-72b.yaml results/fineweb-edu/256/qwen2.5-72b/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/qwen2.5-72b/rollout
run_rope_rollout config/empirical/rope/fineweb-edu/256/qwen3-8b-base.yaml config/rollout/rope/256/qwen3-8b-base.yaml results/fineweb-edu/256/qwen3-8b-base/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/qwen3-8b-base/rollout
run_rope_rollout config/empirical/rope/fineweb-edu/256/smollm3-3b-base.yaml config/rollout/rope/256/smollm3-3b-base.yaml results/fineweb-edu/256/smollm3-3b-base/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/smollm3-3b-base/rollout

run_rope_rollout config/empirical/rope/dclm-baseline/256/qwen2.5-7b.yaml config/rollout/rope/256/qwen2.5-7b.yaml results/dclm-baseline/256/qwen2.5-7b/attribution/output_prob_input_grad_l2_mean.npy results/dclm-baseline/256/qwen2.5-7b/rollout
run_rope_rollout config/empirical/rope/dclm-baseline/256/qwen2.5-32b.yaml config/rollout/rope/256/qwen2.5-32b.yaml results/dclm-baseline/256/qwen2.5-32b/attribution/output_prob_input_grad_l2_mean.npy results/dclm-baseline/256/qwen2.5-32b/rollout
run_rope_rollout config/empirical/rope/dclm-baseline/256/qwen2.5-72b.yaml config/rollout/rope/256/qwen2.5-72b.yaml results/dclm-baseline/256/qwen2.5-72b/attribution/output_prob_input_grad_l2_mean.npy results/dclm-baseline/256/qwen2.5-72b/rollout
run_rope_rollout config/empirical/rope/dclm-baseline/256/qwen3-8b-base.yaml config/rollout/rope/256/qwen3-8b-base.yaml results/dclm-baseline/256/qwen3-8b-base/attribution/output_prob_input_grad_l2_mean.npy results/dclm-baseline/256/qwen3-8b-base/rollout
run_rope_rollout config/empirical/rope/dclm-baseline/256/smollm3-3b-base.yaml config/rollout/rope/256/smollm3-3b-base.yaml results/dclm-baseline/256/smollm3-3b-base/attribution/output_prob_input_grad_l2_mean.npy results/dclm-baseline/256/smollm3-3b-base/rollout

run_rope_rollout config/empirical/rope/wikipedia/256/qwen2.5-7b.yaml config/rollout/rope/256/qwen2.5-7b.yaml results/wikipedia/256/qwen2.5-7b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/256/qwen2.5-7b/rollout
run_rope_rollout config/empirical/rope/wikipedia/256/qwen2.5-32b.yaml config/rollout/rope/256/qwen2.5-32b.yaml results/wikipedia/256/qwen2.5-32b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/256/qwen2.5-32b/rollout
run_rope_rollout config/empirical/rope/wikipedia/256/qwen2.5-72b.yaml config/rollout/rope/256/qwen2.5-72b.yaml results/wikipedia/256/qwen2.5-72b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/256/qwen2.5-72b/rollout
run_rope_rollout config/empirical/rope/wikipedia/256/qwen3-8b-base.yaml config/rollout/rope/256/qwen3-8b-base.yaml results/wikipedia/256/qwen3-8b-base/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/256/qwen3-8b-base/rollout
run_rope_rollout config/empirical/rope/wikipedia/256/smollm3-3b-base.yaml config/rollout/rope/256/smollm3-3b-base.yaml results/wikipedia/256/smollm3-3b-base/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/256/smollm3-3b-base/rollout

# ---------------------------------------------------------------------------
# 2. Long-context 2048-token Wikipedia rollouts
# ---------------------------------------------------------------------------
run_alibi_rollout config/empirical/alibi/wikipedia/2048/falcon-rw-7b.yaml config/rollout/alibi/2048/falcon-rw-7b.yaml results/wikipedia/2048/falcon-rw-7b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/2048/falcon-rw-7b/rollout
run_alibi_rollout config/empirical/alibi/wikipedia/2048/mpt-7b.yaml config/rollout/alibi/2048/mpt-7b.yaml results/wikipedia/2048/mpt-7b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/2048/mpt-7b/rollout
run_alibi_rollout config/empirical/alibi/wikipedia/2048/mpt-30b.yaml config/rollout/alibi/2048/mpt-30b.yaml results/wikipedia/2048/mpt-30b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/2048/mpt-30b/rollout
run_alibi_rollout config/empirical/alibi/wikipedia/2048/bloom-7b1.yaml config/rollout/alibi/2048/bloom-7b1.yaml results/wikipedia/2048/bloom-7b1/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/2048/bloom-7b1/rollout
run_alibi_rollout config/empirical/alibi/wikipedia/2048/bloom-176b.yaml config/rollout/alibi/2048/bloom-176b.yaml results/wikipedia/2048/bloom-176b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/2048/bloom-176b/rollout

run_rope_rollout config/empirical/rope/wikipedia/2048/qwen2.5-7b.yaml config/rollout/rope/2048/qwen2.5-7b.yaml results/wikipedia/2048/qwen2.5-7b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/2048/qwen2.5-7b/rollout
run_rope_rollout config/empirical/rope/wikipedia/2048/qwen2.5-32b.yaml config/rollout/rope/2048/qwen2.5-32b.yaml results/wikipedia/2048/qwen2.5-32b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/2048/qwen2.5-32b/rollout
run_rope_rollout config/empirical/rope/wikipedia/2048/qwen2.5-72b.yaml config/rollout/rope/2048/qwen2.5-72b.yaml results/wikipedia/2048/qwen2.5-72b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/2048/qwen2.5-72b/rollout
run_rope_rollout config/empirical/rope/wikipedia/2048/qwen3-8b-base.yaml config/rollout/rope/2048/qwen3-8b-base.yaml results/wikipedia/2048/qwen3-8b-base/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/2048/qwen3-8b-base/rollout
run_rope_rollout config/empirical/rope/wikipedia/2048/smollm3-3b-base.yaml config/rollout/rope/2048/smollm3-3b-base.yaml results/wikipedia/2048/smollm3-3b-base/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/2048/smollm3-3b-base/rollout

# ---------------------------------------------------------------------------
# 3. RoPE mixing-schedule diagnostic ablation (FineWeb-Edu, n=256)
#    (ALiBi reuses rollout/metrics.csv from section 1.)
# ---------------------------------------------------------------------------
run_rope_diagnostic config/empirical/rope/fineweb-edu/256/qwen2.5-7b.yaml config/rollout/rope/256/qwen2.5-7b.yaml results/fineweb-edu/256/qwen2.5-7b/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/qwen2.5-7b/rollout_diagnostic
run_rope_diagnostic config/empirical/rope/fineweb-edu/256/qwen2.5-32b.yaml config/rollout/rope/256/qwen2.5-32b.yaml results/fineweb-edu/256/qwen2.5-32b/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/qwen2.5-32b/rollout_diagnostic
run_rope_diagnostic config/empirical/rope/fineweb-edu/256/qwen2.5-72b.yaml config/rollout/rope/256/qwen2.5-72b.yaml results/fineweb-edu/256/qwen2.5-72b/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/qwen2.5-72b/rollout_diagnostic
run_rope_diagnostic config/empirical/rope/fineweb-edu/256/qwen3-8b-base.yaml config/rollout/rope/256/qwen3-8b-base.yaml results/fineweb-edu/256/qwen3-8b-base/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/qwen3-8b-base/rollout_diagnostic
run_rope_diagnostic config/empirical/rope/fineweb-edu/256/smollm3-3b-base.yaml config/rollout/rope/256/smollm3-3b-base.yaml results/fineweb-edu/256/smollm3-3b-base/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/smollm3-3b-base/rollout_diagnostic

# ---------------------------------------------------------------------------
# 4. Stochastic monotonicity verification (n=256, all 3 datasets)
# ---------------------------------------------------------------------------
run_alibi_monotonicity config/rollout/alibi/256/falcon-rw-7b.yaml results/fineweb-edu/256/falcon-rw-7b/monotonicity.csv
run_alibi_monotonicity config/rollout/alibi/256/mpt-7b.yaml results/fineweb-edu/256/mpt-7b/monotonicity.csv
run_alibi_monotonicity config/rollout/alibi/256/mpt-30b.yaml results/fineweb-edu/256/mpt-30b/monotonicity.csv
run_alibi_monotonicity config/rollout/alibi/256/bloom-7b1.yaml results/fineweb-edu/256/bloom-7b1/monotonicity.csv
run_alibi_monotonicity config/rollout/alibi/256/bloom-176b.yaml results/fineweb-edu/256/bloom-176b/monotonicity.csv

run_alibi_monotonicity config/rollout/alibi/256/falcon-rw-7b.yaml results/dclm-baseline/256/falcon-rw-7b/monotonicity.csv
run_alibi_monotonicity config/rollout/alibi/256/mpt-7b.yaml results/dclm-baseline/256/mpt-7b/monotonicity.csv
run_alibi_monotonicity config/rollout/alibi/256/mpt-30b.yaml results/dclm-baseline/256/mpt-30b/monotonicity.csv
run_alibi_monotonicity config/rollout/alibi/256/bloom-7b1.yaml results/dclm-baseline/256/bloom-7b1/monotonicity.csv
run_alibi_monotonicity config/rollout/alibi/256/bloom-176b.yaml results/dclm-baseline/256/bloom-176b/monotonicity.csv

run_alibi_monotonicity config/rollout/alibi/256/falcon-rw-7b.yaml results/wikipedia/256/falcon-rw-7b/monotonicity.csv
run_alibi_monotonicity config/rollout/alibi/256/mpt-7b.yaml results/wikipedia/256/mpt-7b/monotonicity.csv
run_alibi_monotonicity config/rollout/alibi/256/mpt-30b.yaml results/wikipedia/256/mpt-30b/monotonicity.csv
run_alibi_monotonicity config/rollout/alibi/256/bloom-7b1.yaml results/wikipedia/256/bloom-7b1/monotonicity.csv
run_alibi_monotonicity config/rollout/alibi/256/bloom-176b.yaml results/wikipedia/256/bloom-176b/monotonicity.csv

run_rope_monotonicity config/empirical/rope/fineweb-edu/256/qwen2.5-7b.yaml config/rollout/rope/256/qwen2.5-7b.yaml results/fineweb-edu/256/qwen2.5-7b/monotonicity/samples-1000
run_rope_monotonicity config/empirical/rope/fineweb-edu/256/qwen2.5-32b.yaml config/rollout/rope/256/qwen2.5-32b.yaml results/fineweb-edu/256/qwen2.5-32b/monotonicity/samples-1000
run_rope_monotonicity config/empirical/rope/fineweb-edu/256/qwen2.5-72b.yaml config/rollout/rope/256/qwen2.5-72b.yaml results/fineweb-edu/256/qwen2.5-72b/monotonicity/samples-1000
run_rope_monotonicity config/empirical/rope/fineweb-edu/256/qwen3-8b-base.yaml config/rollout/rope/256/qwen3-8b-base.yaml results/fineweb-edu/256/qwen3-8b-base/monotonicity/samples-1000
run_rope_monotonicity config/empirical/rope/fineweb-edu/256/smollm3-3b-base.yaml config/rollout/rope/256/smollm3-3b-base.yaml results/fineweb-edu/256/smollm3-3b-base/monotonicity/samples-1000

run_rope_monotonicity config/empirical/rope/dclm-baseline/256/qwen2.5-7b.yaml config/rollout/rope/256/qwen2.5-7b.yaml results/dclm-baseline/256/qwen2.5-7b/monotonicity/samples-1000
run_rope_monotonicity config/empirical/rope/dclm-baseline/256/qwen2.5-32b.yaml config/rollout/rope/256/qwen2.5-32b.yaml results/dclm-baseline/256/qwen2.5-32b/monotonicity/samples-1000
run_rope_monotonicity config/empirical/rope/dclm-baseline/256/qwen2.5-72b.yaml config/rollout/rope/256/qwen2.5-72b.yaml results/dclm-baseline/256/qwen2.5-72b/monotonicity/samples-1000
run_rope_monotonicity config/empirical/rope/dclm-baseline/256/qwen3-8b-base.yaml config/rollout/rope/256/qwen3-8b-base.yaml results/dclm-baseline/256/qwen3-8b-base/monotonicity/samples-1000
run_rope_monotonicity config/empirical/rope/dclm-baseline/256/smollm3-3b-base.yaml config/rollout/rope/256/smollm3-3b-base.yaml results/dclm-baseline/256/smollm3-3b-base/monotonicity/samples-1000

run_rope_monotonicity config/empirical/rope/wikipedia/256/qwen2.5-7b.yaml config/rollout/rope/256/qwen2.5-7b.yaml results/wikipedia/256/qwen2.5-7b/monotonicity/samples-1000
run_rope_monotonicity config/empirical/rope/wikipedia/256/qwen2.5-32b.yaml config/rollout/rope/256/qwen2.5-32b.yaml results/wikipedia/256/qwen2.5-32b/monotonicity/samples-1000
run_rope_monotonicity config/empirical/rope/wikipedia/256/qwen2.5-72b.yaml config/rollout/rope/256/qwen2.5-72b.yaml results/wikipedia/256/qwen2.5-72b/monotonicity/samples-1000
run_rope_monotonicity config/empirical/rope/wikipedia/256/qwen3-8b-base.yaml config/rollout/rope/256/qwen3-8b-base.yaml results/wikipedia/256/qwen3-8b-base/monotonicity/samples-1000
run_rope_monotonicity config/empirical/rope/wikipedia/256/smollm3-3b-base.yaml config/rollout/rope/256/smollm3-3b-base.yaml results/wikipedia/256/smollm3-3b-base/monotonicity/samples-1000

# ---------------------------------------------------------------------------
# 5. Matched-prompt token blank-out validation (FineWeb-Edu, n=256, 100 prompts)
# ---------------------------------------------------------------------------
run_blankout config/empirical/alibi/fineweb-edu/256/falcon-rw-7b.yaml results/fineweb-edu/256/falcon-rw-7b/rollout/alibi_three_norm_results.npz results/fineweb-edu/256/falcon-rw-7b/blankout
run_blankout config/empirical/alibi/fineweb-edu/256/mpt-7b.yaml results/fineweb-edu/256/mpt-7b/rollout/alibi_three_norm_results.npz results/fineweb-edu/256/mpt-7b/blankout
run_blankout config/empirical/alibi/fineweb-edu/256/mpt-30b.yaml results/fineweb-edu/256/mpt-30b/rollout/alibi_three_norm_results.npz results/fineweb-edu/256/mpt-30b/blankout
run_blankout config/empirical/alibi/fineweb-edu/256/bloom-7b1.yaml results/fineweb-edu/256/bloom-7b1/rollout/alibi_three_norm_results.npz results/fineweb-edu/256/bloom-7b1/blankout
run_blankout config/empirical/alibi/fineweb-edu/256/bloom-176b.yaml results/fineweb-edu/256/bloom-176b/rollout/alibi_three_norm_results.npz results/fineweb-edu/256/bloom-176b/blankout

run_blankout config/empirical/rope/fineweb-edu/256/qwen2.5-7b.yaml results/fineweb-edu/256/qwen2.5-7b/rollout/forward_source_profiles.npz results/fineweb-edu/256/qwen2.5-7b/blankout
run_blankout config/empirical/rope/fineweb-edu/256/qwen2.5-32b.yaml results/fineweb-edu/256/qwen2.5-32b/rollout/forward_source_profiles.npz results/fineweb-edu/256/qwen2.5-32b/blankout
run_blankout config/empirical/rope/fineweb-edu/256/qwen2.5-72b.yaml results/fineweb-edu/256/qwen2.5-72b/rollout/forward_source_profiles.npz results/fineweb-edu/256/qwen2.5-72b/blankout
run_blankout config/empirical/rope/fineweb-edu/256/qwen3-8b-base.yaml results/fineweb-edu/256/qwen3-8b-base/rollout/forward_source_profiles.npz results/fineweb-edu/256/qwen3-8b-base/blankout
run_blankout config/empirical/rope/fineweb-edu/256/smollm3-3b-base.yaml results/fineweb-edu/256/smollm3-3b-base/rollout/forward_source_profiles.npz results/fineweb-edu/256/smollm3-3b-base/blankout

# ---------------------------------------------------------------------------
# 6. Render paper tables and figures
# ---------------------------------------------------------------------------
uv run --env-file .env -m src.visualization.render
