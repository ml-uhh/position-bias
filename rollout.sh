#!/usr/bin/env bash
set -euo pipefail

# Phase 2 (pure CPU): run all rollout evaluations, approximation ladders,
# diagnostic mixing ablations, stochastic monotonicity checks, blank-out W1
# comparisons, and paper table/figure rendering without loading any LLM.
#
# Assumes empirical.sh has already populated under results/<dataset>/<length>/<model>/:
#   - attribution/output_prob_input_grad_l2_mean.npy
#   - forward/{alibi,rope}_forward_stats.npz
#   - blankout/blankout_profiles.npz (FineWeb-Edu, n=256)

run_alibi_rollout() {
  local rollout_config="$1"
  local forward_stats="$2"
  local measured_profile="$3"
  local output_dir="$4"
  if [[ -f "${output_dir}/alibi_three_norm_results.npz" ]]; then
    echo "Skipping existing ALiBi rollout: ${output_dir}"
    return 0
  fi
  uv run -m src.rollout.alibi \
    --rollout-config "${rollout_config}" \
    --forward-stats "${forward_stats}" \
    --measured-profile "${measured_profile}" \
    --output-dir "${output_dir}"
}

run_rope_rollout() {
  local rollout_config="$1"
  local forward_stats="$2"
  local measured_profile="$3"
  local output_dir="$4"
  if [[ ! -f "${output_dir}/forward_source_profiles.npz" ]]; then
    uv run -m src.rollout.rope \
      --rollout-config "${rollout_config}" \
      --forward-stats "${forward_stats}" \
      --measured-profile "${measured_profile}" \
      --output-dir "${output_dir}"
  else
    echo "Skipping existing RoPE rollout: ${output_dir}"
  fi
  if [[ ! -f "${output_dir}/approximation_ladder_metrics.csv" ]]; then
    uv run -m src.rollout.approximations "${output_dir}"
  fi
}

run_rope_diagnostic() {
  local rollout_config="$1"
  local forward_stats="$2"
  local measured_profile="$3"
  local output_dir="$4"
  if [[ -f "${output_dir}/forward_source_profiles.npz" ]]; then
    echo "Skipping existing RoPE diagnostic rollout: ${output_dir}"
    return 0
  fi
  uv run -m src.rollout.rope \
    --rollout-config "${rollout_config}" \
    --forward-stats "${forward_stats}" \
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
  uv run -m src.rollout.monotonicity \
    --rollout-config "${rollout_config}" \
    --output "${output_csv}"
}

run_rope_monotonicity() {
  local forward_stats="$1"
  local output_csv="$2"
  if [[ -f "${output_csv}" ]]; then
    echo "Skipping existing RoPE monotonicity: ${output_csv}"
    return 0
  fi
  uv run -m src.rollout.monotonicity \
    --profiles "${forward_stats}" \
    --kernel-key mean_forward_alti_attention \
    --output "${output_csv}"
}

run_blankout_eval() {
  local blankout_dir="$1"
  local rollout_profiles="$2"
  if [[ -f "${blankout_dir}/metrics.csv" ]]; then
    echo "Skipping existing blank-out evaluation: ${blankout_dir}"
    return 0
  fi
  uv run -m src.blankout.evaluate \
    --blankout-dir "${blankout_dir}" \
    --rollout-profiles "${rollout_profiles}"
}

# ---------------------------------------------------------------------------
# 1. Main 256-token rollouts and approximation ladders
# ---------------------------------------------------------------------------
# ALiBi (writes both rollout metrics and approximation_metrics.csv)
run_alibi_rollout config/rollout/alibi/256/falcon-rw-7b.yaml results/fineweb-edu/256/falcon-rw-7b/forward/alibi_forward_stats.npz results/fineweb-edu/256/falcon-rw-7b/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/falcon-rw-7b/rollout
run_alibi_rollout config/rollout/alibi/256/mpt-7b.yaml results/fineweb-edu/256/mpt-7b/forward/alibi_forward_stats.npz results/fineweb-edu/256/mpt-7b/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/mpt-7b/rollout
run_alibi_rollout config/rollout/alibi/256/mpt-30b.yaml results/fineweb-edu/256/mpt-30b/forward/alibi_forward_stats.npz results/fineweb-edu/256/mpt-30b/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/mpt-30b/rollout
run_alibi_rollout config/rollout/alibi/256/bloom-7b1.yaml results/fineweb-edu/256/bloom-7b1/forward/alibi_forward_stats.npz results/fineweb-edu/256/bloom-7b1/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/bloom-7b1/rollout
run_alibi_rollout config/rollout/alibi/256/bloom-176b.yaml results/fineweb-edu/256/bloom-176b/forward/alibi_forward_stats.npz results/fineweb-edu/256/bloom-176b/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/bloom-176b/rollout

run_alibi_rollout config/rollout/alibi/256/falcon-rw-7b.yaml results/dclm-baseline/256/falcon-rw-7b/forward/alibi_forward_stats.npz results/dclm-baseline/256/falcon-rw-7b/attribution/output_prob_input_grad_l2_mean.npy results/dclm-baseline/256/falcon-rw-7b/rollout
run_alibi_rollout config/rollout/alibi/256/mpt-7b.yaml results/dclm-baseline/256/mpt-7b/forward/alibi_forward_stats.npz results/dclm-baseline/256/mpt-7b/attribution/output_prob_input_grad_l2_mean.npy results/dclm-baseline/256/mpt-7b/rollout
run_alibi_rollout config/rollout/alibi/256/mpt-30b.yaml results/dclm-baseline/256/mpt-30b/forward/alibi_forward_stats.npz results/dclm-baseline/256/mpt-30b/attribution/output_prob_input_grad_l2_mean.npy results/dclm-baseline/256/mpt-30b/rollout
run_alibi_rollout config/rollout/alibi/256/bloom-7b1.yaml results/dclm-baseline/256/bloom-7b1/forward/alibi_forward_stats.npz results/dclm-baseline/256/bloom-7b1/attribution/output_prob_input_grad_l2_mean.npy results/dclm-baseline/256/bloom-7b1/rollout
run_alibi_rollout config/rollout/alibi/256/bloom-176b.yaml results/dclm-baseline/256/bloom-176b/forward/alibi_forward_stats.npz results/dclm-baseline/256/bloom-176b/attribution/output_prob_input_grad_l2_mean.npy results/dclm-baseline/256/bloom-176b/rollout

run_alibi_rollout config/rollout/alibi/256/falcon-rw-7b.yaml results/wikipedia/256/falcon-rw-7b/forward/alibi_forward_stats.npz results/wikipedia/256/falcon-rw-7b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/256/falcon-rw-7b/rollout
run_alibi_rollout config/rollout/alibi/256/mpt-7b.yaml results/wikipedia/256/mpt-7b/forward/alibi_forward_stats.npz results/wikipedia/256/mpt-7b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/256/mpt-7b/rollout
run_alibi_rollout config/rollout/alibi/256/mpt-30b.yaml results/wikipedia/256/mpt-30b/forward/alibi_forward_stats.npz results/wikipedia/256/mpt-30b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/256/mpt-30b/rollout
run_alibi_rollout config/rollout/alibi/256/bloom-7b1.yaml results/wikipedia/256/bloom-7b1/forward/alibi_forward_stats.npz results/wikipedia/256/bloom-7b1/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/256/bloom-7b1/rollout
run_alibi_rollout config/rollout/alibi/256/bloom-176b.yaml results/wikipedia/256/bloom-176b/forward/alibi_forward_stats.npz results/wikipedia/256/bloom-176b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/256/bloom-176b/rollout

# RoPE (paper variant set + approximation ladder)
run_rope_rollout config/rollout/rope/256/qwen2.5-7b.yaml results/fineweb-edu/256/qwen2.5-7b/forward/rope_forward_stats.npz results/fineweb-edu/256/qwen2.5-7b/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/qwen2.5-7b/rollout
run_rope_rollout config/rollout/rope/256/qwen2.5-32b.yaml results/fineweb-edu/256/qwen2.5-32b/forward/rope_forward_stats.npz results/fineweb-edu/256/qwen2.5-32b/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/qwen2.5-32b/rollout
run_rope_rollout config/rollout/rope/256/qwen2.5-72b.yaml results/fineweb-edu/256/qwen2.5-72b/forward/rope_forward_stats.npz results/fineweb-edu/256/qwen2.5-72b/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/qwen2.5-72b/rollout
run_rope_rollout config/rollout/rope/256/qwen3-8b-base.yaml results/fineweb-edu/256/qwen3-8b-base/forward/rope_forward_stats.npz results/fineweb-edu/256/qwen3-8b-base/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/qwen3-8b-base/rollout
run_rope_rollout config/rollout/rope/256/smollm3-3b-base.yaml results/fineweb-edu/256/smollm3-3b-base/forward/rope_forward_stats.npz results/fineweb-edu/256/smollm3-3b-base/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/smollm3-3b-base/rollout

run_rope_rollout config/rollout/rope/256/qwen2.5-7b.yaml results/dclm-baseline/256/qwen2.5-7b/forward/rope_forward_stats.npz results/dclm-baseline/256/qwen2.5-7b/attribution/output_prob_input_grad_l2_mean.npy results/dclm-baseline/256/qwen2.5-7b/rollout
run_rope_rollout config/rollout/rope/256/qwen2.5-32b.yaml results/dclm-baseline/256/qwen2.5-32b/forward/rope_forward_stats.npz results/dclm-baseline/256/qwen2.5-32b/attribution/output_prob_input_grad_l2_mean.npy results/dclm-baseline/256/qwen2.5-32b/rollout
run_rope_rollout config/rollout/rope/256/qwen2.5-72b.yaml results/dclm-baseline/256/qwen2.5-72b/forward/rope_forward_stats.npz results/dclm-baseline/256/qwen2.5-72b/attribution/output_prob_input_grad_l2_mean.npy results/dclm-baseline/256/qwen2.5-72b/rollout
run_rope_rollout config/rollout/rope/256/qwen3-8b-base.yaml results/dclm-baseline/256/qwen3-8b-base/forward/rope_forward_stats.npz results/dclm-baseline/256/qwen3-8b-base/attribution/output_prob_input_grad_l2_mean.npy results/dclm-baseline/256/qwen3-8b-base/rollout
run_rope_rollout config/rollout/rope/256/smollm3-3b-base.yaml results/dclm-baseline/256/smollm3-3b-base/forward/rope_forward_stats.npz results/dclm-baseline/256/smollm3-3b-base/attribution/output_prob_input_grad_l2_mean.npy results/dclm-baseline/256/smollm3-3b-base/rollout

run_rope_rollout config/rollout/rope/256/qwen2.5-7b.yaml results/wikipedia/256/qwen2.5-7b/forward/rope_forward_stats.npz results/wikipedia/256/qwen2.5-7b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/256/qwen2.5-7b/rollout
run_rope_rollout config/rollout/rope/256/qwen2.5-32b.yaml results/wikipedia/256/qwen2.5-32b/forward/rope_forward_stats.npz results/wikipedia/256/qwen2.5-32b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/256/qwen2.5-32b/rollout
run_rope_rollout config/rollout/rope/256/qwen2.5-72b.yaml results/wikipedia/256/qwen2.5-72b/forward/rope_forward_stats.npz results/wikipedia/256/qwen2.5-72b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/256/qwen2.5-72b/rollout
run_rope_rollout config/rollout/rope/256/qwen3-8b-base.yaml results/wikipedia/256/qwen3-8b-base/forward/rope_forward_stats.npz results/wikipedia/256/qwen3-8b-base/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/256/qwen3-8b-base/rollout
run_rope_rollout config/rollout/rope/256/smollm3-3b-base.yaml results/wikipedia/256/smollm3-3b-base/forward/rope_forward_stats.npz results/wikipedia/256/smollm3-3b-base/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/256/smollm3-3b-base/rollout

# ---------------------------------------------------------------------------
# 2. Long-context 2048-token Wikipedia rollouts
# ---------------------------------------------------------------------------
run_alibi_rollout config/rollout/alibi/2048/falcon-rw-7b.yaml results/wikipedia/2048/falcon-rw-7b/forward/alibi_forward_stats.npz results/wikipedia/2048/falcon-rw-7b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/2048/falcon-rw-7b/rollout
run_alibi_rollout config/rollout/alibi/2048/mpt-7b.yaml results/wikipedia/2048/mpt-7b/forward/alibi_forward_stats.npz results/wikipedia/2048/mpt-7b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/2048/mpt-7b/rollout
run_alibi_rollout config/rollout/alibi/2048/mpt-30b.yaml results/wikipedia/2048/mpt-30b/forward/alibi_forward_stats.npz results/wikipedia/2048/mpt-30b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/2048/mpt-30b/rollout
run_alibi_rollout config/rollout/alibi/2048/bloom-7b1.yaml results/wikipedia/2048/bloom-7b1/forward/alibi_forward_stats.npz results/wikipedia/2048/bloom-7b1/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/2048/bloom-7b1/rollout
run_alibi_rollout config/rollout/alibi/2048/bloom-176b.yaml results/wikipedia/2048/bloom-176b/forward/alibi_forward_stats.npz results/wikipedia/2048/bloom-176b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/2048/bloom-176b/rollout

run_rope_rollout config/rollout/rope/2048/qwen2.5-7b.yaml results/wikipedia/2048/qwen2.5-7b/forward/rope_forward_stats.npz results/wikipedia/2048/qwen2.5-7b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/2048/qwen2.5-7b/rollout
run_rope_rollout config/rollout/rope/2048/qwen2.5-32b.yaml results/wikipedia/2048/qwen2.5-32b/forward/rope_forward_stats.npz results/wikipedia/2048/qwen2.5-32b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/2048/qwen2.5-32b/rollout
run_rope_rollout config/rollout/rope/2048/qwen2.5-72b.yaml results/wikipedia/2048/qwen2.5-72b/forward/rope_forward_stats.npz results/wikipedia/2048/qwen2.5-72b/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/2048/qwen2.5-72b/rollout
run_rope_rollout config/rollout/rope/2048/qwen3-8b-base.yaml results/wikipedia/2048/qwen3-8b-base/forward/rope_forward_stats.npz results/wikipedia/2048/qwen3-8b-base/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/2048/qwen3-8b-base/rollout
run_rope_rollout config/rollout/rope/2048/smollm3-3b-base.yaml results/wikipedia/2048/smollm3-3b-base/forward/rope_forward_stats.npz results/wikipedia/2048/smollm3-3b-base/attribution/output_prob_input_grad_l2_mean.npy results/wikipedia/2048/smollm3-3b-base/rollout

# ---------------------------------------------------------------------------
# 3. RoPE mixing-schedule diagnostic ablation (FineWeb-Edu, n=256)
#    (ALiBi reuses rollout/metrics.csv from section 1.)
# ---------------------------------------------------------------------------
run_rope_diagnostic config/rollout/rope/256/qwen2.5-7b.yaml results/fineweb-edu/256/qwen2.5-7b/forward/rope_forward_stats.npz results/fineweb-edu/256/qwen2.5-7b/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/qwen2.5-7b/rollout_diagnostic
run_rope_diagnostic config/rollout/rope/256/qwen2.5-32b.yaml results/fineweb-edu/256/qwen2.5-32b/forward/rope_forward_stats.npz results/fineweb-edu/256/qwen2.5-32b/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/qwen2.5-32b/rollout_diagnostic
run_rope_diagnostic config/rollout/rope/256/qwen2.5-72b.yaml results/fineweb-edu/256/qwen2.5-72b/forward/rope_forward_stats.npz results/fineweb-edu/256/qwen2.5-72b/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/qwen2.5-72b/rollout_diagnostic
run_rope_diagnostic config/rollout/rope/256/qwen3-8b-base.yaml results/fineweb-edu/256/qwen3-8b-base/forward/rope_forward_stats.npz results/fineweb-edu/256/qwen3-8b-base/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/qwen3-8b-base/rollout_diagnostic
run_rope_diagnostic config/rollout/rope/256/smollm3-3b-base.yaml results/fineweb-edu/256/smollm3-3b-base/forward/rope_forward_stats.npz results/fineweb-edu/256/smollm3-3b-base/attribution/output_prob_input_grad_l2_mean.npy results/fineweb-edu/256/smollm3-3b-base/rollout_diagnostic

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

run_rope_monotonicity results/fineweb-edu/256/qwen2.5-7b/forward/rope_forward_stats.npz results/fineweb-edu/256/qwen2.5-7b/monotonicity/samples-1000/monotonicity.csv
run_rope_monotonicity results/fineweb-edu/256/qwen2.5-32b/forward/rope_forward_stats.npz results/fineweb-edu/256/qwen2.5-32b/monotonicity/samples-1000/monotonicity.csv
run_rope_monotonicity results/fineweb-edu/256/qwen2.5-72b/forward/rope_forward_stats.npz results/fineweb-edu/256/qwen2.5-72b/monotonicity/samples-1000/monotonicity.csv
run_rope_monotonicity results/fineweb-edu/256/qwen3-8b-base/forward/rope_forward_stats.npz results/fineweb-edu/256/qwen3-8b-base/monotonicity/samples-1000/monotonicity.csv
run_rope_monotonicity results/fineweb-edu/256/smollm3-3b-base/forward/rope_forward_stats.npz results/fineweb-edu/256/smollm3-3b-base/monotonicity/samples-1000/monotonicity.csv

run_rope_monotonicity results/dclm-baseline/256/qwen2.5-7b/forward/rope_forward_stats.npz results/dclm-baseline/256/qwen2.5-7b/monotonicity/samples-1000/monotonicity.csv
run_rope_monotonicity results/dclm-baseline/256/qwen2.5-32b/forward/rope_forward_stats.npz results/dclm-baseline/256/qwen2.5-32b/monotonicity/samples-1000/monotonicity.csv
run_rope_monotonicity results/dclm-baseline/256/qwen2.5-72b/forward/rope_forward_stats.npz results/dclm-baseline/256/qwen2.5-72b/monotonicity/samples-1000/monotonicity.csv
run_rope_monotonicity results/dclm-baseline/256/qwen3-8b-base/forward/rope_forward_stats.npz results/dclm-baseline/256/qwen3-8b-base/monotonicity/samples-1000/monotonicity.csv
run_rope_monotonicity results/dclm-baseline/256/smollm3-3b-base/forward/rope_forward_stats.npz results/dclm-baseline/256/smollm3-3b-base/monotonicity/samples-1000/monotonicity.csv

run_rope_monotonicity results/wikipedia/256/qwen2.5-7b/forward/rope_forward_stats.npz results/wikipedia/256/qwen2.5-7b/monotonicity/samples-1000/monotonicity.csv
run_rope_monotonicity results/wikipedia/256/qwen2.5-32b/forward/rope_forward_stats.npz results/wikipedia/256/qwen2.5-32b/monotonicity/samples-1000/monotonicity.csv
run_rope_monotonicity results/wikipedia/256/qwen2.5-72b/forward/rope_forward_stats.npz results/wikipedia/256/qwen2.5-72b/monotonicity/samples-1000/monotonicity.csv
run_rope_monotonicity results/wikipedia/256/qwen3-8b-base/forward/rope_forward_stats.npz results/wikipedia/256/qwen3-8b-base/monotonicity/samples-1000/monotonicity.csv
run_rope_monotonicity results/wikipedia/256/smollm3-3b-base/forward/rope_forward_stats.npz results/wikipedia/256/smollm3-3b-base/monotonicity/samples-1000/monotonicity.csv

# ---------------------------------------------------------------------------
# 5. Matched-prompt token blank-out vs. rollout evaluation (FineWeb-Edu, n=256)
# ---------------------------------------------------------------------------
run_blankout_eval results/fineweb-edu/256/falcon-rw-7b/blankout results/fineweb-edu/256/falcon-rw-7b/rollout/alibi_three_norm_results.npz
run_blankout_eval results/fineweb-edu/256/mpt-7b/blankout results/fineweb-edu/256/mpt-7b/rollout/alibi_three_norm_results.npz
run_blankout_eval results/fineweb-edu/256/mpt-30b/blankout results/fineweb-edu/256/mpt-30b/rollout/alibi_three_norm_results.npz
run_blankout_eval results/fineweb-edu/256/bloom-7b1/blankout results/fineweb-edu/256/bloom-7b1/rollout/alibi_three_norm_results.npz
run_blankout_eval results/fineweb-edu/256/bloom-176b/blankout results/fineweb-edu/256/bloom-176b/rollout/alibi_three_norm_results.npz

run_blankout_eval results/fineweb-edu/256/qwen2.5-7b/blankout results/fineweb-edu/256/qwen2.5-7b/rollout/forward_source_profiles.npz
run_blankout_eval results/fineweb-edu/256/qwen2.5-32b/blankout results/fineweb-edu/256/qwen2.5-32b/rollout/forward_source_profiles.npz
run_blankout_eval results/fineweb-edu/256/qwen2.5-72b/blankout results/fineweb-edu/256/qwen2.5-72b/rollout/forward_source_profiles.npz
run_blankout_eval results/fineweb-edu/256/qwen3-8b-base/blankout results/fineweb-edu/256/qwen3-8b-base/rollout/forward_source_profiles.npz
run_blankout_eval results/fineweb-edu/256/smollm3-3b-base/blankout results/fineweb-edu/256/smollm3-3b-base/rollout/forward_source_profiles.npz

# ---------------------------------------------------------------------------
# 6. Render paper tables and figures
# ---------------------------------------------------------------------------
uv run -m src.visualization.render
