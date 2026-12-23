#!/usr/bin/env bash
set -euo pipefail

# Phase 2 (pure CPU): run all rollout evaluations, approximation ladders,
# diagnostic mixing ablations, stochastic monotonicity checks, blank-out W1
# comparisons, and paper table/figure rendering without loading any LLM.
#
# Uses dataset-agnostic configs under config/rollout/ paired with each run
# directory results/<dataset>/<length>/<model> populated by empirical.sh.

run_alibi_rollout() {
  local rollout_config="$1"
  local run_dir="$2"
  if [[ -f "${run_dir}/rollout/alibi_three_norm_results.npz" ]]; then
    echo "Skipping existing ALiBi rollout: ${run_dir}/rollout"
    return 0
  fi
  uv run -m src.rollout.alibi "${rollout_config}" "${run_dir}"
}

run_rope_rollout() {
  local rollout_config="$1"
  local run_dir="$2"
  if [[ ! -f "${run_dir}/rollout/forward_source_profiles.npz" ]]; then
    uv run -m src.rollout.rope "${rollout_config}" "${run_dir}"
  else
    echo "Skipping existing RoPE rollout: ${run_dir}/rollout"
  fi
  if [[ ! -f "${run_dir}/rollout/approximation_ladder_metrics.csv" ]]; then
    uv run -m src.rollout.approximations "${run_dir}/rollout"
  fi
}

run_rope_diagnostic() {
  local rollout_config="$1"
  local run_dir="$2"
  if [[ -f "${run_dir}/rollout_diagnostic/forward_source_profiles.npz" ]]; then
    echo "Skipping existing RoPE diagnostic rollout: ${run_dir}/rollout_diagnostic"
    return 0
  fi
  uv run -m src.rollout.rope "${rollout_config}" "${run_dir}" --variant-set diagnostic
}

run_alibi_monotonicity() {
  local rollout_config="$1"
  local run_dir="$2"
  local output_csv="${run_dir}/monotonicity.csv"
  if [[ -f "${output_csv}" ]]; then
    echo "Skipping existing ALiBi monotonicity: ${output_csv}"
    return 0
  fi
  uv run -m src.rollout.monotonicity \
    --rollout-config "${rollout_config}" \
    --output "${output_csv}"
}

run_rope_monotonicity() {
  local run_dir="$1"
  local output_csv="${run_dir}/monotonicity/samples-1000/monotonicity.csv"
  if [[ -f "${output_csv}" ]]; then
    echo "Skipping existing RoPE monotonicity: ${output_csv}"
    return 0
  fi
  uv run -m src.rollout.monotonicity \
    --profiles "${run_dir}/forward/rope_forward_stats.npz" \
    --kernel-key mean_forward_alti_attention \
    --output "${output_csv}"
}

run_blankout_eval() {
  local run_dir="$1"
  if [[ -f "${run_dir}/blankout/metrics.csv" ]] && grep -q '^adaptive,' "${run_dir}/blankout/metrics.csv"; then
    echo "Skipping existing blank-out evaluation: ${run_dir}/blankout"
    return 0
  fi
  uv run -m src.blankout.evaluate "${run_dir}"
}

# ---------------------------------------------------------------------------
# 1. Main 256-token rollouts and approximation ladders
# ---------------------------------------------------------------------------
# ALiBi (writes both rollout metrics and approximation_metrics.csv)
run_alibi_rollout config/rollout/alibi/256/falcon-rw-7b.yaml results/fineweb-edu/256/falcon-rw-7b
run_alibi_rollout config/rollout/alibi/256/mpt-7b.yaml results/fineweb-edu/256/mpt-7b
run_alibi_rollout config/rollout/alibi/256/mpt-30b.yaml results/fineweb-edu/256/mpt-30b
run_alibi_rollout config/rollout/alibi/256/bloom-7b1.yaml results/fineweb-edu/256/bloom-7b1
run_alibi_rollout config/rollout/alibi/256/bloom-176b.yaml results/fineweb-edu/256/bloom-176b

run_alibi_rollout config/rollout/alibi/256/falcon-rw-7b.yaml results/dclm-baseline/256/falcon-rw-7b
run_alibi_rollout config/rollout/alibi/256/mpt-7b.yaml results/dclm-baseline/256/mpt-7b
run_alibi_rollout config/rollout/alibi/256/mpt-30b.yaml results/dclm-baseline/256/mpt-30b
run_alibi_rollout config/rollout/alibi/256/bloom-7b1.yaml results/dclm-baseline/256/bloom-7b1
run_alibi_rollout config/rollout/alibi/256/bloom-176b.yaml results/dclm-baseline/256/bloom-176b

run_alibi_rollout config/rollout/alibi/256/falcon-rw-7b.yaml results/wikipedia/256/falcon-rw-7b
run_alibi_rollout config/rollout/alibi/256/mpt-7b.yaml results/wikipedia/256/mpt-7b
run_alibi_rollout config/rollout/alibi/256/mpt-30b.yaml results/wikipedia/256/mpt-30b
run_alibi_rollout config/rollout/alibi/256/bloom-7b1.yaml results/wikipedia/256/bloom-7b1
run_alibi_rollout config/rollout/alibi/256/bloom-176b.yaml results/wikipedia/256/bloom-176b

# RoPE (paper variant set + approximation ladder)
run_rope_rollout config/rollout/rope/256/qwen2.5-7b.yaml results/fineweb-edu/256/qwen2.5-7b
run_rope_rollout config/rollout/rope/256/qwen2.5-32b.yaml results/fineweb-edu/256/qwen2.5-32b
run_rope_rollout config/rollout/rope/256/qwen2.5-72b.yaml results/fineweb-edu/256/qwen2.5-72b
run_rope_rollout config/rollout/rope/256/qwen3-8b-base.yaml results/fineweb-edu/256/qwen3-8b-base
run_rope_rollout config/rollout/rope/256/smollm3-3b-base.yaml results/fineweb-edu/256/smollm3-3b-base

run_rope_rollout config/rollout/rope/256/qwen2.5-7b.yaml results/dclm-baseline/256/qwen2.5-7b
run_rope_rollout config/rollout/rope/256/qwen2.5-32b.yaml results/dclm-baseline/256/qwen2.5-32b
run_rope_rollout config/rollout/rope/256/qwen2.5-72b.yaml results/dclm-baseline/256/qwen2.5-72b
run_rope_rollout config/rollout/rope/256/qwen3-8b-base.yaml results/dclm-baseline/256/qwen3-8b-base
run_rope_rollout config/rollout/rope/256/smollm3-3b-base.yaml results/dclm-baseline/256/smollm3-3b-base

run_rope_rollout config/rollout/rope/256/qwen2.5-7b.yaml results/wikipedia/256/qwen2.5-7b
run_rope_rollout config/rollout/rope/256/qwen2.5-32b.yaml results/wikipedia/256/qwen2.5-32b
run_rope_rollout config/rollout/rope/256/qwen2.5-72b.yaml results/wikipedia/256/qwen2.5-72b
run_rope_rollout config/rollout/rope/256/qwen3-8b-base.yaml results/wikipedia/256/qwen3-8b-base
run_rope_rollout config/rollout/rope/256/smollm3-3b-base.yaml results/wikipedia/256/smollm3-3b-base

# ---------------------------------------------------------------------------
# 2. Long-context 2048-token Wikipedia rollouts
# ---------------------------------------------------------------------------
run_alibi_rollout config/rollout/alibi/2048/falcon-rw-7b.yaml results/wikipedia/2048/falcon-rw-7b
run_alibi_rollout config/rollout/alibi/2048/mpt-7b.yaml results/wikipedia/2048/mpt-7b
run_alibi_rollout config/rollout/alibi/2048/mpt-30b.yaml results/wikipedia/2048/mpt-30b
run_alibi_rollout config/rollout/alibi/2048/bloom-7b1.yaml results/wikipedia/2048/bloom-7b1
run_alibi_rollout config/rollout/alibi/2048/bloom-176b.yaml results/wikipedia/2048/bloom-176b

run_rope_rollout config/rollout/rope/2048/qwen2.5-7b.yaml results/wikipedia/2048/qwen2.5-7b
run_rope_rollout config/rollout/rope/2048/qwen2.5-32b.yaml results/wikipedia/2048/qwen2.5-32b
run_rope_rollout config/rollout/rope/2048/qwen2.5-72b.yaml results/wikipedia/2048/qwen2.5-72b
run_rope_rollout config/rollout/rope/2048/qwen3-8b-base.yaml results/wikipedia/2048/qwen3-8b-base
run_rope_rollout config/rollout/rope/2048/smollm3-3b-base.yaml results/wikipedia/2048/smollm3-3b-base

# ---------------------------------------------------------------------------
# 3. RoPE mixing-schedule diagnostic ablation (FineWeb-Edu, n=256)
#    (ALiBi reuses rollout/metrics.csv from section 1.)
# ---------------------------------------------------------------------------
run_rope_diagnostic config/rollout/rope/256/qwen2.5-7b.yaml results/fineweb-edu/256/qwen2.5-7b
run_rope_diagnostic config/rollout/rope/256/qwen2.5-32b.yaml results/fineweb-edu/256/qwen2.5-32b
run_rope_diagnostic config/rollout/rope/256/qwen2.5-72b.yaml results/fineweb-edu/256/qwen2.5-72b
run_rope_diagnostic config/rollout/rope/256/qwen3-8b-base.yaml results/fineweb-edu/256/qwen3-8b-base
run_rope_diagnostic config/rollout/rope/256/smollm3-3b-base.yaml results/fineweb-edu/256/smollm3-3b-base

# ---------------------------------------------------------------------------
# 4. Stochastic monotonicity verification (n=256, all 3 datasets)
# ---------------------------------------------------------------------------
run_alibi_monotonicity config/rollout/alibi/256/falcon-rw-7b.yaml results/fineweb-edu/256/falcon-rw-7b
run_alibi_monotonicity config/rollout/alibi/256/mpt-7b.yaml results/fineweb-edu/256/mpt-7b
run_alibi_monotonicity config/rollout/alibi/256/mpt-30b.yaml results/fineweb-edu/256/mpt-30b
run_alibi_monotonicity config/rollout/alibi/256/bloom-7b1.yaml results/fineweb-edu/256/bloom-7b1
run_alibi_monotonicity config/rollout/alibi/256/bloom-176b.yaml results/fineweb-edu/256/bloom-176b

run_alibi_monotonicity config/rollout/alibi/256/falcon-rw-7b.yaml results/dclm-baseline/256/falcon-rw-7b
run_alibi_monotonicity config/rollout/alibi/256/mpt-7b.yaml results/dclm-baseline/256/mpt-7b
run_alibi_monotonicity config/rollout/alibi/256/mpt-30b.yaml results/dclm-baseline/256/mpt-30b
run_alibi_monotonicity config/rollout/alibi/256/bloom-7b1.yaml results/dclm-baseline/256/bloom-7b1
run_alibi_monotonicity config/rollout/alibi/256/bloom-176b.yaml results/dclm-baseline/256/bloom-176b

run_alibi_monotonicity config/rollout/alibi/256/falcon-rw-7b.yaml results/wikipedia/256/falcon-rw-7b
run_alibi_monotonicity config/rollout/alibi/256/mpt-7b.yaml results/wikipedia/256/mpt-7b
run_alibi_monotonicity config/rollout/alibi/256/mpt-30b.yaml results/wikipedia/256/mpt-30b
run_alibi_monotonicity config/rollout/alibi/256/bloom-7b1.yaml results/wikipedia/256/bloom-7b1
run_alibi_monotonicity config/rollout/alibi/256/bloom-176b.yaml results/wikipedia/256/bloom-176b

run_rope_monotonicity results/fineweb-edu/256/qwen2.5-7b
run_rope_monotonicity results/fineweb-edu/256/qwen2.5-32b
run_rope_monotonicity results/fineweb-edu/256/qwen2.5-72b
run_rope_monotonicity results/fineweb-edu/256/qwen3-8b-base
run_rope_monotonicity results/fineweb-edu/256/smollm3-3b-base

run_rope_monotonicity results/dclm-baseline/256/qwen2.5-7b
run_rope_monotonicity results/dclm-baseline/256/qwen2.5-32b
run_rope_monotonicity results/dclm-baseline/256/qwen2.5-72b
run_rope_monotonicity results/dclm-baseline/256/qwen3-8b-base
run_rope_monotonicity results/dclm-baseline/256/smollm3-3b-base

run_rope_monotonicity results/wikipedia/256/qwen2.5-7b
run_rope_monotonicity results/wikipedia/256/qwen2.5-32b
run_rope_monotonicity results/wikipedia/256/qwen2.5-72b
run_rope_monotonicity results/wikipedia/256/qwen3-8b-base
run_rope_monotonicity results/wikipedia/256/smollm3-3b-base

# ---------------------------------------------------------------------------
# 5. Matched-prompt token blank-out vs. rollout evaluation (FineWeb-Edu, n=256)
# ---------------------------------------------------------------------------
run_blankout_eval results/fineweb-edu/256/falcon-rw-7b
run_blankout_eval results/fineweb-edu/256/mpt-7b
run_blankout_eval results/fineweb-edu/256/mpt-30b
run_blankout_eval results/fineweb-edu/256/bloom-7b1
run_blankout_eval results/fineweb-edu/256/bloom-176b

run_blankout_eval results/fineweb-edu/256/qwen2.5-7b
run_blankout_eval results/fineweb-edu/256/qwen2.5-32b
run_blankout_eval results/fineweb-edu/256/qwen2.5-72b
run_blankout_eval results/fineweb-edu/256/qwen3-8b-base
run_blankout_eval results/fineweb-edu/256/smollm3-3b-base

# ---------------------------------------------------------------------------
# 6. Render paper tables and figures
# ---------------------------------------------------------------------------
uv run -m src.visualization.render
