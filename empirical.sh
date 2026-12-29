#!/usr/bin/env bash
set -euo pipefail

# Phase 1 (GPU): run all Hugging Face model measurements across the 10 models
# (5 ALiBi + 5 RoPE) using the per-(model, dataset, sequence_length) YAML
# configs under config/empirical/.
#
# Each empirical YAML declares its enabled measurement tasks and loads the
# checkpoint once per (model, dataset, sequence_length) setting, writing outputs
# under <save_path>/{forward,attribution,blankout}/.
#
# All downstream rollouts, approximation ladders, monotonicity checks,
# blank-out W1 comparisons, and paper figures run on pure CPU via rollout.sh.

run_empirical() {
  local config="$1"
  uv run -m src.empirical.main "${config}"
}

# ---------------------------------------------------------------------------
# 1. Main 256-token runs (1000 prompts; FineWeb-Edu includes 100-prompt blank-out)
# ---------------------------------------------------------------------------
run_empirical config/empirical/alibi/fineweb-edu/256/falcon-rw-7b.yaml
run_empirical config/empirical/alibi/fineweb-edu/256/mpt-7b.yaml
run_empirical config/empirical/alibi/fineweb-edu/256/mpt-30b.yaml
run_empirical config/empirical/alibi/fineweb-edu/256/bloom-7b1.yaml
run_empirical config/empirical/alibi/fineweb-edu/256/bloom-176b.yaml

run_empirical config/empirical/alibi/dclm-baseline/256/falcon-rw-7b.yaml
run_empirical config/empirical/alibi/dclm-baseline/256/mpt-7b.yaml
run_empirical config/empirical/alibi/dclm-baseline/256/mpt-30b.yaml
run_empirical config/empirical/alibi/dclm-baseline/256/bloom-7b1.yaml
run_empirical config/empirical/alibi/dclm-baseline/256/bloom-176b.yaml

run_empirical config/empirical/alibi/wikipedia/256/falcon-rw-7b.yaml
run_empirical config/empirical/alibi/wikipedia/256/mpt-7b.yaml
run_empirical config/empirical/alibi/wikipedia/256/mpt-30b.yaml
run_empirical config/empirical/alibi/wikipedia/256/bloom-7b1.yaml
run_empirical config/empirical/alibi/wikipedia/256/bloom-176b.yaml

run_empirical config/empirical/rope/fineweb-edu/256/qwen2.5-7b.yaml
run_empirical config/empirical/rope/fineweb-edu/256/qwen2.5-32b.yaml
run_empirical config/empirical/rope/fineweb-edu/256/qwen2.5-72b.yaml
run_empirical config/empirical/rope/fineweb-edu/256/qwen3-8b-base.yaml
run_empirical config/empirical/rope/fineweb-edu/256/smollm3-3b-base.yaml

run_empirical config/empirical/rope/dclm-baseline/256/qwen2.5-7b.yaml
run_empirical config/empirical/rope/dclm-baseline/256/qwen2.5-32b.yaml
run_empirical config/empirical/rope/dclm-baseline/256/qwen2.5-72b.yaml
run_empirical config/empirical/rope/dclm-baseline/256/qwen3-8b-base.yaml
run_empirical config/empirical/rope/dclm-baseline/256/smollm3-3b-base.yaml

run_empirical config/empirical/rope/wikipedia/256/qwen2.5-7b.yaml
run_empirical config/empirical/rope/wikipedia/256/qwen2.5-32b.yaml
run_empirical config/empirical/rope/wikipedia/256/qwen2.5-72b.yaml
run_empirical config/empirical/rope/wikipedia/256/qwen3-8b-base.yaml
run_empirical config/empirical/rope/wikipedia/256/smollm3-3b-base.yaml

# ---------------------------------------------------------------------------
# 2. Long-context 2048-token runs (1000 prompts, Wikipedia)
# ---------------------------------------------------------------------------
run_empirical config/empirical/alibi/wikipedia/2048/falcon-rw-7b.yaml
run_empirical config/empirical/alibi/wikipedia/2048/mpt-7b.yaml
run_empirical config/empirical/alibi/wikipedia/2048/mpt-30b.yaml
run_empirical config/empirical/alibi/wikipedia/2048/bloom-7b1.yaml
run_empirical config/empirical/alibi/wikipedia/2048/bloom-176b.yaml

run_empirical config/empirical/rope/wikipedia/2048/qwen2.5-7b.yaml
run_empirical config/empirical/rope/wikipedia/2048/qwen2.5-32b.yaml
run_empirical config/empirical/rope/wikipedia/2048/qwen2.5-72b.yaml
run_empirical config/empirical/rope/wikipedia/2048/qwen3-8b-base.yaml
run_empirical config/empirical/rope/wikipedia/2048/smollm3-3b-base.yaml

# ---------------------------------------------------------------------------
# 3. RoPE stochastic-monotonicity kernel runs (10000 prompts, n=256, all 3 datasets)
# ---------------------------------------------------------------------------
run_empirical config/empirical/rope/fineweb-edu/256/monotonicity/qwen2.5-7b.yaml
run_empirical config/empirical/rope/fineweb-edu/256/monotonicity/qwen2.5-32b.yaml
run_empirical config/empirical/rope/fineweb-edu/256/monotonicity/qwen2.5-72b.yaml
run_empirical config/empirical/rope/fineweb-edu/256/monotonicity/qwen3-8b-base.yaml
run_empirical config/empirical/rope/fineweb-edu/256/monotonicity/smollm3-3b-base.yaml

run_empirical config/empirical/rope/dclm-baseline/256/monotonicity/qwen2.5-7b.yaml
run_empirical config/empirical/rope/dclm-baseline/256/monotonicity/qwen2.5-32b.yaml
run_empirical config/empirical/rope/dclm-baseline/256/monotonicity/qwen2.5-72b.yaml
run_empirical config/empirical/rope/dclm-baseline/256/monotonicity/qwen3-8b-base.yaml
run_empirical config/empirical/rope/dclm-baseline/256/monotonicity/smollm3-3b-base.yaml

run_empirical config/empirical/rope/wikipedia/256/monotonicity/qwen2.5-7b.yaml
run_empirical config/empirical/rope/wikipedia/256/monotonicity/qwen2.5-32b.yaml
run_empirical config/empirical/rope/wikipedia/256/monotonicity/qwen2.5-72b.yaml
run_empirical config/empirical/rope/wikipedia/256/monotonicity/qwen3-8b-base.yaml
run_empirical config/empirical/rope/wikipedia/256/monotonicity/smollm3-3b-base.yaml
