#!/usr/bin/env bash
set -euo pipefail

# Phase 1 (GPU): run all Hugging Face model measurements across the 10 models
# (5 ALiBi + 5 RoPE) using the per-(model, dataset, sequence_length) YAML
# configs under config/empirical/.
#
# Each empirical YAML sets save_path: ./results/<dataset>/<length>/<model>;
# runners write into <save_path>/{attribution,forward,blankout}/ automatically.
#
# All downstream rollouts, ablations, monotonicity checks, blank-out W1
# comparisons, and paper figures run on pure CPU via rollout.sh.

run_dir_from_config() {
  local rel="${1#config/empirical/*/}"
  echo "results/${rel%.yaml}"
}

run_attribution() {
  local config="$1"
  local run_dir
  run_dir="$(run_dir_from_config "${config}")"
  if [[ -f "${run_dir}/attribution/output_prob_input_grad_l2_mean.npy" ]]; then
    echo "Skipping existing attribution: ${run_dir}/attribution"
    return 0
  fi
  uv run -m src.attribution.main "${config}"
}

run_alibi_forward() {
  local config="$1"
  local run_dir
  run_dir="$(run_dir_from_config "${config}")"
  if [[ -f "${run_dir}/forward/alibi_forward_stats.npz" ]]; then
    echo "Skipping existing ALiBi forward stats: ${run_dir}/forward"
    return 0
  fi
  uv run -m src.empirical.alibi "${config}"
}

run_rope_forward() {
  local config="$1"
  shift
  local run_dir
  run_dir="$(run_dir_from_config "${config}")"
  if [[ -f "${run_dir}/forward/rope_forward_stats.npz" ]]; then
    echo "Skipping existing RoPE forward stats: ${run_dir}/forward"
    return 0
  fi
  uv run -m src.empirical.rope "${config}" "$@"
}

run_blankout_measure() {
  local config="$1"
  local run_dir
  run_dir="$(run_dir_from_config "${config}")"
  if [[ -f "${run_dir}/blankout/manifest.json" ]] && grep -q '"completed": true' "${run_dir}/blankout/manifest.json"; then
    echo "Skipping completed blank-out measurement: ${run_dir}/blankout"
    return 0
  fi
  uv run -m src.blankout.main "${config}"
}

# ---------------------------------------------------------------------------
# 1. Main 256-token attribution runs (1000 prompts) — ALiBi & RoPE
# ---------------------------------------------------------------------------
run_attribution config/empirical/alibi/fineweb-edu/256/falcon-rw-7b.yaml
run_attribution config/empirical/alibi/fineweb-edu/256/mpt-7b.yaml
run_attribution config/empirical/alibi/fineweb-edu/256/mpt-30b.yaml
run_attribution config/empirical/alibi/fineweb-edu/256/bloom-7b1.yaml
run_attribution config/empirical/alibi/fineweb-edu/256/bloom-176b.yaml

run_attribution config/empirical/alibi/dclm-baseline/256/falcon-rw-7b.yaml
run_attribution config/empirical/alibi/dclm-baseline/256/mpt-7b.yaml
run_attribution config/empirical/alibi/dclm-baseline/256/mpt-30b.yaml
run_attribution config/empirical/alibi/dclm-baseline/256/bloom-7b1.yaml
run_attribution config/empirical/alibi/dclm-baseline/256/bloom-176b.yaml

run_attribution config/empirical/alibi/wikipedia/256/falcon-rw-7b.yaml
run_attribution config/empirical/alibi/wikipedia/256/mpt-7b.yaml
run_attribution config/empirical/alibi/wikipedia/256/mpt-30b.yaml
run_attribution config/empirical/alibi/wikipedia/256/bloom-7b1.yaml
run_attribution config/empirical/alibi/wikipedia/256/bloom-176b.yaml

run_attribution config/empirical/rope/fineweb-edu/256/qwen2.5-7b.yaml
run_attribution config/empirical/rope/fineweb-edu/256/qwen2.5-32b.yaml
run_attribution config/empirical/rope/fineweb-edu/256/qwen2.5-72b.yaml
run_attribution config/empirical/rope/fineweb-edu/256/qwen3-8b-base.yaml
run_attribution config/empirical/rope/fineweb-edu/256/smollm3-3b-base.yaml

run_attribution config/empirical/rope/dclm-baseline/256/qwen2.5-7b.yaml
run_attribution config/empirical/rope/dclm-baseline/256/qwen2.5-32b.yaml
run_attribution config/empirical/rope/dclm-baseline/256/qwen2.5-72b.yaml
run_attribution config/empirical/rope/dclm-baseline/256/qwen3-8b-base.yaml
run_attribution config/empirical/rope/dclm-baseline/256/smollm3-3b-base.yaml

run_attribution config/empirical/rope/wikipedia/256/qwen2.5-7b.yaml
run_attribution config/empirical/rope/wikipedia/256/qwen2.5-32b.yaml
run_attribution config/empirical/rope/wikipedia/256/qwen2.5-72b.yaml
run_attribution config/empirical/rope/wikipedia/256/qwen3-8b-base.yaml
run_attribution config/empirical/rope/wikipedia/256/smollm3-3b-base.yaml

# ---------------------------------------------------------------------------
# 2. Long-context 2048-token attribution runs (1000 prompts, Wikipedia)
# ---------------------------------------------------------------------------
run_attribution config/empirical/alibi/wikipedia/2048/falcon-rw-7b.yaml
run_attribution config/empirical/alibi/wikipedia/2048/mpt-7b.yaml
run_attribution config/empirical/alibi/wikipedia/2048/mpt-30b.yaml
run_attribution config/empirical/alibi/wikipedia/2048/bloom-7b1.yaml
run_attribution config/empirical/alibi/wikipedia/2048/bloom-176b.yaml

run_attribution config/empirical/rope/wikipedia/2048/qwen2.5-7b.yaml
run_attribution config/empirical/rope/wikipedia/2048/qwen2.5-32b.yaml
run_attribution config/empirical/rope/wikipedia/2048/qwen2.5-72b.yaml
run_attribution config/empirical/rope/wikipedia/2048/qwen3-8b-base.yaml
run_attribution config/empirical/rope/wikipedia/2048/smollm3-3b-base.yaml

# ---------------------------------------------------------------------------
# 3. Main 256-token forward branch & kernel measurements (1000 prompts)
#    FineWeb-Edu RoPE runs capture diagnostic stats in the same single pass.
# ---------------------------------------------------------------------------
run_alibi_forward config/empirical/alibi/fineweb-edu/256/falcon-rw-7b.yaml
run_alibi_forward config/empirical/alibi/fineweb-edu/256/mpt-7b.yaml
run_alibi_forward config/empirical/alibi/fineweb-edu/256/mpt-30b.yaml
run_alibi_forward config/empirical/alibi/fineweb-edu/256/bloom-7b1.yaml
run_alibi_forward config/empirical/alibi/fineweb-edu/256/bloom-176b.yaml

run_alibi_forward config/empirical/alibi/dclm-baseline/256/falcon-rw-7b.yaml
run_alibi_forward config/empirical/alibi/dclm-baseline/256/mpt-7b.yaml
run_alibi_forward config/empirical/alibi/dclm-baseline/256/mpt-30b.yaml
run_alibi_forward config/empirical/alibi/dclm-baseline/256/bloom-7b1.yaml
run_alibi_forward config/empirical/alibi/dclm-baseline/256/bloom-176b.yaml

run_alibi_forward config/empirical/alibi/wikipedia/256/falcon-rw-7b.yaml
run_alibi_forward config/empirical/alibi/wikipedia/256/mpt-7b.yaml
run_alibi_forward config/empirical/alibi/wikipedia/256/mpt-30b.yaml
run_alibi_forward config/empirical/alibi/wikipedia/256/bloom-7b1.yaml
run_alibi_forward config/empirical/alibi/wikipedia/256/bloom-176b.yaml

run_rope_forward config/empirical/rope/fineweb-edu/256/qwen2.5-7b.yaml --include-diagnostic
run_rope_forward config/empirical/rope/fineweb-edu/256/qwen2.5-32b.yaml --include-diagnostic
run_rope_forward config/empirical/rope/fineweb-edu/256/qwen2.5-72b.yaml --include-diagnostic
run_rope_forward config/empirical/rope/fineweb-edu/256/qwen3-8b-base.yaml --include-diagnostic
run_rope_forward config/empirical/rope/fineweb-edu/256/smollm3-3b-base.yaml --include-diagnostic

run_rope_forward config/empirical/rope/dclm-baseline/256/qwen2.5-7b.yaml
run_rope_forward config/empirical/rope/dclm-baseline/256/qwen2.5-32b.yaml
run_rope_forward config/empirical/rope/dclm-baseline/256/qwen2.5-72b.yaml
run_rope_forward config/empirical/rope/dclm-baseline/256/qwen3-8b-base.yaml
run_rope_forward config/empirical/rope/dclm-baseline/256/smollm3-3b-base.yaml

run_rope_forward config/empirical/rope/wikipedia/256/qwen2.5-7b.yaml
run_rope_forward config/empirical/rope/wikipedia/256/qwen2.5-32b.yaml
run_rope_forward config/empirical/rope/wikipedia/256/qwen2.5-72b.yaml
run_rope_forward config/empirical/rope/wikipedia/256/qwen3-8b-base.yaml
run_rope_forward config/empirical/rope/wikipedia/256/smollm3-3b-base.yaml

# ---------------------------------------------------------------------------
# 4. Long-context 2048-token forward branch & kernel measurements (Wikipedia)
# ---------------------------------------------------------------------------
run_alibi_forward config/empirical/alibi/wikipedia/2048/falcon-rw-7b.yaml
run_alibi_forward config/empirical/alibi/wikipedia/2048/mpt-7b.yaml
run_alibi_forward config/empirical/alibi/wikipedia/2048/mpt-30b.yaml
run_alibi_forward config/empirical/alibi/wikipedia/2048/bloom-7b1.yaml
run_alibi_forward config/empirical/alibi/wikipedia/2048/bloom-176b.yaml

run_rope_forward config/empirical/rope/wikipedia/2048/qwen2.5-7b.yaml
run_rope_forward config/empirical/rope/wikipedia/2048/qwen2.5-32b.yaml
run_rope_forward config/empirical/rope/wikipedia/2048/qwen2.5-72b.yaml
run_rope_forward config/empirical/rope/wikipedia/2048/qwen3-8b-base.yaml
run_rope_forward config/empirical/rope/wikipedia/2048/smollm3-3b-base.yaml

# ---------------------------------------------------------------------------
# 5. Matched-prompt token blank-out measurements (FineWeb-Edu, n=256, 100 prompts)
# ---------------------------------------------------------------------------
run_blankout_measure config/empirical/alibi/fineweb-edu/256/falcon-rw-7b.yaml
run_blankout_measure config/empirical/alibi/fineweb-edu/256/mpt-7b.yaml
run_blankout_measure config/empirical/alibi/fineweb-edu/256/mpt-30b.yaml
run_blankout_measure config/empirical/alibi/fineweb-edu/256/bloom-7b1.yaml
run_blankout_measure config/empirical/alibi/fineweb-edu/256/bloom-176b.yaml

run_blankout_measure config/empirical/rope/fineweb-edu/256/qwen2.5-7b.yaml
run_blankout_measure config/empirical/rope/fineweb-edu/256/qwen2.5-32b.yaml
run_blankout_measure config/empirical/rope/fineweb-edu/256/qwen2.5-72b.yaml
run_blankout_measure config/empirical/rope/fineweb-edu/256/qwen3-8b-base.yaml
run_blankout_measure config/empirical/rope/fineweb-edu/256/smollm3-3b-base.yaml
