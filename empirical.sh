#!/usr/bin/env bash
set -euo pipefail

# Phase 1 (GPU): run all Hugging Face model measurements across the 10 models
# (5 ALiBi + 5 RoPE) using the per-(model, dataset, sequence_length) YAML
# configs under config/empirical/.
#
# Produces:
#   - attribution/output_prob_input_grad_l2_mean.{pt,npy,csv}
#   - forward/{alibi,rope}_forward_stats.npz
#   - blankout/blankout_profiles.npz (FineWeb-Edu, n=256, 100 prompts)
#
# All downstream rollouts, ablations, monotonicity checks, blank-out W1
# comparisons, and paper figures run on pure CPU via rollout.sh.

run_attribution() {
  local config="$1"
  local output_dir="$2"
  if [[ -f "${output_dir}/output_prob_input_grad_l2_mean.npy" ]]; then
    echo "Skipping existing attribution: ${output_dir}"
    return 0
  fi
  uv run -m src.attribution.main \
    "${config}" \
    "${output_dir}" \
    --seed 42 \
    --checkpoint-every 25
}

run_alibi_forward() {
  local config="$1"
  local output_dir="$2"
  if [[ -f "${output_dir}/alibi_forward_stats.npz" ]]; then
    echo "Skipping existing ALiBi forward stats: ${output_dir}"
    return 0
  fi
  uv run -m src.empirical.alibi \
    --eval-config "${config}" \
    --output-dir "${output_dir}" \
    --checkpoint-every 25 \
    --seed 42
}

run_rope_forward() {
  local config="$1"
  local output_dir="$2"
  shift 2
  if [[ -f "${output_dir}/rope_forward_stats.npz" ]]; then
    echo "Skipping existing RoPE forward stats: ${output_dir}"
    return 0
  fi
  uv run -m src.empirical.rope \
    --eval-config "${config}" \
    --output-dir "${output_dir}" \
    --query-chunk-size 16 \
    --checkpoint-every 25 \
    --seed 42 \
    "$@"
}

run_blankout_measure() {
  local config="$1"
  local output_dir="$2"
  if [[ -f "${output_dir}/manifest.json" ]] && grep -q '"completed": true' "${output_dir}/manifest.json"; then
    echo "Skipping completed blank-out measurement: ${output_dir}"
    return 0
  fi
  uv run -m src.blankout.main \
    --eval-config "${config}" \
    --output-dir "${output_dir}" \
    --num-samples 100 \
    --checkpoint-every 25 \
    --seed 42
}

# ---------------------------------------------------------------------------
# 1. Main 256-token attribution runs (1000 prompts) — ALiBi & RoPE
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
# 2. Long-context 2048-token attribution runs (1000 prompts, Wikipedia)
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

# ---------------------------------------------------------------------------
# 3. Main 256-token forward branch & kernel measurements (1000 prompts)
#    FineWeb-Edu RoPE runs capture diagnostic stats in the same single pass.
# ---------------------------------------------------------------------------
run_alibi_forward config/empirical/alibi/fineweb-edu/256/falcon-rw-7b.yaml results/fineweb-edu/256/falcon-rw-7b/forward
run_alibi_forward config/empirical/alibi/fineweb-edu/256/mpt-7b.yaml results/fineweb-edu/256/mpt-7b/forward
run_alibi_forward config/empirical/alibi/fineweb-edu/256/mpt-30b.yaml results/fineweb-edu/256/mpt-30b/forward
run_alibi_forward config/empirical/alibi/fineweb-edu/256/bloom-7b1.yaml results/fineweb-edu/256/bloom-7b1/forward
run_alibi_forward config/empirical/alibi/fineweb-edu/256/bloom-176b.yaml results/fineweb-edu/256/bloom-176b/forward

run_alibi_forward config/empirical/alibi/dclm-baseline/256/falcon-rw-7b.yaml results/dclm-baseline/256/falcon-rw-7b/forward
run_alibi_forward config/empirical/alibi/dclm-baseline/256/mpt-7b.yaml results/dclm-baseline/256/mpt-7b/forward
run_alibi_forward config/empirical/alibi/dclm-baseline/256/mpt-30b.yaml results/dclm-baseline/256/mpt-30b/forward
run_alibi_forward config/empirical/alibi/dclm-baseline/256/bloom-7b1.yaml results/dclm-baseline/256/bloom-7b1/forward
run_alibi_forward config/empirical/alibi/dclm-baseline/256/bloom-176b.yaml results/dclm-baseline/256/bloom-176b/forward

run_alibi_forward config/empirical/alibi/wikipedia/256/falcon-rw-7b.yaml results/wikipedia/256/falcon-rw-7b/forward
run_alibi_forward config/empirical/alibi/wikipedia/256/mpt-7b.yaml results/wikipedia/256/mpt-7b/forward
run_alibi_forward config/empirical/alibi/wikipedia/256/mpt-30b.yaml results/wikipedia/256/mpt-30b/forward
run_alibi_forward config/empirical/alibi/wikipedia/256/bloom-7b1.yaml results/wikipedia/256/bloom-7b1/forward
run_alibi_forward config/empirical/alibi/wikipedia/256/bloom-176b.yaml results/wikipedia/256/bloom-176b/forward

run_rope_forward config/empirical/rope/fineweb-edu/256/qwen2.5-7b.yaml results/fineweb-edu/256/qwen2.5-7b/forward --include-diagnostic
run_rope_forward config/empirical/rope/fineweb-edu/256/qwen2.5-32b.yaml results/fineweb-edu/256/qwen2.5-32b/forward --include-diagnostic
run_rope_forward config/empirical/rope/fineweb-edu/256/qwen2.5-72b.yaml results/fineweb-edu/256/qwen2.5-72b/forward --include-diagnostic
run_rope_forward config/empirical/rope/fineweb-edu/256/qwen3-8b-base.yaml results/fineweb-edu/256/qwen3-8b-base/forward --include-diagnostic
run_rope_forward config/empirical/rope/fineweb-edu/256/smollm3-3b-base.yaml results/fineweb-edu/256/smollm3-3b-base/forward --include-diagnostic

run_rope_forward config/empirical/rope/dclm-baseline/256/qwen2.5-7b.yaml results/dclm-baseline/256/qwen2.5-7b/forward
run_rope_forward config/empirical/rope/dclm-baseline/256/qwen2.5-32b.yaml results/dclm-baseline/256/qwen2.5-32b/forward
run_rope_forward config/empirical/rope/dclm-baseline/256/qwen2.5-72b.yaml results/dclm-baseline/256/qwen2.5-72b/forward
run_rope_forward config/empirical/rope/dclm-baseline/256/qwen3-8b-base.yaml results/dclm-baseline/256/qwen3-8b-base/forward
run_rope_forward config/empirical/rope/dclm-baseline/256/smollm3-3b-base.yaml results/dclm-baseline/256/smollm3-3b-base/forward

run_rope_forward config/empirical/rope/wikipedia/256/qwen2.5-7b.yaml results/wikipedia/256/qwen2.5-7b/forward
run_rope_forward config/empirical/rope/wikipedia/256/qwen2.5-32b.yaml results/wikipedia/256/qwen2.5-32b/forward
run_rope_forward config/empirical/rope/wikipedia/256/qwen2.5-72b.yaml results/wikipedia/256/qwen2.5-72b/forward
run_rope_forward config/empirical/rope/wikipedia/256/qwen3-8b-base.yaml results/wikipedia/256/qwen3-8b-base/forward
run_rope_forward config/empirical/rope/wikipedia/256/smollm3-3b-base.yaml results/wikipedia/256/smollm3-3b-base/forward

# ---------------------------------------------------------------------------
# 4. Long-context 2048-token forward branch & kernel measurements (Wikipedia)
# ---------------------------------------------------------------------------
run_alibi_forward config/empirical/alibi/wikipedia/2048/falcon-rw-7b.yaml results/wikipedia/2048/falcon-rw-7b/forward
run_alibi_forward config/empirical/alibi/wikipedia/2048/mpt-7b.yaml results/wikipedia/2048/mpt-7b/forward
run_alibi_forward config/empirical/alibi/wikipedia/2048/mpt-30b.yaml results/wikipedia/2048/mpt-30b/forward
run_alibi_forward config/empirical/alibi/wikipedia/2048/bloom-7b1.yaml results/wikipedia/2048/bloom-7b1/forward
run_alibi_forward config/empirical/alibi/wikipedia/2048/bloom-176b.yaml results/wikipedia/2048/bloom-176b/forward

run_rope_forward config/empirical/rope/wikipedia/2048/qwen2.5-7b.yaml results/wikipedia/2048/qwen2.5-7b/forward
run_rope_forward config/empirical/rope/wikipedia/2048/qwen2.5-32b.yaml results/wikipedia/2048/qwen2.5-32b/forward
run_rope_forward config/empirical/rope/wikipedia/2048/qwen2.5-72b.yaml results/wikipedia/2048/qwen2.5-72b/forward
run_rope_forward config/empirical/rope/wikipedia/2048/qwen3-8b-base.yaml results/wikipedia/2048/qwen3-8b-base/forward
run_rope_forward config/empirical/rope/wikipedia/2048/smollm3-3b-base.yaml results/wikipedia/2048/smollm3-3b-base/forward

# ---------------------------------------------------------------------------
# 5. Matched-prompt token blank-out measurements (FineWeb-Edu, n=256, 100 prompts)
# ---------------------------------------------------------------------------
run_blankout_measure config/empirical/alibi/fineweb-edu/256/falcon-rw-7b.yaml results/fineweb-edu/256/falcon-rw-7b/blankout
run_blankout_measure config/empirical/alibi/fineweb-edu/256/mpt-7b.yaml results/fineweb-edu/256/mpt-7b/blankout
run_blankout_measure config/empirical/alibi/fineweb-edu/256/mpt-30b.yaml results/fineweb-edu/256/mpt-30b/blankout
run_blankout_measure config/empirical/alibi/fineweb-edu/256/bloom-7b1.yaml results/fineweb-edu/256/bloom-7b1/blankout
run_blankout_measure config/empirical/alibi/fineweb-edu/256/bloom-176b.yaml results/fineweb-edu/256/bloom-176b/blankout

run_blankout_measure config/empirical/rope/fineweb-edu/256/qwen2.5-7b.yaml results/fineweb-edu/256/qwen2.5-7b/blankout
run_blankout_measure config/empirical/rope/fineweb-edu/256/qwen2.5-32b.yaml results/fineweb-edu/256/qwen2.5-32b/blankout
run_blankout_measure config/empirical/rope/fineweb-edu/256/qwen2.5-72b.yaml results/fineweb-edu/256/qwen2.5-72b/blankout
run_blankout_measure config/empirical/rope/fineweb-edu/256/qwen3-8b-base.yaml results/fineweb-edu/256/qwen3-8b-base/blankout
run_blankout_measure config/empirical/rope/fineweb-edu/256/smollm3-3b-base.yaml results/fineweb-edu/256/smollm3-3b-base/blankout
