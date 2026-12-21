#!/usr/bin/env bash
set -euo pipefail

# Run beta-scaling attention-branch interventions on FineWeb-Edu (n=256,
# 1024 prompts, betas in {0.8, 1.0, 1.2}) across the 6 intervention models.
#
# RoPE report generation expects the corresponding rollout bundle from
# rollout.sh at results/fineweb-edu/256/<model>/rollout/forward_source_profiles.npz.

run_intervention_common() {
  local eval_config="$1"
  local root="$2"
  local manifest="${root}/prompt_manifest.pt"
  local branch_stats="${root}/baseline_branch_stats.pt"

  if [[ ! -f "${manifest}" ]]; then
    uv run --env-file .env -m src.intervention.make_manifest \
      --config "${eval_config}" \
      --num-prompts 1024 \
      --seed 42 \
      --output "${manifest}"
  fi
  if [[ ! -f "${branch_stats}" ]]; then
    uv run --env-file .env -m src.intervention.shapley_baseline \
      --config "${eval_config}" \
      --manifest "${manifest}" \
      --output "${branch_stats}"
  fi
  for beta in 0.8 1.0 1.2; do
    local beta_dir="${root}/beta_${beta}"
    if [[ ! -f "${beta_dir}/gradient_profile.pt" ]]; then
      uv run --env-file .env -m src.intervention.beta_gradient \
        --config "${eval_config}" \
        --manifest "${manifest}" \
        --beta "${beta}" \
        --output-dir "${beta_dir}" \
        --seed 42
    fi
  done
}

run_alibi_intervention() {
  local eval_config="$1"
  local rollout_config="$2"
  local root="$3"
  run_intervention_common "${eval_config}" "${root}"
  uv run --env-file .env -m src.intervention.beta_report \
    --root "${root}" \
    --baseline-rollout-config "${rollout_config}" \
    --branch-stats "${root}/baseline_branch_stats.pt"
}

run_rope_intervention() {
  local eval_config="$1"
  local kernel_npz="$2"
  local root="$3"
  run_intervention_common "${eval_config}" "${root}"
  uv run --env-file .env -m src.intervention.beta_report \
    --root "${root}" \
    --kernel-npz "${kernel_npz}" \
    --branch-stats "${root}/baseline_branch_stats.pt"
}

# ALiBi models
run_alibi_intervention config/empirical/alibi/fineweb-edu/256/bloom-7b1.yaml config/rollout/alibi/256/bloom-7b1.yaml results/intervention/bloom-7b1
run_alibi_intervention config/empirical/alibi/fineweb-edu/256/mpt-7b.yaml config/rollout/alibi/256/mpt-7b.yaml results/intervention/mpt-7b
run_alibi_intervention config/empirical/alibi/fineweb-edu/256/falcon-rw-7b.yaml config/rollout/alibi/256/falcon-rw-7b.yaml results/intervention/falcon-rw-7b

# RoPE models
run_rope_intervention config/empirical/rope/fineweb-edu/256/qwen2.5-7b.yaml results/fineweb-edu/256/qwen2.5-7b/rollout/forward_source_profiles.npz results/intervention/qwen2.5-7b
run_rope_intervention config/empirical/rope/fineweb-edu/256/qwen3-8b-base.yaml results/fineweb-edu/256/qwen3-8b-base/rollout/forward_source_profiles.npz results/intervention/qwen3-8b-base
run_rope_intervention config/empirical/rope/fineweb-edu/256/smollm3-3b-base.yaml results/fineweb-edu/256/smollm3-3b-base/rollout/forward_source_profiles.npz results/intervention/smollm3-3b-base
