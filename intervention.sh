#!/usr/bin/env bash
set -euo pipefail

# Run beta-scaling attention-branch interventions on FineWeb-Edu (n=256)
# across the 6 intervention models using config/intervention.yaml.
#
# Each empirical YAML sets save_path: ./results/<dataset>/<length>/<model>;
# intervention outputs are written under <save_path>/intervention/.
#
# RoPE report generation expects the corresponding forward stats bundle from
# empirical.sh at results/fineweb-edu/256/<model>/forward/forward_stats.npz.

INTERVENTION_CONFIG="config/intervention.yaml"

run_dir_from_config() {
  local rel="${1#config/empirical/*/}"
  echo "results/${rel%.yaml}"
}

run_intervention_common() {
  local eval_config="$1"
  local root="$2"
  local manifest="${root}/prompt_manifest.pt"
  local branch_stats="${root}/baseline_branch_stats.pt"

  if [[ ! -f "${manifest}" ]]; then
    uv run -m src.intervention.make_manifest \
      --config "${eval_config}" \
      --intervention-config "${INTERVENTION_CONFIG}"
  fi
  if [[ ! -f "${branch_stats}" ]]; then
    uv run -m src.intervention.shapley_baseline \
      --config "${eval_config}"
  fi
  uv run -m src.intervention.beta_gradient \
    --config "${eval_config}" \
    --intervention-config "${INTERVENTION_CONFIG}"
}

run_alibi_intervention() {
  local eval_config="$1"
  local rollout_config="$2"
  local run_dir
  run_dir="$(run_dir_from_config "${eval_config}")"
  local root="${run_dir}/intervention"
  run_intervention_common "${eval_config}" "${root}"
  if [[ -f "${root}/beta_results_metrics.json" ]]; then
    echo "Skipping existing ALiBi intervention report: ${root}/beta_results_metrics.json"
    return 0
  fi
  uv run -m src.intervention.beta_report \
    --root "${root}" \
    --baseline-rollout-config "${rollout_config}" \
    --intervention-config "${INTERVENTION_CONFIG}"
}

run_rope_intervention() {
  local eval_config="$1"
  local run_dir
  run_dir="$(run_dir_from_config "${eval_config}")"
  local root="${run_dir}/intervention"
  local kernel_npz="${run_dir}/forward/forward_stats.npz"
  run_intervention_common "${eval_config}" "${root}"
  if [[ -f "${root}/beta_results_metrics.json" ]]; then
    echo "Skipping existing RoPE intervention report: ${root}/beta_results_metrics.json"
    return 0
  fi
  uv run -m src.intervention.beta_report \
    --root "${root}" \
    --kernel-npz "${kernel_npz}" \
    --intervention-config "${INTERVENTION_CONFIG}"
}

# ALiBi models
run_alibi_intervention config/empirical/alibi/fineweb-edu/256/bloom-7b1.yaml config/rollout/alibi/256/bloom-7b1.yaml
run_alibi_intervention config/empirical/alibi/fineweb-edu/256/mpt-7b.yaml config/rollout/alibi/256/mpt-7b.yaml
run_alibi_intervention config/empirical/alibi/fineweb-edu/256/falcon-rw-7b.yaml config/rollout/alibi/256/falcon-rw-7b.yaml

# RoPE models
run_rope_intervention config/empirical/rope/fineweb-edu/256/qwen2.5-7b.yaml
run_rope_intervention config/empirical/rope/fineweb-edu/256/qwen3-8b-base.yaml
run_rope_intervention config/empirical/rope/fineweb-edu/256/smollm3-3b-base.yaml
