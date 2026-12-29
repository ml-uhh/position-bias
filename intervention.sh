#!/usr/bin/env bash
set -euo pipefail

# Run beta-scaling attention-branch interventions on FineWeb-Edu (n=256)
# across the 6 intervention models using one model load per model.
#
# Each intervention YAML sets save_path: ./results/fineweb-edu/256/<model>;
# intervention outputs are written under <save_path>/intervention/.
#
# RoPE report generation requires the corresponding forward stats bundle from
# empirical.sh at results/fineweb-edu/256/<model>/forward/forward_stats.npz.

INTERVENTION_CONFIG="config/intervention.yaml"

run_dir_from_config() {
  local rel="${1#config/empirical/*/}"
  rel="${rel/\/intervention\//\/}"
  echo "results/${rel%.yaml}"
}

run_alibi_intervention() {
  local eval_config="$1"
  local rollout_config="$2"
  local run_dir
  run_dir="$(run_dir_from_config "${eval_config}")"
  local root="${run_dir}/intervention"
  uv run -m src.empirical.main "${eval_config}"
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
  if [[ ! -f "${kernel_npz}" ]]; then
    echo "Missing required RoPE forward transport stats: ${kernel_npz}" >&2
    exit 1
  fi
  uv run -m src.empirical.main "${eval_config}"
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
run_alibi_intervention config/empirical/alibi/fineweb-edu/256/intervention/bloom-7b1.yaml config/rollout/alibi/256/bloom-7b1.yaml
run_alibi_intervention config/empirical/alibi/fineweb-edu/256/intervention/mpt-7b.yaml config/rollout/alibi/256/mpt-7b.yaml
run_alibi_intervention config/empirical/alibi/fineweb-edu/256/intervention/falcon-rw-7b.yaml config/rollout/alibi/256/falcon-rw-7b.yaml

# RoPE models
run_rope_intervention config/empirical/rope/fineweb-edu/256/intervention/qwen2.5-7b.yaml
run_rope_intervention config/empirical/rope/fineweb-edu/256/intervention/qwen3-8b-base.yaml
run_rope_intervention config/empirical/rope/fineweb-edu/256/intervention/smollm3-3b-base.yaml
