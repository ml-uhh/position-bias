# A Structural Theory of Position Bias in Transformers

[![Paper](https://img.shields.io/badge/arXiv-2602.16837-b31b1b.svg)](https://arxiv.org/abs/2602.16837)
[![Project Page](https://img.shields.io/badge/Project%20Page-Demo-1b7f67.svg)](https://ml-uhh.github.io/position-bias/)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/release/python-3130/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

<p align="center">
  <a href="https://ml-uhh.github.io/position-bias/">
    <img src="docs/rollout-animation.gif" alt="Layer-by-layer rollout animation on Falcon-RW-7B" width="100%">
  </a>
  <br>
  <sub>
    <a href="https://ml-uhh.github.io/position-bias/">Layer-by-layer attention rollout</a>
    on Falcon-RW-7B (FineWeb-Edu, 256 tokens).
  </sub>
</p>

This repository reproduces the measurements, controlled rollouts, ablations,
tables, and figures reported in the accompanying paper. It covers five ALiBi
models and five RoPE models on FineWeb-Edu, DCLM-Baseline, and Wikipedia at
sequence length 256, together with the 2048-token, blank-out, approximation,
mixing-calibration, monotonicity, and intervention analyses.

## Overview

Transformer models systematically favor some input positions over others. This
position bias is closely connected to Lost-in-the-Middle behavior, where
information placed near the center of a long context is underused. We show how
such bias can originate in the causal Transformer architecture itself: causal
masking induces primacy, residual preservation induces recency, and positional
encoding shifts the transport kernels. Across depth, these competing effects
produce broad, often U-shaped influence profiles.

Causal attention alone drives rollout mass toward early tokens. A fixed
residual weight slows this concentration but does not recover the profiles of
pretrained Transformers. We instead use the layerwise transition

$$
R^{(t)}=(1-\lambda_t)I+\lambda_t A^{(t)},
$$

where the adaptive mixing schedule is measured from forward activations
without using the influence target. Across 30 model-dataset settings, this
residual-aware rollout reduces the mean Wasserstein distance to measured token
influence from 0.62 for attention-only rollout and 0.60 for fixed residual
mixing to 0.09.

The representative profiles below use 256-token FineWeb-Edu sequences.

### Representative ALiBi profile: Falcon-RW-7B

|                                           Attention-only                                           |                                           Fixed residual                                           |                                           Adaptive residual                                           |                                       Measured influence                                       |
| :------------------------------------------------------------------------------------------------: | :------------------------------------------------------------------------------------------------: | :---------------------------------------------------------------------------------------------------: | :--------------------------------------------------------------------------------------------: |
| <img src="figures/readme/alibi_attention_only.png" width="220" alt="ALiBi attention-only rollout"> | <img src="figures/readme/alibi_fixed_residual.png" width="220" alt="ALiBi fixed-residual rollout"> | <img src="figures/readme/alibi_adaptive.png" width="220" alt="ALiBi adaptive residual-aware rollout"> | <img src="figures/readme/alibi_measured.png" width="220" alt="Measured ALiBi token influence"> |

### Representative RoPE profile: Qwen3-8B-Base

|                                          Attention-only                                          |                                          Fixed residual                                          |                                          Adaptive residual                                          |                                      Measured influence                                      |
| :----------------------------------------------------------------------------------------------: | :----------------------------------------------------------------------------------------------: | :-------------------------------------------------------------------------------------------------: | :------------------------------------------------------------------------------------------: |
| <img src="figures/readme/rope_attention_only.png" width="220" alt="RoPE attention-only rollout"> | <img src="figures/readme/rope_fixed_residual.png" width="220" alt="RoPE fixed-residual rollout"> | <img src="figures/readme/rope_adaptive.png" width="220" alt="RoPE adaptive residual-aware rollout"> | <img src="figures/readme/rope_measured.png" width="220" alt="Measured RoPE token influence"> |

## Installation

The environment is managed with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

Model weights and datasets are read from the Hugging Face Hub using your
standard Hugging Face cache (or `HF_HOME` if exported). Set `HF_TOKEN` or run
`hf auth login` if access tokens are needed in your environment.

## Configuration

Every experiment uses static, Pydantic-validated YAML configs under `config/`
(organized symmetrically by model family, dataset, and sequence length):

- `config/empirical/{alibi,rope}/{fineweb-edu,dclm-baseline,wikipedia}/256/<model>.yaml`:
  30 `EvalConfig` files for the 256-token experiments (`1000` prompts).
- `config/empirical/{alibi,rope}/wikipedia/2048/<model>.yaml`:
  10 `EvalConfig` files for the 2048-token Wikipedia context experiment.
- `config/rollout/alibi/{256,2048}/<model>.yaml`: 10 ALiBi `ModelConfig` files
  containing each model's exact slopes and baseline custom schedules.
- `config/rollout/rope/{256,2048}/<model>.yaml`: 10 matching
  `RopeRolloutConfig` files specifying depth and default variant suite.

The main comparison uses normalized one-dimensional Wasserstein distance with
ground metric `|i-j|/(n-1)`. The adaptive mixing coefficient is computed from
the residual and attention branches using the norm-Shapley formula. Gradient
and blank-out profiles are used only for evaluation, not for construction of
the rollout kernels or mixing schedules.

## Running Experiments

### Full experiment suites

The three executable shell runners mirror the full paper matrix and skip
steps whose output files already exist:

```bash
# 1. All GPU model measurements: attribution, forward lambda/kernel stats, and raw blank-out
./empirical.sh

# 2. Pure-CPU rollouts, approximation ladders, diagnostic mixing ablations,
#    monotonicity checks, blank-out W1 evaluation, and figure/table rendering
./rollout.sh

# 3. Attention-branch beta-scaling interventions (6 models, beta in {0.8, 1.0, 1.2})
./intervention.sh
```

### Single-model and standalone commands

Run individual experiments directly via `uv run -m src.<module>`:

```bash
# Standalone theoretical rollout (CPU)
uv run -m src.rollout.main config/rollout/alibi/256/falcon-rw-7b.yaml

# Output-probability attribution for one model and dataset (GPU)
uv run -m src.attribution.main \
  config/empirical/rope/fineweb-edu/256/qwen2.5-7b.yaml \
  results/fineweb-edu/256/qwen2.5-7b/attribution \
  --seed 42 --checkpoint-every 25

# ALiBi forward branch measurement (GPU) and rollout evaluation (CPU)
uv run -m src.empirical.alibi \
  --eval-config config/empirical/alibi/fineweb-edu/256/falcon-rw-7b.yaml \
  --output-dir results/fineweb-edu/256/falcon-rw-7b/forward \
  --checkpoint-every 25 --seed 42
uv run -m src.rollout.alibi \
  --rollout-config config/rollout/alibi/256/falcon-rw-7b.yaml \
  --forward-stats results/fineweb-edu/256/falcon-rw-7b/forward/alibi_forward_stats.npz \
  --measured-profile results/fineweb-edu/256/falcon-rw-7b/attribution/output_prob_input_grad_l2_mean.npy \
  --output-dir results/fineweb-edu/256/falcon-rw-7b/rollout

# RoPE forward measurement (GPU; pass --include-diagnostic once to enable ablations)
uv run -m src.empirical.rope \
  --eval-config config/empirical/rope/fineweb-edu/256/qwen2.5-7b.yaml \
  --output-dir results/fineweb-edu/256/qwen2.5-7b/forward \
  --include-diagnostic --query-chunk-size 16 --checkpoint-every 25 --seed 42

# RoPE rollout, approximation ladder, and mixing-schedule ablation (CPU)
uv run -m src.rollout.rope \
  --rollout-config config/rollout/rope/256/qwen2.5-7b.yaml \
  --forward-stats results/fineweb-edu/256/qwen2.5-7b/forward/rope_forward_stats.npz \
  --measured-profile results/fineweb-edu/256/qwen2.5-7b/attribution/output_prob_input_grad_l2_mean.npy \
  --output-dir results/fineweb-edu/256/qwen2.5-7b/rollout
uv run -m src.rollout.approximations \
  results/fineweb-edu/256/qwen2.5-7b/rollout
uv run -m src.rollout.rope \
  --rollout-config config/rollout/rope/256/qwen2.5-7b.yaml \
  --forward-stats results/fineweb-edu/256/qwen2.5-7b/forward/rope_forward_stats.npz \
  --variant-set diagnostic \
  --measured-profile results/fineweb-edu/256/qwen2.5-7b/attribution/output_prob_input_grad_l2_mean.npy \
  --output-dir results/fineweb-edu/256/qwen2.5-7b/rollout_diagnostic

# Stochastic monotonicity verification (CPU; reuse forward stats or run --kernel-only with --num-batches 10000)
uv run -m src.rollout.monotonicity \
  --rollout-config config/rollout/alibi/256/falcon-rw-7b.yaml \
  --output results/fineweb-edu/256/falcon-rw-7b/monotonicity.csv
uv run -m src.rollout.monotonicity \
  --profiles results/fineweb-edu/256/qwen2.5-7b/forward/rope_forward_stats.npz \
  --kernel-key mean_forward_alti_attention \
  --output results/fineweb-edu/256/qwen2.5-7b/monotonicity/samples-1000/monotonicity.csv

# Matched-prompt token blank-out measurement (GPU) and W1 evaluation (CPU)
uv run -m src.blankout.main \
  --eval-config config/empirical/rope/fineweb-edu/256/qwen2.5-7b.yaml \
  --output-dir results/fineweb-edu/256/qwen2.5-7b/blankout \
  --num-samples 100 --checkpoint-every 25 --seed 42
uv run -m src.blankout.evaluate \
  --blankout-dir results/fineweb-edu/256/qwen2.5-7b/blankout \
  --rollout-profiles results/fineweb-edu/256/qwen2.5-7b/rollout/forward_source_profiles.npz

# Attention-branch beta intervention pipeline (repeat beta_gradient for 0.8, 1.0, 1.2)
uv run -m src.intervention.make_manifest \
  --config config/empirical/alibi/fineweb-edu/256/mpt-7b.yaml \
  --num-prompts 1024 --seed 42 --output results/intervention/mpt-7b/prompt_manifest.pt
uv run -m src.intervention.shapley_baseline \
  --config config/empirical/alibi/fineweb-edu/256/mpt-7b.yaml \
  --manifest results/intervention/mpt-7b/prompt_manifest.pt \
  --output results/intervention/mpt-7b/baseline_branch_stats.pt
uv run -m src.intervention.beta_gradient \
  --config config/empirical/alibi/fineweb-edu/256/mpt-7b.yaml \
  --manifest results/intervention/mpt-7b/prompt_manifest.pt \
  --beta 0.8 --output-dir results/intervention/mpt-7b/beta_0.8 --seed 42
uv run -m src.intervention.beta_report \
  --root results/intervention/mpt-7b \
  --baseline-rollout-config config/rollout/alibi/256/mpt-7b.yaml \
  --branch-stats results/intervention/mpt-7b/baseline_branch_stats.pt

# Regenerate CSV/LaTeX tables and PDF/PNG figures (CPU)
uv run -m src.visualization.render
```

The attribution, forward-measurement, and blank-out stages write resumable
checkpoints and deterministic run metadata under `results/`. Re-running a
completed command preserves completed outputs and resumes incomplete runs.

GPU selection follows `CUDA_VISIBLE_DEVICES`. Models up to 8B run on one
modern GPU, the 30B and 32B models can use one high-memory GPU or automatic
multi-GPU placement, Qwen2.5-72B uses two high-memory GPUs, and BLOOM-176B uses
four high-memory GPUs.

## Experiment outputs

Each model, corpus, and sequence length uses the directory
`results/<dataset>/<length>/<model>/` with the following subdirectories:

- `attribution/`: corpus-mean next-token probability gradient profile;
- `forward/`: per-sample mixing statistics (`alibi_forward_stats.npz`) or RoPE
  transport kernels, mixing statistics, and online per-sample rollout summaries
  (`rope_forward_stats.npz`);
- `rollout/`: attention-only, fixed-residual, and adaptive rollout profiles,
  norm-Shapley schedules, approximation statistics, and W1 metrics;
- `rollout_diagnostic/`: full mixing-schedule diagnostic ablation for RoPE;
- `blankout/`: blank-out and matched gradient profiles and metrics;
- `monotonicity.csv` (ALiBi) or `monotonicity/samples-<N>/monotonicity.csv`
  (RoPE): layerwise and aggregate monotonicity statistics.

Intervention results are stored in `results/intervention/<model>/`. Generated
paper assets are stored in `paper_outputs/tables/` and
`paper_outputs/figures/`.

## Tests

```bash
uv run pytest -q
uv run ruff check src/ tests/
uv run ty check src/ tests/
```

The test suite checks source-contribution kernels, rollout normalization,
blank-out evaluation, norm-Shapley calibration, attention-branch intervention
semantics, all 60 committed YAML configs, and shell runner syntax without
downloading model weights.

## Contributing

Install and run the pre-commit hooks before committing changes:

```bash
uv run pre-commit install
uv run pre-commit run --all-files
```

## Citation

```bibtex
@article{herasimchyk2026structural,
  title   = {A Structural Theory of Position Bias in Transformers},
  author  = {Herasimchyk, Hanna and Labryga, Robin and Prusina, Tomislav and Laue, Sören},
  journal = {arXiv preprint arXiv:2602.16837},
  year    = {2026}
}
```

## External assets

The code downloads the exact public model and dataset repositories listed in
`config/empirical/`. Their licenses and terms are available on the respective
Hugging Face repository pages. No model weights or dataset samples are bundled
with this repository.
