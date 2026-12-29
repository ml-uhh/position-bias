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

- `config/empirical/{alibi,rope}/{fineweb-edu,dclm-baseline,wikipedia}/256/<model>.yaml`: 30 `EvalConfig` files for the 256-token experiments (`1000` prompts), each setting `save_path: ./results/<dataset>/256/<model>` along with declarative `forward_config`, `attribution_config`, and (on FineWeb-Edu) `blankout_config` blocks.
- `config/empirical/{alibi,rope}/wikipedia/2048/<model>.yaml`: 10 `EvalConfig` files for the 2048-token Wikipedia context experiment, each setting `save_path: ./results/wikipedia/2048/<model>` with `forward_config` and `attribution_config`.
- `config/empirical/{alibi,rope}/fineweb-edu/256/intervention/<model>.yaml`: 6 `EvalConfig` files configuring the single-load 1024-prompt `intervention_config` GPU pass for the beta-scaling study.
- `config/empirical/rope/{fineweb-edu,dclm-baseline,wikipedia}/256/monotonicity/<model>.yaml`: 15 `EvalConfig` files configuring the 10000-prompt `rope_kernel_only` forward pass for Section 4 RoPE stochastic-monotonicity verification.
- `config/rollout/alibi/{256,2048}/<model>.yaml`: 10 dataset-agnostic `RolloutConfig` files specifying `kernel_config.kernel_type: alibi` with structural kernel parameters (`alibi_slopes`, `num_heads`, `num_layers`, `mask_config`, `content_config`).
- `config/rollout/rope/{256,2048}/<model>.yaml`: 10 dataset-agnostic `RolloutConfig` files specifying `kernel_config.kernel_type: empirical_transport` with depth, Hugging Face model ID, and transport kernel key.
- `config/intervention.yaml`: shared `InterventionConfig` parameters for the attention-branch beta-scaling interventions (`num_prompts`, `betas`, `bootstrap_samples`, `tail_fraction`, `seed`, `sweep`).
- `config/render.yaml`: `PaperRenderConfig` model inventory, dataset split lists, and intervention subset for rendering paper tables and figures.

The main comparison uses normalized one-dimensional Wasserstein distance with
ground metric `|i-j|/(n-1)`. The adaptive mixing coefficient is computed from
the residual and attention branches using the norm-Shapley formula. Gradient
and blank-out profiles are used only for evaluation, not for construction of
the rollout kernels or mixing schedules.

## Reproducibility Protocol Notes

### ALiBi rollout slope convention

All ten committed ALiBi rollout configurations under `config/rollout/alibi/{256,2048}/` evaluate the content-free kernel of Appendix F, Equation (16) at unit softmax temperature (`softmax_temperature: 1.0`) with uniform head weights and the uniform geometric slope schedule `m_h = 2^(-8h / H)` for `h = 1, ..., H`.
For power-of-two head counts (`bloom-7b1` and `mpt-7b` with `H = 32`, and `mpt-30b` with `H = 64`), `2^(-8h / H)` coincides identically with Hugging Face's power-of-two ALiBi slope construction.
During empirical GPU forward passes, Hugging Face's `modeling_bloom.build_alibi_tensor` constructs `bloom-176b` (`H = 112`) slopes from 64 base geometric powers at `H_base = 64` concatenated with 48 odd-index powers at `2 * H_base = 128`, and `FalconAttention` in `tiiuae/falcon-rw-7b` (`H = 64`, `d_head = 64`) multiplies combined `(Q K^T + alibi)` logits by `1 / sqrt(d_head) = 1 / 8`.
Using the uniform geometric schedule `m_h = 2^(-8h / H)` across all five ALiBi rollout configs applies one architecture-uniform theoretical prior in Section 6 and reproduces every reported rollout profile and Wasserstein distance in Tables 2–9 and Figures 1–2.

### Streaming prompt selection and character-length prefilter

Empirical stages stream documents in deterministic order with seed `42` and batch size `1` from the pinned Hugging Face dataset revisions in `config/empirical/`.
`DatasetWrapper` first applies a character-length prefilter `len(sample["text"]) >= sequence_length` on the raw `"text"` field.
Each retained document is tokenized with `padding=False`, `truncation=True`, and `max_length=sequence_length`, and prompts whose resulting `input_ids` length equals `sequence_length` (`256` or `2048` tokens) are yielded.
Applying both the character-length prefilter and the exact post-truncation token-length check reproduces the identical prompt stream across all stages.

## Running Experiments

### Full experiment suites

The three executable shell runners mirror the full paper matrix and skip
steps whose output files already exist:

```bash
# 1. All GPU model measurements: attribution, forward lambda/kernel stats, and raw blank-out
./empirical.sh

# 2. Pure-CPU rollouts, approximation ladders, monotonicity checks,
#    blank-out W1 evaluation, and figure/table rendering
./rollout.sh

# 3. Attention-branch beta-scaling interventions (6 models, beta in {0.8, 1.0, 1.2})
./intervention.sh
```

### Single-model and standalone commands

Run individual experiments directly via `uv run -m src.<module>`:

```bash
# Standalone theoretical rollout (CPU; uses default lambda=0.5 unless overridden in YAML)
uv run -m src.rollout.main standalone config/rollout/alibi/256/falcon-rw-7b.yaml --save-dir results/standalone/falcon-rw-7b

# Single-load empirical measurements (forward, attribution, and FineWeb-Edu blank-out) for one model and dataset (GPU)
uv run -m src.empirical.main config/empirical/alibi/fineweb-edu/256/falcon-rw-7b.yaml
uv run -m src.empirical.main config/empirical/rope/fineweb-edu/256/qwen2.5-7b.yaml

# Corpus rollout and approximation ladder (CPU; writes canonical metrics.csv and approximation_metrics.csv)
uv run -m src.rollout.main evaluate config/rollout/alibi/256/falcon-rw-7b.yaml results/fineweb-edu/256/falcon-rw-7b
uv run -m src.rollout.main evaluate config/rollout/rope/256/qwen2.5-7b.yaml results/fineweb-edu/256/qwen2.5-7b

# Stochastic monotonicity verification (10000-prompt RoPE kernel pass on GPU, followed by CPU evaluation)
uv run -m src.empirical.main config/empirical/rope/fineweb-edu/256/monotonicity/qwen2.5-7b.yaml
uv run -m src.rollout.main monotonicity \
  --profiles results/fineweb-edu/256/falcon-rw-7b/forward/forward_stats.npz \
  --output results/fineweb-edu/256/falcon-rw-7b/monotonicity/monotonicity.csv
uv run -m src.rollout.main monotonicity \
  --profiles results/fineweb-edu/256/qwen2.5-7b/monotonicity/forward/forward_stats.npz \
  --output results/fineweb-edu/256/qwen2.5-7b/monotonicity/monotonicity.csv

# Matched-prompt token blank-out W1 evaluation (CPU)
uv run -m src.blankout.evaluate results/fineweb-edu/256/qwen2.5-7b

# Attention-branch beta intervention GPU pass (single model load) and CPU report
uv run -m src.empirical.main config/empirical/alibi/fineweb-edu/256/intervention/mpt-7b.yaml
uv run -m src.intervention.beta_report \
  --root results/fineweb-edu/256/mpt-7b/intervention \
  --baseline-rollout-config config/rollout/alibi/256/mpt-7b.yaml

# Regenerate CSV tables and PDF figures (CPU)
uv run -m src.visualization.render --config config/render.yaml

# Regenerate representative README profile PNGs (CPU)
uv run -m scripts.render_readme_figures --config config/render.yaml
```

The attribution, forward-measurement, and blank-out stages write resumable
checkpoints and deterministic run metadata under `results/`. Re-running a
completed command preserves completed outputs and resumes incomplete runs.

GPU selection follows `CUDA_VISIBLE_DEVICES`. Models up to 8B run on one
modern GPU, the 30B and 32B models can use one high-memory GPU or automatic
multi-GPU placement, Qwen2.5-72B uses two high-memory GPUs, and BLOOM-176B uses
four high-memory GPUs.

## Experiment outputs

Each model, corpus, and sequence length uses `results/<dataset>/<length>/<model>/` with the following subdirectories:

- `attribution/`: `output_prob_input_grad_l2_mean.npy` (corpus-mean next-token probability gradient profile) and `run_meta.json`.
- `forward/`: `forward_stats.npz` (per-sample `relative_norm` and `norm_shapley` mixing weights, sufficient branch inner products, corpus-averaged ALiBi attention kernels on 256-token runs, and RoPE transport kernels and summaries) and `run_meta.json`.
- `rollout/`: `rollout_results.npz`, `metrics.csv`, `lambda_schedule.pdf`, `profile_comparison.pdf`, and `approximation_metrics.csv`.
- `blankout/`: `blankout_profiles.npz`, `metrics.csv`, and `run_meta.json`.
- `monotonicity/`: layerwise and aggregate monotonicity statistics (`monotonicity.csv` for ALiBi and RoPE, plus `forward/forward_stats.npz` and `forward/run_meta.json` from the 10000-prompt RoPE kernel-only pass).
- `intervention/`: `prompt_manifest.npz`, `baseline_branch_stats.npz`, `run_meta.json`, per-beta `beta_<beta>/beta_outputs.npz` and `beta_<beta>/run_meta.json`, and `beta_results_metrics.json`.

Every `.npy` and `.npz` output archive uses `allow_pickle=False`, and every empirical stage writes a validated `run_meta.json` provenance record.
Generated paper tables are written to `paper_outputs/tables/` (`models.csv`, `main_wasserstein_256.csv`, `wasserstein_256.csv`, `approximation_errors.csv`, `wasserstein_2048.csv`, `blankout.csv`, `intervention_deltas.csv`, `intervention_stability.csv`, `mixing_ablation.csv`, `licenses.csv`, and `monotonicity.csv`).
Generated PDF figures are written to `paper_outputs/figures/` (`figure_1_main_profiles.pdf`, `figure_2_alibi_profiles.pdf`, `figure_3_rope_profiles.pdf`, `figure_4_alibi_lambda.pdf`, `figure_5_rope_lambda.pdf`, `figure_6_wikipedia_2048_profiles.pdf`, and per-run strips under `profiles/<model>_<dataset>_256.pdf`).

## Tests

```bash
uv run pytest -q
uv run ruff check src/ tests/
uv run ty check src/ tests/
```

The test suite checks source-contribution kernels, rollout normalization,
blank-out evaluation, norm-Shapley calibration, attention-branch intervention
semantics, all 83 committed YAML configs, and shell runner syntax without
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
