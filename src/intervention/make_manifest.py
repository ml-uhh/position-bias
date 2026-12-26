r"""
build the shared prompt manifest with fixed targets y(x).

For each prompt, records the unmodified (beta=1, no intervention) model's argmax next-token
target ``y(x) = argmax_v z_v(x)`` at the final position. This target is fixed once here and reused
unchanged by every beta condition in ``src.intervention.beta_gradient`` -- Q3's no-refit design
requires the *same* prompts and the *same* target IDs across beta=0.8/1.0/1.2.

Run, e.g.::

    CUDA_VISIBLE_DEVICES=0 uv run \
        -m src.intervention.make_manifest \
        --config config/empirical/alibi/fineweb-edu/256/mpt-7b.yaml

"""

from pathlib import Path
from typing import Annotated

import structlog
import torch
from torch import nn
import typer

from src.dataset_wrapper import load_prompts
from src.intervention.intervention import load_causal_model
from src.util.configs import DEFAULT_INTERVENTION_CONFIG_PATH, EvalConfig, InterventionConfig
from src.util.pydantic import load_config

logger = structlog.get_logger()


def main(
    config: Annotated[Path, typer.Option("--config", help="Path to an EvalConfig YAML.")],
    intervention_config: Annotated[
        Path,
        typer.Option("--intervention-config", help="Path to InterventionConfig YAML."),
    ] = DEFAULT_INTERVENTION_CONFIG_PATH,
    num_prompts: Annotated[
        int | None,
        typer.Option("--num-prompts", help="Override prompt count."),
    ] = None,
    seed: Annotated[
        int | None,
        typer.Option("--seed", help="Override random seed."),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            help="Override manifest path (defaults to <save_path>/intervention/prompt_manifest.pt).",
        ),
    ] = None,
) -> None:
    """
    Build the shared prompt manifest: tokenized prompts plus each one's fixed baseline target y(x).

    Args:
        config: Path to an EvalConfig YAML (only ``hf_model_config``/``dataset_config``/
            ``sequence_length``/``save_path`` are used).
        intervention_config: Path to an ``InterventionConfig`` YAML providing defaults.
        num_prompts: Optional override for the number of prompts to include.
        seed: Optional override for the random seed (recorded for reproducibility; prompt order
            itself comes from ``load_prompts``'s deterministic dataset iteration).
        output: Optional override for the manifest ``.pt`` path.

    """
    eval_config = load_config(config, EvalConfig)
    icfg = load_config(intervention_config, InterventionConfig)
    resolved_num_prompts = icfg.num_prompts if num_prompts is None else num_prompts
    if resolved_num_prompts < 1:
        raise ValueError("--num-prompts must be positive")
    resolved_seed = icfg.seed if seed is None else seed
    resolved_output = (
        output
        if output is not None
        else eval_config.save_path / "intervention" / "prompt_manifest.pt"
    )

    torch.manual_seed(resolved_seed)
    resolved_output.parent.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_causal_model(eval_config)
    prompts = load_prompts(eval_config, tokenizer, resolved_num_prompts)
    logger.info(f"Loaded {len(prompts)} prompts")

    embed = model.get_input_embeddings()
    assert isinstance(embed, nn.Embedding)
    device = embed.weight.device
    input_ids_list = []
    attention_mask_list = []
    target_ids_list = []
    prompt_ids = []

    with torch.no_grad():
        for idx, prompt in enumerate(prompts):
            input_ids = prompt["input_ids"].unsqueeze(0)  # type: ignore[union-attr]
            attention_mask = prompt["attention_mask"].unsqueeze(0)  # type: ignore[union-attr]
            prompt_ids.append(str(prompt.get("sample_id", f"prompt:{idx}")))

            logits = (
                model(
                    input_ids=input_ids.to(device),
                    attention_mask=attention_mask.to(device),
                    use_cache=False,
                )
                .logits[0, -1, :]
                .float()
            )
            target_ids_list.append(int(logits.argmax().item()))
            input_ids_list.append(input_ids[0].cpu())
            attention_mask_list.append(attention_mask[0].cpu())
            logger.info(f"Processed prompt {idx + 1}")

    manifest = {
        "input_ids": torch.stack(input_ids_list),
        "attention_mask": torch.stack(attention_mask_list),
        "target_ids": torch.tensor(target_ids_list, dtype=torch.long),
        "prompt_ids": prompt_ids,
        "seed": resolved_seed,
    }
    torch.save(manifest, resolved_output)
    logger.info("Wrote prompt manifest", path=str(resolved_output), num_prompts=len(prompts))


if __name__ == "__main__":
    typer.run(main)
