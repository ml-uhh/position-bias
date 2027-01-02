"""Regenerate the representative ALiBi and RoPE profile PNGs embedded in README.md."""

from pathlib import Path
from typing import Annotated

import typer

from src.util.logging import LoggerWrapper
from src.util.pydantic import load_config
from src.visualization.render import (
    DEFAULT_README_FIGURES_DIR,
    DEFAULT_RENDER_CONFIG_PATH,
    DEFAULT_RESULTS,
    PaperRenderConfig,
    render_readme_figures,
)


def main(
    results_dir: Annotated[
        Path,
        typer.Option(
            "--results-dir", help="Root directory containing experiment outputs."
        ),
    ] = DEFAULT_RESULTS,
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir", help="Destination directory for README profile PNGs."
        ),
    ] = DEFAULT_README_FIGURES_DIR,
    config_path: Annotated[
        Path,
        typer.Option("--config", help="Path to PaperRenderConfig YAML."),
    ] = DEFAULT_RENDER_CONFIG_PATH,
) -> None:
    """
    Render the eight representative 256-token profile PNGs displayed in README.md.

    Args:
        results_dir: Root directory containing experiment outputs.
        output_dir: Destination directory for rendered README profile PNGs.
        config_path: Path to the `PaperRenderConfig` YAML file.

    """
    config = load_config(config_path, PaperRenderConfig)
    LoggerWrapper.initialize(config.logging_config, is_main_process=True)
    written = render_readme_figures(
        config=config,
        results_dir=results_dir,
        output_dir=output_dir,
    )
    LoggerWrapper.info(
        "Rendered README profile figures",
        count=len(written),
        output_dir=str(output_dir),
    )


if __name__ == "__main__":
    typer.run(main)
