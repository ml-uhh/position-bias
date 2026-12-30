"""Shared Matplotlib scientific style configuration."""

import importlib
import warnings

from matplotlib import MatplotlibDeprecationWarning
import matplotlib.pyplot as plt


def _register_scienceplots() -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=MatplotlibDeprecationWarning,
            module=r"^scienceplots(\.|$)",
        )
        importlib.import_module("scienceplots")


_register_scienceplots()


def apply_science_style() -> None:
    """Configure Matplotlib with the paper's sans-serif scientific stylesheet."""
    _register_scienceplots()
    plt.style.use(["science", "bright", "grid", "no-latex"])
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
            "mathtext.fontset": "dejavusans",
        },
    )
