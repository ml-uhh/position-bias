"""Render static website preview PNGs and the rollout animation GIF from docs/data.js."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA_JS = ROOT / "docs" / "data.js"
OUT_ROLLOUT = ROOT / "docs" / "rollout-final.png"
OUT_OG = ROOT / "docs" / "og-card.png"
OUT_GIF = ROOT / "docs" / "rollout-animation.gif"

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

DPI = 200

# Site palette tokens from docs/style.css.
PAPER = "#f9f9f5"
FIELD = "#eaf1eb"
WHITE = "#ffffff"
INK = "#112f2b"
GREEN = "#006954"
SOFT = "#445f5b"
LINE = "#c8d6cf"
RULE = "#b9ccc2"
METER_BG = "#cfddd5"
GRID = "#b6c9bf"
BLUE = "#22618d"
OCHRE = "#985411"
MEASURED = "#182726"

LOG_K = 300.0
LOG_NORM = float(np.log1p(LOG_K))
LOG_TICKS = [0.0, 0.01, 0.1, 1.0]

PANEL_SPECS = [
    ("attention", "Attention only", "All weight on attention", "Baseline", BLUE, 1.0, [0.0, 0.5, 1.0]),
    ("fixed", "Fixed residual", "Equal weight on both branches", "Baseline", OCHRE, 1.0, [0.0, 0.5, 1.0]),
    ("adaptive", "Adaptive residual", "Balance measured at each layer", "Our approach", GREEN, 0.04, [0.0, 0.02, 0.04]),
    ("measured", "Measured influence", "From input gradients", "Pretrained model", MEASURED, 0.04, [0.0, 0.02, 0.04]),
]


def _load_font(
    path: str,
    family: str,
    *,
    weight: str = "normal",
    style: str = "normal",
) -> FontProperties:
    if Path(path).is_file():
        return FontProperties(fname=path)
    return FontProperties(family=family, weight=weight, style=style)


FONT_SANS_REG = _load_font("/usr/share/fonts/opentype/inter/Inter-Regular.otf", "sans-serif", weight="normal")
FONT_SANS_MED = _load_font("/usr/share/fonts/opentype/inter/Inter-Medium.otf", "sans-serif", weight="medium")
FONT_SANS_SEMI = _load_font("/usr/share/fonts/opentype/inter/Inter-SemiBold.otf", "sans-serif", weight="semibold")
FONT_SANS_BOLD = _load_font("/usr/share/fonts/opentype/inter/Inter-Bold.otf", "sans-serif", weight="bold")
FONT_SERIF_REG = _load_font("/usr/share/fonts/truetype/ebgaramond/EBGaramond12-Regular.ttf", "serif", weight="normal")
FONT_SERIF_ITAL = _load_font("/usr/share/fonts/truetype/ebgaramond/EBGaramond12-Italic.ttf", "serif", style="italic")


def pt(px: float) -> float:
    return px * 72.0 / DPI


def fp(base: FontProperties, px: float) -> FontProperties:
    copy = base.copy()
    copy.set_size(pt(px))
    return copy


def log_scale_values(values: np.ndarray | float) -> np.ndarray | float:
    """Map proportions in [0, 1] onto the shared log display axis."""
    return np.log1p(LOG_K * values) / LOG_NORM


def load_data() -> tuple[int, int, dict[str, np.ndarray], np.ndarray, dict[str, float]]:
    raw = DATA_JS.read_text(encoding="utf-8")
    payload = raw.split("=", 1)[1].strip().rstrip(";")
    data = json.loads(payload)
    frames = {
        "attention": np.asarray(data["frames"]["attention"], dtype=float),
        "fixed": np.asarray(data["frames"]["fixed"], dtype=float),
        "adaptive": np.asarray(data["frames"]["adaptive"], dtype=float),
    }
    measured = np.asarray(data["measured"], dtype=float)
    return data["n"], data["depth"], frames, measured, data["w1"]


def final_profiles(frames: dict[str, np.ndarray], measured: np.ndarray) -> dict[str, np.ndarray]:
    """Return the final-layer profiles dictionary for static renders."""
    return {
        "attention": frames["attention"][-1],
        "fixed": frames["fixed"][-1],
        "adaptive": frames["adaptive"][-1],
        "measured": measured,
    }


def fmt_pct(val: float) -> str:
    return f"{round(val * 100)}%"


def draw_hline(fig, fig_w, fig_h, x0, x1, y, color=RULE, lw_px=1.0, zorder=2, alpha=1.0):
    line = plt.Line2D(
        [x0 / fig_w, x1 / fig_w],
        [y / fig_h, y / fig_h],
        transform=fig.transFigure,
        color=color,
        linewidth=pt(lw_px),
        solid_capstyle="butt",
        zorder=zorder,
        alpha=alpha,
    )
    fig.add_artist(line)


def draw_vline(fig, fig_w, fig_h, x, y0, y1, color=RULE, lw_px=1.0, zorder=2, alpha=1.0):
    line = plt.Line2D(
        [x / fig_w, x / fig_w],
        [y0 / fig_h, y1 / fig_h],
        transform=fig.transFigure,
        color=color,
        linewidth=pt(lw_px),
        solid_capstyle="butt",
        zorder=zorder,
        alpha=alpha,
    )
    fig.add_artist(line)


def draw_legend(fig, fig_w, fig_h, x_start, y_center, font_px=15.0, item_gap=26.0, right_align=False):
    renderer = fig.canvas.get_renderer()
    swatch_w = 22.0
    swatch_gap = 8.0

    def measure_text(label):
        t = fig.text(0, 0, label, fontproperties=fp(FONT_SANS_MED, font_px), alpha=0.0)
        bb = t.get_window_extent(renderer=renderer)
        t.remove()
        return bb.width

    pred_w = swatch_w + swatch_gap + measure_text("Prediction")
    meas_w = swatch_w + swatch_gap + measure_text("Measured")
    total_w = pred_w + item_gap + meas_w
    x = x_start - total_w if right_align else x_start

    # Prediction swatch: three stacked solid lines in blue, ochre, and green.
    for dy, color in ((4.5, BLUE), (0.0, OCHRE), (-4.5, GREEN)):
        line = plt.Line2D(
            [(x + 1) / fig_w, (x + swatch_w - 1) / fig_w],
            [(y_center + dy) / fig_h, (y_center + dy) / fig_h],
            transform=fig.transFigure,
            color=color,
            linewidth=pt(2.3),
            solid_capstyle="round",
            zorder=5,
        )
        fig.add_artist(line)
    fig.text(
        (x + swatch_w + swatch_gap) / fig_w,
        y_center / fig_h,
        "Prediction",
        fontproperties=fp(FONT_SANS_MED, font_px),
        color=SOFT,
        va="center",
        ha="left",
    )

    x2 = x + pred_w + item_gap
    # Measured swatch: solid and dashed dark lines matching docs/app.js.
    solid_line = plt.Line2D(
        [(x2 + 1) / fig_w, (x2 + swatch_w - 1) / fig_w],
        [(y_center + 2.6) / fig_h, (y_center + 2.6) / fig_h],
        transform=fig.transFigure,
        color=MEASURED,
        linewidth=pt(2.3),
        solid_capstyle="round",
        zorder=5,
    )
    fig.add_artist(solid_line)
    dashed_line = plt.Line2D(
        [(x2 + 1) / fig_w, (x2 + swatch_w - 1) / fig_w],
        [(y_center - 2.6) / fig_h, (y_center - 2.6) / fig_h],
        transform=fig.transFigure,
        color=MEASURED,
        linewidth=pt(1.8),
        linestyle=(0, (2.6, 1.9)),
        solid_capstyle="butt",
        zorder=5,
    )
    fig.add_artist(dashed_line)
    fig.text(
        (x2 + swatch_w + swatch_gap) / fig_w,
        y_center / fig_h,
        "Measured",
        fontproperties=fp(FONT_SANS_MED, font_px),
        color=SOFT,
        va="center",
        ha="left",
    )


def draw_logo(fig, fig_w, fig_h, x_left, y_center, target_w=36.0, target_h=24.0):
    # Seven-bar U-valley geometry matching docs/index.html (viewBox 0 0 36 24).
    bars = [
        (1.3, 1.5, 3.4, 21.0, 1.00),
        (6.3, 9.5, 3.4, 13.0, 0.72),
        (11.3, 15.0, 3.4, 7.5, 0.46),
        (16.3, 17.0, 3.4, 5.5, 0.34),
        (21.3, 15.0, 3.4, 7.5, 0.46),
        (26.3, 9.5, 3.4, 13.0, 0.72),
        (31.3, 1.5, 3.4, 21.0, 1.00),
    ]
    ax = fig.add_axes(
        [
            x_left / fig_w,
            (y_center - target_h / 2.0) / fig_h,
            target_w / fig_w,
            target_h / fig_h,
        ]
    )
    ax.set_xlim(0, 36)
    ax.set_ylim(24, 0)
    ax.axis("off")
    for bx, by, bw, bh, alpha in bars:
        patch = FancyBboxPatch(
            (bx, by),
            bw,
            bh,
            boxstyle="round,pad=0,rounding_size=1.2",
            facecolor=GREEN,
            edgecolor="none",
            alpha=alpha,
        )
        ax.add_patch(patch)


def draw_panels(
    fig,
    fig_w,
    fig_h,
    n,
    profiles,
    w1,
    *,
    pad_x,
    gap,
    y_role,
    y_title,
    y_gloss,
    plot_bottom,
    plot_h,
    y_xlabel,
    y_metric_rule,
    y_metric,
    y_meter: float,
    meter_h: float,
    y_div_bottom,
    y_div_top,
    y_label_pad,
    role_px,
    title_px,
    gloss_px,
    tick_px,
    metric_label_px,
    metric_value_px,
    ref_value_px,
    line_px,
    dash_px,
    is_final: bool = True,
    log_scale: bool = False,
):
    inner_w = fig_w - 2 * pad_x
    panel_w = (inner_w - 3 * gap) / 4.0
    xs = np.arange(n, dtype=float)

    for idx, (key, title, gloss, role, color, limit, ticks) in enumerate(PANEL_SPECS):
        px0 = pad_x + idx * (panel_w + gap)
        px1 = px0 + panel_w
        is_ref = key == "measured"
        is_adaptive = key == "adaptive"
        panel_alpha = 0.55 if (is_ref and not is_final) else 1.0

        if idx == 3:
            draw_vline(fig, fig_w, fig_h, px0 - gap / 2.0, y_div_bottom, y_div_top, color=RULE, lw_px=1.0)

        fig.text(
            px0 / fig_w,
            y_role / fig_h,
            role,
            fontproperties=fp(FONT_SANS_SEMI if is_adaptive else FONT_SANS_REG, role_px),
            color=GREEN if is_adaptive else SOFT,
            va="baseline",
            ha="left",
            alpha=panel_alpha,
        )
        fig.text(
            px0 / fig_w,
            y_title / fig_h,
            title,
            fontproperties=fp(FONT_SANS_BOLD, title_px),
            color=color,
            va="baseline",
            ha="left",
            alpha=panel_alpha,
        )
        if gloss is not None and y_gloss is not None:
            fig.text(
                px0 / fig_w,
                y_gloss / fig_h,
                gloss,
                fontproperties=fp(FONT_SANS_REG, gloss_px),
                color=SOFT,
                va="baseline",
                ha="left",
                alpha=panel_alpha,
            )

        plot_x0 = px0 + y_label_pad
        plot_w = panel_w - y_label_pad
        plot_limit = 1.0 if log_scale else limit
        top_pad = plot_limit * 0.055
        panel_ticks = LOG_TICKS if log_scale else ticks
        ax = fig.add_axes([plot_x0 / fig_w, plot_bottom / fig_h, plot_w / fig_w, plot_h / fig_h])
        ax.set_facecolor("none")
        ax.set_xlim(0, n - 1)
        ax.set_ylim(0, plot_limit + top_pad)
        ax.axis("off")

        # Keep strokes unclipped so boundary peaks and the zero baseline render in full.
        for t in panel_ticks:
            t_y = float(log_scale_values(t)) if log_scale else t
            ax.plot(
                [0, n - 1],
                [t_y, t_y],
                color=GRID,
                linewidth=pt(0.95),
                solid_capstyle="butt",
                zorder=1,
                clip_on=False,
                alpha=panel_alpha,
            )
            ty = plot_bottom + plot_h * (t_y / (plot_limit + top_pad))
            fig.text(
                (plot_x0 - 7.0) / fig_w,
                ty / fig_h,
                fmt_pct(t),
                fontproperties=fp(FONT_SANS_REG, tick_px),
                color=SOFT,
                va="center",
                ha="right",
                alpha=panel_alpha,
            )

        ys = log_scale_values(profiles[key]) if log_scale else profiles[key]
        ax.plot(
            xs,
            ys,
            color=color,
            linewidth=pt(line_px),
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3,
            clip_on=False,
            alpha=panel_alpha,
        )
        if not is_ref and is_final:
            meas_ys = log_scale_values(profiles["measured"]) if log_scale else profiles["measured"]
            ax.plot(
                xs,
                meas_ys,
                color=MEASURED,
                linewidth=pt(dash_px),
                linestyle=(0, (3.2, 2.7)),
                solid_capstyle="butt",
                zorder=4,
                clip_on=False,
            )

        fig.text(plot_x0 / fig_w, y_xlabel / fig_h, "First", fontproperties=fp(FONT_SANS_REG, tick_px), color=SOFT, va="baseline", ha="left", alpha=panel_alpha)
        fig.text((plot_x0 + plot_w / 2.0) / fig_w, y_xlabel / fig_h, "Middle", fontproperties=fp(FONT_SANS_REG, tick_px), color=SOFT, va="baseline", ha="center", alpha=panel_alpha)
        fig.text((plot_x0 + plot_w) / fig_w, y_xlabel / fig_h, "Last", fontproperties=fp(FONT_SANS_REG, tick_px), color=SOFT, va="baseline", ha="right", alpha=panel_alpha)

        draw_hline(fig, fig_w, fig_h, px0, px1, y_metric_rule, color=RULE, lw_px=1.0, alpha=panel_alpha)
        if is_ref:
            fig.text(px0 / fig_w, y_metric / fig_h, "Final layer", fontproperties=fp(FONT_SANS_REG, metric_label_px), color=SOFT, va="center", ha="left", alpha=panel_alpha)
        else:
            metric_alpha = 1.0 if is_final else 0.55
            fig.text(px0 / fig_w, y_metric / fig_h, "Agreement with measured", fontproperties=fp(FONT_SANS_REG, metric_label_px), color=SOFT, va="center", ha="left", alpha=metric_alpha)
            agree = min(1.0, max(0.0, 1.0 - float(w1[key]))) if is_final else 0.0
            if is_final:
                fig.text(px1 / fig_w, y_metric / fig_h, f"{agree:.2f}", fontproperties=fp(FONT_SANS_BOLD, metric_value_px), color=color, va="center", ha="right")
            else:
                fig.text(px1 / fig_w, y_metric / fig_h, "—", fontproperties=fp(FONT_SANS_MED, metric_value_px), color=SOFT, va="center", ha="right", alpha=metric_alpha)
            ax_meter = fig.add_axes([px0 / fig_w, y_meter / fig_h, panel_w / fig_w, meter_h / fig_h])
            ax_meter.set_facecolor("none")
            ax_meter.set_xlim(0, panel_w)
            ax_meter.set_ylim(0, meter_h)
            ax_meter.axis("off")
            ax_meter.add_patch(
                FancyBboxPatch(
                    (0, 0),
                    panel_w,
                    meter_h,
                    boxstyle=f"round,pad=0,rounding_size={meter_h / 2.0}",
                    facecolor=METER_BG,
                    edgecolor="none",
                    alpha=metric_alpha,
                )
            )
            if is_final:
                fill_w = max(meter_h, panel_w * agree)
                ax_meter.add_patch(
                    FancyBboxPatch(
                        (0, 0),
                        fill_w,
                        meter_h,
                        boxstyle=f"round,pad=0,rounding_size={meter_h / 2.0}",
                        facecolor=color,
                        edgecolor="none",
                    )
                )


def save_optimized_png(fig, out_path: Path) -> tuple[tuple[int, int], int]:
    tmp = out_path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=DPI, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    im = Image.open(tmp).convert("RGB")
    im.save(out_path, format="PNG", optimize=True, compress_level=9)
    tmp.unlink()
    return im.size, out_path.stat().st_size


def build_rollout_figure(
    n: int,
    depth: int,
    layer: int,
    profiles: dict[str, np.ndarray],
    w1: dict[str, float],
    *,
    log_scale: bool = False,
    show_progress: bool = False,
    facecolor: str = FIELD,
):
    w, h = 1320.0, 520.0
    fig = plt.figure(figsize=(w / DPI, h / DPI), dpi=DPI, facecolor=facecolor)

    pad_x = 36.0
    is_final = layer == depth
    # Top figure header row.
    fig.text(pad_x / w, 483.0 / h, "Falcon-RW-7B · ALiBi", fontproperties=fp(FONT_SANS_BOLD, 21.0), color=INK, va="center", ha="left")
    fig.text(0.5, 483.0 / h, f"Layer {layer} / {depth}", fontproperties=fp(FONT_SANS_BOLD, 21.0), color=GREEN, va="center", ha="center")
    fig.text((w - pad_x) / w, 483.0 / h, f"FineWeb-Edu · {n} tokens", fontproperties=fp(FONT_SANS_REG, 16.5), color=SOFT, va="center", ha="right")
    draw_hline(fig, w, h, pad_x, w - pad_x, 456.0, color=RULE, lw_px=1.0)
    if show_progress and layer > 0:
        progress_end = pad_x + (w - 2 * pad_x) * (layer / depth)
        draw_hline(fig, w, h, pad_x, progress_end, 456.0, color=GREEN, lw_px=2.8, zorder=4)

    # Grouped legend matching docs/app.js.
    draw_legend(fig, w, h, pad_x, 429.0, font_px=15.0, item_gap=24.0)

    draw_panels(
        fig,
        w,
        h,
        n,
        profiles,
        w1,
        pad_x=pad_x,
        gap=28.0,
        y_role=386.0,
        y_title=359.0,
        y_gloss=334.0,
        plot_bottom=119.0,
        plot_h=190.0,
        y_xlabel=95.0,
        y_metric_rule=83.0,
        y_metric=64.0,
        y_meter=46.5,
        meter_h=5.0,
        y_div_bottom=41.0,
        y_div_top=400.0,
        y_label_pad=45.0,
        role_px=14.5,
        title_px=21.0,
        gloss_px=14.5,
        tick_px=13.5,
        metric_label_px=14.0,
        metric_value_px=20.0,
        ref_value_px=15.5,
        line_px=2.3,
        dash_px=1.45,
        is_final=is_final,
        log_scale=log_scale,
    )

    draw_hline(fig, w, h, pad_x, w - pad_x, 38.0, color=RULE, lw_px=1.0)
    scale_label = "Shared log scale (0–100%)" if log_scale else "Separate linear scales per panel"
    fig.text(pad_x / w, 20.0 / h, f"Influence by input position · {scale_label}", fontproperties=fp(FONT_SANS_REG, 14.0), color=SOFT, va="center", ha="left")
    fig.text((w - pad_x) / w, 20.0 / h, "Agreement ranges from 0 to 1 (exact match).", fontproperties=fp(FONT_SANS_REG, 14.0), color=SOFT, va="center", ha="right")
    return fig


def render_rollout_frame(
    n: int,
    depth: int,
    layer: int,
    profiles: dict[str, np.ndarray],
    w1: dict[str, float],
    *,
    log_scale: bool = False,
    show_progress: bool = False,
    facecolor: str = FIELD,
) -> Image.Image:
    """Render one rollout layer frame directly to an RGB Pillow image."""
    fig = build_rollout_figure(
        n,
        depth,
        layer,
        profiles,
        w1,
        log_scale=log_scale,
        show_progress=show_progress,
        facecolor=facecolor,
    )
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    img = Image.fromarray(rgba[..., :3].copy(), mode="RGB")
    plt.close(fig)
    assert img.size == (1320, 520), f"Expected (1320, 520) frame, got {img.size}"
    return img


def render_rollout_final(n: int, depth: int, profiles: dict[str, np.ndarray], w1: dict[str, float]) -> tuple[tuple[int, int], int]:
    fig = build_rollout_figure(n, depth, depth, profiles, w1, log_scale=False, show_progress=False)
    return save_optimized_png(fig, OUT_ROLLOUT)


def render_rollout_gif(
    n: int,
    depth: int,
    frames: dict[str, np.ndarray],
    measured: np.ndarray,
    w1: dict[str, float],
) -> tuple[tuple[int, int], int, int]:
    """Render the shared-log rollout animation GIF across all layers."""
    rgb_frames: list[Image.Image] = []
    for layer in range(depth + 1):
        profiles = {
            "attention": frames["attention"][layer],
            "fixed": frames["fixed"][layer],
            "adaptive": frames["adaptive"][layer],
            "measured": measured,
        }
        rgb_frames.append(
            render_rollout_frame(
                n,
                depth,
                layer,
                profiles,
                w1,
                log_scale=True,
                show_progress=True,
                facecolor=WHITE,
            )
        )

    sample_indices = sorted({0, depth // 6, depth // 2, depth})
    # Build one shared global palette so static regions stay identical across frames.
    palette_sample = Image.fromarray(np.vstack([np.asarray(rgb_frames[i]) for i in sample_indices]), mode="RGB")
    palette = palette_sample.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    pal_rgb = np.asarray(palette.getpalette()[: 128 * 3], dtype=np.uint8).reshape(-1, 3)
    white_idx = int(np.argmin(np.sum((pal_rgb.astype(np.int32) - 255) ** 2, axis=1)))
    if tuple(int(c) for c in pal_rgb[white_idx]) != (255, 255, 255):
        raw_pal = list(palette.getpalette())
        raw_pal[white_idx * 3 : white_idx * 3 + 3] = [255, 255, 255]
        palette.putpalette(raw_pal)
    quantized: list[Image.Image] = []
    for frame in rgb_frames:
        q = frame.quantize(palette=palette, dither=Image.Dither.NONE)
        # Pillow's 5-bit palette lookup can snap pure white to a near-white neighbor.
        is_white = np.all(np.asarray(frame) == 255, axis=-1)
        if np.any(is_white):
            idx_arr = np.asarray(q).copy()
            idx_arr[is_white] = white_idx
            q = Image.fromarray(idx_arr, mode="P")
            q.putpalette(palette.getpalette())
        quantized.append(q)

    durations = [800] + [180] * (depth - 1) + [3000]
    quantized[0].save(
        OUT_GIF,
        format="GIF",
        save_all=True,
        append_images=quantized[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return quantized[0].size, len(quantized), OUT_GIF.stat().st_size


def render_og_card(n: int, depth: int, profiles: dict[str, np.ndarray], w1: dict[str, float]) -> tuple[tuple[int, int], int]:
    w, h = 1200.0, 630.0
    fig = plt.figure(figsize=(w / DPI, h / DPI), dpi=DPI, facecolor=FIELD)

    # Top editorial header band.
    split_y = 408.0
    header_bg = Rectangle((0, split_y / h), 1.0, (h - split_y) / h, transform=fig.transFigure, facecolor=PAPER, edgecolor="none", zorder=0)
    fig.add_artist(header_bg)
    top_bar = Rectangle((0, (h - 7.0) / h), 1.0, 7.0 / h, transform=fig.transFigure, facecolor=GREEN, edgecolor="none", zorder=1)
    fig.add_artist(top_bar)
    draw_hline(fig, w, h, 0, w, split_y, color=LINE, lw_px=1.2, zorder=2)

    pad_x = 50.0

    # Masthead row: 7-bar U-valley logo + venue on left, site URL on right.
    draw_logo(fig, w, h, pad_x, 576.0, target_w=38.0, target_h=25.0)
    fig.text((pad_x + 50.0) / w, 576.0 / h, "ICLR 2027", fontproperties=fp(FONT_SANS_BOLD, 19.5), color=INK, va="center", ha="left")
    fig.text((w - pad_x) / w, 576.0 / h, "ml-uhh.github.io/position-bias", fontproperties=fp(FONT_SANS_MED, 15.5), color=SOFT, va="center", ha="right")

    # Mixed upright + italic serif headline joined via measured pixel extents.
    renderer = fig.canvas.get_renderer()
    title_px = 52.0
    spans = [
        ("A structural theory of ", FONT_SERIF_REG, INK),
        ("position bias", FONT_SERIF_ITAL, GREEN),
        (" in Transformers", FONT_SERIF_REG, INK),
    ]
    x_cur = pad_x
    y_head = 496.0
    for text, font_base, color in spans:
        artist = fig.text(
            x_cur / w,
            y_head / h,
            text,
            fontproperties=fp(font_base, title_px),
            color=color,
            va="baseline",
            ha="left",
        )
        bb = artist.get_window_extent(renderer=renderer)
        x_cur += bb.width

    fig.text(
        pad_x / w,
        444.0 / h,
        "Hanna Herasimchyk, Robin Labryga, Tomislav Prusina & Sören Laue  ·  University of Hamburg",
        fontproperties=fp(FONT_SANS_REG, 17.5),
        color=SOFT,
        va="baseline",
        ha="left",
    )

    # Bottom chart stage metadata + legend row.
    fig.text(pad_x / w, 371.0 / h, "Falcon-RW-7B · ALiBi", fontproperties=fp(FONT_SANS_BOLD, 16.5), color=INK, va="center", ha="left")
    renderer = fig.canvas.get_renderer()
    meta_probe = fig.text(pad_x / w, 371.0 / h, "Falcon-RW-7B · ALiBi", fontproperties=fp(FONT_SANS_BOLD, 16.5), alpha=0.0, va="center", ha="left")
    meta_w = meta_probe.get_window_extent(renderer=renderer).width
    meta_probe.remove()
    fig.text(
        (pad_x + meta_w + 5.0) / w,
        371.0 / h,
        f" · FineWeb-Edu · {n} tokens · Layer {depth} / {depth}",
        fontproperties=fp(FONT_SANS_REG, 15.0),
        color=SOFT,
        va="center",
        ha="left",
    )
    draw_legend(fig, w, h, w - pad_x, 371.0, font_px=14.0, item_gap=20.0, right_align=True)
    draw_hline(fig, w, h, pad_x, w - pad_x, 346.0, color=RULE, lw_px=1.0)

    draw_panels(
        fig,
        w,
        h,
        n,
        profiles,
        w1,
        pad_x=pad_x,
        gap=26.0,
        y_role=316.0,
        y_title=291.0,
        y_gloss=None,
        plot_bottom=116.0,
        plot_h=153.0,
        y_xlabel=94.0,
        y_metric_rule=82.0,
        y_metric=64.0,
        y_meter=46.5,
        meter_h=4.5,
        y_div_bottom=43.0,
        y_div_top=331.0,
        y_label_pad=41.0,
        role_px=13.5,
        title_px=18.5,
        gloss_px=13.0,
        tick_px=12.5,
        metric_label_px=13.0,
        metric_value_px=18.5,
        ref_value_px=14.5,
        line_px=2.2,
        dash_px=1.4,
    )

    draw_hline(fig, w, h, pad_x, w - pad_x, 38.0, color=RULE, lw_px=1.0)
    fig.text(pad_x / w, 20.0 / h, "Influence by input position · Separate linear scales per panel", fontproperties=fp(FONT_SANS_REG, 13.0), color=SOFT, va="center", ha="left")
    fig.text((w - pad_x) / w, 20.0 / h, "Agreement ranges from 0 to 1 (exact match).", fontproperties=fp(FONT_SANS_REG, 13.0), color=SOFT, va="center", ha="right")

    return save_optimized_png(fig, OUT_OG)


def main() -> None:
    n, depth, frames, measured, w1 = load_data()
    profiles = final_profiles(frames, measured)
    rollout_size, rollout_bytes = render_rollout_final(n, depth, profiles, w1)
    og_size, og_bytes = render_og_card(n, depth, profiles, w1)
    gif_size, gif_frames, gif_bytes = render_rollout_gif(n, depth, frames, measured, w1)
    print(f"rollout-final.png:     {rollout_size}, {rollout_bytes:,} bytes ({rollout_bytes / 1024:.1f} KB)")
    print(f"og-card.png:           {og_size}, {og_bytes:,} bytes ({og_bytes / 1024:.1f} KB)")
    print(f"rollout-animation.gif: {gif_size}, {gif_frames} frames, {gif_bytes:,} bytes ({gif_bytes / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
