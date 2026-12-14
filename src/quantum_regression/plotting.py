"""Publication-quality plotting in a distinct *blueprint* style.

Matplotlib is an **optional** dependency (``pip install
quantum-regression[plots]``); importing this module never requires it,
and every plot function raises a clear :class:`ImportError` with the
install hint if it is missing.  The core package stays dependency-free.

Style
-----
The house style is a drafting-blueprint look, chosen to be instantly
recognisable and unlike the default matplotlib / seaborn themes:
deep blueprint-navy ground (``#0B1E3A``), chalk-white ink, an amber
accent (``#F2C14E``) reserved for the headline series, teal
(``#4FD8C4``) for secondary series, coral (``#FF7A66``) for negative /
warning values, fine blueprint gridlines (major + minor), left-aligned
titles, frameless legends and value annotations on bars.  A
``theme="light"`` variant keeps the same geometry and accent logic on
white for print venues that forbid dark figures.

Every function accepts an optional ``ax`` (compose your own figure) and
an optional ``path``; when ``path`` is given the figure is written as
**both PNG (300 dpi) and SVG** (vector, editable text) next to each
other -- ``path="figs/r2"`` and ``path="figs/r2.png"`` both produce
``figs/r2.png`` + ``figs/r2.svg`` -- and the returned figure is left
open for further inspection.  Use :func:`save_figure` directly for
custom format / dpi choices.
"""
from __future__ import annotations

import contextlib
import importlib.util
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

if TYPE_CHECKING:  # pragma: no cover - typing only, matplotlib optional
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = [
    "BLUEPRINT", "LIGHT", "has_matplotlib", "blueprint_style",
    "save_figure", "plot_model_r2", "plot_noise_sweep",
    "plot_barren_plateau", "plot_parity", "plot_loss_history",
    "plot_kernel_matrix", "plot_kernel_alignment", "plot_shot_noise",
    "plot_noise_channels", "plot_entanglement_profiles",
    "plot_benchmark_dashboard",
]

#: Blueprint (dark) palette.
BLUEPRINT: dict[str, str] = {
    "background": "#0B1E3A",   # blueprint navy
    "panel": "#10294D",        # slightly lifted panel navy
    "ink": "#F4F7FC",          # chalk white
    "muted": "#9DB4D4",        # faded chalk / annotations
    "grid": "#33507E",         # blueprint rule lines
    "accent": "#F2C14E",       # amber: headline series
    "secondary": "#4FD8C4",    # teal: secondary series
    "tertiary": "#7AA7FF",     # drafting blue
    "negative": "#FF7A66",     # coral: negative / warning values
    "violet": "#C792EA",
}

#: Light (print) variant: same accents, white ground, navy ink.
LIGHT: dict[str, str] = {
    "background": "#FFFFFF",
    "panel": "#FFFFFF",
    "ink": "#10294D",
    "muted": "#5A6E8C",
    "grid": "#C9D6EA",
    "accent": "#C98A12",
    "secondary": "#0E8C7A",
    "tertiary": "#2F62C4",
    "negative": "#D6452F",
    "violet": "#7B4FA6",
}

_SERIES_KEYS = ("accent", "secondary", "tertiary", "violet", "negative",
                "muted")
_INSTALL_HINT = ("matplotlib is required for plotting but is not "
                 "installed; install the optional extra with "
                 "`pip install quantum-regression[plots]` "
                 "(the core package remains dependency-free)")


def has_matplotlib() -> bool:
    """True if matplotlib is installed (findable) in this environment."""
    return importlib.util.find_spec("matplotlib") is not None


def _require_matplotlib() -> Any:
    """Import matplotlib (Agg-safe) or raise with the install hint.

    Only a failure to import matplotlib itself is reported as
    "not installed"; if matplotlib is present but one of *its*
    dependencies is broken, the original error propagates so the real
    cause is not masked by a misleading install hint.
    """
    try:
        import matplotlib
    except ImportError as exc:
        if exc.name is None or exc.name.split(".")[0] == "matplotlib":
            raise ImportError(_INSTALL_HINT) from exc
        raise
    # Headless-safe default; never override an explicit user backend.
    if matplotlib.get_backend().lower() in ("", "agg"):
        matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    return plt


def _palette(theme: str) -> dict[str, str]:
    if theme == "blueprint":
        return BLUEPRINT
    if theme == "light":
        return LIGHT
    raise ValueError("theme must be 'blueprint' or 'light'")


@contextlib.contextmanager
def blueprint_style(theme: str = "blueprint") -> Iterator[dict[str, str]]:
    """Context manager applying the blueprint rcParams; yields palette.

    Use it to style hand-built matplotlib figures consistently::

        with blueprint_style() as pal:
            fig, ax = plt.subplots()
            ax.plot(x, y, color=pal["accent"])
    """
    plt = _require_matplotlib()
    import matplotlib as mpl

    pal = _palette(theme)
    rc = {
        "figure.facecolor": pal["background"],
        "figure.edgecolor": pal["background"],
        "axes.facecolor": pal["panel"],
        "axes.edgecolor": pal["grid"],
        "axes.labelcolor": pal["ink"],
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": pal["grid"],
        "grid.linewidth": 0.55,
        "grid.alpha": 0.75,
        "xtick.color": pal["muted"],
        "ytick.color": pal["muted"],
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "text.color": pal["ink"],
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "legend.labelcolor": pal["ink"],
        "font.family": "DejaVu Sans",
        "mathtext.default": "regular",
        "savefig.facecolor": pal["background"],
        "svg.fonttype": "none",   # editable text in the SVG
        "figure.dpi": 150,
    }
    with mpl.rc_context(rc):
        yield pal


def save_figure(fig: "Figure", path: str | Path, *,
                formats: Sequence[str] = ("png", "svg"),
                dpi: int = 300) -> dict[str, Path]:
    """Save ``fig`` as PNG **and** SVG (default) next to each other.

    ``path`` may carry any suffix (it is replaced per format) or none.
    Parent directories are created.  Returns ``{format: Path}``.
    PNG is written at ``dpi`` (300 = publication raster); SVG is the
    vector master with editable text.
    """
    _require_matplotlib()
    if not formats:
        raise ValueError("formats must be non-empty")
    stem = Path(path)
    if stem.suffix:
        stem = stem.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for fmt in formats:
        fmt = fmt.lower().lstrip(".")
        if fmt not in ("png", "svg", "pdf"):
            raise ValueError(f"unsupported format {fmt!r}; use png/svg/pdf")
        target = stem.with_suffix(f".{fmt}")
        fig.savefig(target, format=fmt, dpi=dpi,
                    bbox_inches="tight", pad_inches=0.12)
        written[fmt] = target
    return written


# --------------------------------------------------------------------------
# Internal helpers
# --------------------------------------------------------------------------

def _new_axes(ax: "Axes | None", theme: str,
              figsize: tuple[float, float]) -> tuple["Figure", "Axes", dict[str, str]]:
    plt = _require_matplotlib()
    pal = _palette(theme)
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    fig.patch.set_facecolor(pal["background"])
    _style_ax(ax, pal)
    return fig, ax, pal


def _style_ax(ax: "Axes", pal: dict[str, str]) -> None:
    ax.set_facecolor(pal["panel"])
    for spine in ax.spines.values():
        spine.set_color(pal["grid"])
        spine.set_linewidth(0.9)
    ax.tick_params(colors=pal["muted"], labelsize=9.5)
    ax.xaxis.label.set_color(pal["ink"])
    ax.yaxis.label.set_color(pal["ink"])
    ax.title.set_color(pal["ink"])
    ax.grid(True, which="major", color=pal["grid"], linewidth=0.55,
            alpha=0.75)
    ax.grid(True, which="minor", color=pal["grid"], linewidth=0.3,
            alpha=0.35)
    ax.set_axisbelow(True)


def _title(ax: "Axes", text: str, pal: dict[str, str]) -> None:
    ax.set_title(text, loc="left", color=pal["ink"], fontsize=12,
                 fontweight="bold", pad=10)


def _finish(fig: "Figure", path: str | Path | None) -> "Figure":
    fig.tight_layout()
    if path is not None:
        save_figure(fig, path)
    return fig


def _series_color(pal: dict[str, str], index: int) -> str:
    return pal[_SERIES_KEYS[index % len(_SERIES_KEYS)]]


def _check_finite(values: Sequence[float], name: str) -> list[float]:
    out = [float(v) for v in values]
    if not out:
        raise ValueError(f"{name} must be non-empty")
    if any(not math.isfinite(v) for v in out):
        raise ValueError(f"{name} must contain only finite values")
    return out


# --------------------------------------------------------------------------
# Benchmark charts
# --------------------------------------------------------------------------

def plot_model_r2(results: Mapping[str, Any], *,
                  path: str | Path | None = None,
                  ax: "Axes | None" = None,
                  theme: str = "blueprint",
                  title: str | None = None) -> "Figure":
    """Horizontal bar chart of test R² by model, best at the top.

    ``results`` is either a pipeline result dict (with ``"models"``)
    or a plain ``{model: {"r2": ...}}`` / ``{model: r2}`` mapping.
    The best model is amber, negative R² is coral, the rest teal;
    every bar is value-annotated.
    """
    models = results.get("models", results) if isinstance(results, Mapping) else results
    if not isinstance(models, Mapping) or not models:
        raise ValueError("results must contain a non-empty models mapping")
    items: list[tuple[str, float]] = []
    for name, value in models.items():
        r2 = value["r2"] if isinstance(value, Mapping) else value
        items.append((str(name), float(r2)))
    items.sort(key=lambda kv: kv[1])          # ascending; best on top
    with blueprint_style(theme):
        fig, ax, pal = _new_axes(ax, theme, (7.2, 0.62 * len(items) + 1.6))
        best = max(v for _, v in items)
        colors = [pal["negative"] if v < 0 else
                  pal["accent"] if v == best else pal["secondary"]
                  for _, v in items]
        bars = ax.barh([n for n, _ in items], [v for _, v in items],
                       color=colors, height=0.58, edgecolor="none")
        ax.axvline(0.0, color=pal["ink"], linewidth=0.9)
        span = max(1.0, best) - min(0.0, min(v for _, v in items))
        for bar, (_, v) in zip(bars, items):
            offset = 0.015 * span
            ax.text(v + offset if v >= 0 else v - offset,
                    bar.get_y() + bar.get_height() / 2,
                    f"{v:.3f}", va="center",
                    ha="left" if v >= 0 else "right",
                    color=pal["ink"], fontsize=9.5)
        # Room for the value annotations (negative labels sit left of
        # their bars and would otherwise collide with the model names).
        lo = min(0.0, min(v for _, v in items))
        hi = max(0.0, best)
        ax.set_xlim(lo - (0.24 * span if lo < 0 else 0.02 * span),
                    hi + 0.16 * span)
        ax.set_xlabel("test R²  (higher is better)")
        dataset = results.get("dataset") if isinstance(results, Mapping) else None
        _title(ax, title or (f"R² by model — {dataset}" if dataset
                             else "R² by model"), pal)
        return _finish(fig, path)


def plot_noise_sweep(rows: Sequence[Mapping[str, float]], *,
                     path: str | Path | None = None,
                     ax: "Axes | None" = None,
                     theme: str = "blueprint",
                     title: str | None = None,
                     label: str = "VQR") -> "Figure":
    """RMSE vs depolarizing-noise strength (pipeline ``noise_sweep``)."""
    if not rows:
        raise ValueError("rows must be non-empty")
    p = _check_finite([r["noise_p"] for r in rows], "noise_p")
    rmse = _check_finite([r["rmse"] for r in rows], "rmse")
    with blueprint_style(theme):
        fig, ax, pal = _new_axes(ax, theme, (6.4, 4.0))
        ax.plot(p, rmse, "o-", color=pal["accent"], linewidth=2.0,
                markersize=6, markerfacecolor=pal["background"],
                markeredgewidth=1.6, label=label)
        for x, y in zip(p, rmse):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                        xytext=(0, 8), ha="center", color=pal["muted"],
                        fontsize=8.5)
        ax.set_xlabel("depolarizing noise strength p")
        ax.set_ylabel("test RMSE")
        _title(ax, title or "Trained VQR under depolarizing noise", pal)
        ax.legend()
        return _finish(fig, path)


def plot_barren_plateau(rows: Sequence[Mapping[str, float]], *,
                        path: str | Path | None = None,
                        ax: "Axes | None" = None,
                        theme: str = "blueprint",
                        title: str | None = None) -> "Figure":
    """Gradient variance vs qubit count (log scale), one line per depth."""
    if not rows:
        raise ValueError("rows must be non-empty")
    depths = sorted({int(r["layers"]) for r in rows})
    with blueprint_style(theme):
        fig, ax, pal = _new_axes(ax, theme, (6.8, 4.2))
        markers = ("o", "s", "^", "D")
        for i, layers in enumerate(depths):
            sel = sorted((r for r in rows if int(r["layers"]) == layers),
                         key=lambda r: r["n_qubits"])
            ax.semilogy([r["n_qubits"] for r in sel],
                        [r["grad_variance"] for r in sel],
                        marker=markers[i % len(markers)], linestyle="-" if i == 0 else "--",
                        color=_series_color(pal, i), linewidth=2.0,
                        markersize=6, markerfacecolor=pal["background"],
                        markeredgewidth=1.6,
                        label=f"{layers} layer{'s' if layers != 1 else ''}")
        ax.set_xlabel("qubits")
        ax.set_ylabel(r"Var[$\partial\langle Z\rangle/\partial\theta_0$]  (log scale)")
        _title(ax, title or "Barren plateau: gradient variance vs qubits", pal)
        ax.legend()
        return _finish(fig, path)


def plot_parity(y_true: Sequence[float],
                predictions: Mapping[str, Sequence[float]] | Sequence[float],
                *, path: str | Path | None = None,
                ax: "Axes | None" = None,
                theme: str = "blueprint",
                title: str | None = None) -> "Figure":
    """Predicted-vs-actual parity plot with the ``y = x`` diagonal.

    ``predictions`` is one prediction sequence or a
    ``{model: predictions}`` mapping overlaid in distinct colours.
    """
    y = _check_finite(y_true, "y_true")
    series: dict[str, list[float]] = (
        {str(k): _check_finite(v, f"predictions[{k!r}]")
         for k, v in predictions.items()}
        if isinstance(predictions, Mapping)
        else {"prediction": _check_finite(predictions, "predictions")})
    for name, pred in series.items():
        if len(pred) != len(y):
            raise ValueError(f"predictions[{name!r}] length != len(y_true)")
    with blueprint_style(theme):
        fig, ax, pal = _new_axes(ax, theme, (5.6, 5.2))
        lo = min(min(y), *(min(p) for p in series.values()))
        hi = max(max(y), *(max(p) for p in series.values()))
        pad = 0.06 * (hi - lo or 1.0)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad],
                color=pal["muted"], linewidth=1.1, linestyle="--",
                label="y = x")
        for i, (name, pred) in enumerate(series.items()):
            ax.scatter(y, pred, s=26, color=_series_color(pal, i),
                       alpha=0.85, edgecolors="none", label=name)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("actual y")
        ax.set_ylabel("predicted ŷ")
        _title(ax, title or "Parity plot (test set)", pal)
        ax.legend()
        return _finish(fig, path)


def plot_loss_history(histories: Mapping[str, Sequence[float]] | Sequence[float],
                      *, path: str | Path | None = None,
                      ax: "Axes | None" = None,
                      theme: str = "blueprint",
                      title: str | None = None,
                      logy: bool = False) -> "Figure":
    """Training-loss curves (e.g. Adam vs SPSA, or VQR restarts)."""
    series: dict[str, list[float]] = (
        {str(k): _check_finite(v, f"histories[{k!r}]")
         for k, v in histories.items()}
        if isinstance(histories, Mapping)
        else {"loss": _check_finite(histories, "histories")})
    with blueprint_style(theme):
        fig, ax, pal = _new_axes(ax, theme, (6.8, 4.2))
        for i, (name, hist) in enumerate(series.items()):
            plot = ax.semilogy if logy else ax.plot
            plot(range(1, len(hist) + 1), hist,
                 color=_series_color(pal, i), linewidth=1.9, label=name)
        ax.set_xlabel("epoch / iteration")
        ax.set_ylabel("training MSE" + ("  (log scale)" if logy else ""))
        _title(ax, title or "Training loss", pal)
        if len(series) > 1:
            ax.legend()
        return _finish(fig, path)


# --------------------------------------------------------------------------
# Advanced-diagnostic charts
# --------------------------------------------------------------------------

def plot_kernel_matrix(K: Sequence[Sequence[float]], *,
                       path: str | Path | None = None,
                       ax: "Axes | None" = None,
                       theme: str = "blueprint",
                       title: str | None = None) -> "Figure":
    """Kernel Gram matrix heatmap in the blueprint colour ramp.

    The ramp runs panel-navy -> teal -> amber, so high-similarity
    blocks glow amber against the blueprint ground.  A colour bar and
    equal aspect are included; tick labels are suppressed for large
    matrices (they carry no information at that scale).
    """
    n = len(K)
    if n == 0 or any(len(row) != n for row in K):
        raise ValueError("K must be non-empty and square")
    _require_matplotlib()
    from matplotlib.colors import LinearSegmentedColormap

    with blueprint_style(theme):
        fig, ax, pal = _new_axes(ax, theme, (5.8, 5.0))
        cmap = LinearSegmentedColormap.from_list(
            "blueprint", [pal["panel"], pal["tertiary"],
                          pal["secondary"], pal["accent"]])
        image = ax.imshow([[float(v) for v in row] for row in K],
                          cmap=cmap, vmin=0.0, vmax=1.0,
                          interpolation="nearest", aspect="equal")
        bar = fig.colorbar(image, ax=ax, shrink=0.92, pad=0.02)
        bar.set_label("K(x, x′)", color=pal["ink"])
        bar.ax.tick_params(colors=pal["muted"])
        bar.outline.set_edgecolor(pal["grid"])
        if n > 24:
            ax.set_xticks([])
            ax.set_yticks([])
        ax.grid(False)
        ax.set_xlabel("training index")
        ax.set_ylabel("training index")
        _title(ax, title or "Quantum kernel Gram matrix", pal)
        return _finish(fig, path)


def plot_kernel_alignment(report: Mapping[str, Any], *,
                          path: str | Path | None = None,
                          ax: "Axes | None" = None,
                          theme: str = "blueprint",
                          title: str | None = None) -> "Figure":
    """Centred kernel target alignment bars.

    Accepts one report (``{kernel: alignment}``, see
    ``advanced.kernel_alignment_report``) or a nested
    ``{dataset: {kernel: alignment}}`` mapping, drawn grouped.
    """
    if not report:
        raise ValueError("report must be non-empty")
    nested = all(isinstance(v, Mapping) for v in report.values())
    with blueprint_style(theme):
        fig, ax, pal = _new_axes(ax, theme, (7.2, 4.2))
        if nested:
            kernels = sorted({k for v in report.values() for k in v})
            datasets = list(report)
            width = 0.8 / max(1, len(kernels))
            for i, kernel in enumerate(kernels):
                xs = [j + (i - (len(kernels) - 1) / 2) * width
                      for j in range(len(datasets))]
                vals = [float(report[d].get(kernel, 0.0)) for d in datasets]
                ax.bar(xs, vals, width=width * 0.92,
                       color=_series_color(pal, i), label=str(kernel))
            ax.set_xticks(range(len(datasets)), datasets)
            ax.legend(ncol=len(kernels))
        else:
            items = sorted(((str(k), float(v)) for k, v in report.items()),
                           key=lambda kv: kv[1], reverse=True)
            bars = ax.bar([k for k, _ in items], [v for _, v in items],
                          color=[pal["accent"] if i == 0 else pal["secondary"]
                                 for i in range(len(items))], width=0.58)
            for bar, (_, v) in zip(bars, items):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        v + (0.012 if v >= 0 else -0.012), f"{v:.3f}",
                        ha="center", va="bottom" if v >= 0 else "top",
                        color=pal["ink"], fontsize=9.5)
        ax.axhline(0.0, color=pal["ink"], linewidth=0.9)
        ax.set_ylabel("centred kernel target alignment")
        _title(ax, title or "Kernel target alignment (training data)", pal)
        return _finish(fig, path)


def plot_shot_noise(rows: Sequence[Mapping[str, float]], *,
                    path: str | Path | None = None,
                    ax: "Axes | None" = None,
                    theme: str = "blueprint",
                    title: str | None = None) -> "Figure":
    """Empirical vs theoretical shot-noise std (log-log, 1/sqrt(N))."""
    if not rows:
        raise ValueError("rows must be non-empty")
    shots = _check_finite([r["shots"] for r in rows], "shots")
    with blueprint_style(theme):
        fig, ax, pal = _new_axes(ax, theme, (6.6, 4.2))
        ax.loglog(shots, [r["theoretical_std"] for r in rows], "--",
                  color=pal["muted"], linewidth=1.6,
                  label=r"theory $\sqrt{(1-\langle Z\rangle^2)/N}$")
        ax.loglog(shots, [r["empirical_std"] for r in rows], "o-",
                  color=pal["accent"], linewidth=2.0, markersize=6,
                  markerfacecolor=pal["background"], markeredgewidth=1.6,
                  label="empirical (seeded repetitions)")
        ax.set_xlabel("shots N")
        ax.set_ylabel(r"std of $\widehat{\langle Z\rangle}$  (log-log)")
        _title(ax, title or "Finite-shot readout noise", pal)
        ax.legend()
        return _finish(fig, path)


def plot_noise_channels(rows: Sequence[Mapping[str, Any]], *,
                        path: str | Path | None = None,
                        ax: "Axes | None" = None,
                        theme: str = "blueprint",
                        title: str | None = None,
                        quantity: str = "coherence") -> "Figure":
    """Noise-channel signatures vs strength (``advanced.noise_channel_sweep``).

    ``quantity`` is ``"coherence"`` (default), ``"purity"`` or
    ``"population_0"`` -- the three together distinguish dephasing,
    relaxation and depolarizing behaviour.
    """
    if quantity not in ("coherence", "purity", "population_0"):
        raise ValueError("quantity must be coherence, purity or population_0")
    if not rows:
        raise ValueError("rows must be non-empty")
    channels = list(dict.fromkeys(str(r["channel"]) for r in rows))
    with blueprint_style(theme):
        fig, ax, pal = _new_axes(ax, theme, (7.0, 4.4))
        markers = ("o", "s", "^", "D", "v")
        for i, channel in enumerate(channels):
            sel = sorted((r for r in rows if str(r["channel"]) == channel),
                         key=lambda r: float(r["strength"]))
            ax.plot([float(r["strength"]) for r in sel],
                    [float(r[quantity]) for r in sel],
                    marker=markers[i % len(markers)], linestyle="-",
                    color=_series_color(pal, i), linewidth=2.0,
                    markersize=6, markerfacecolor=pal["background"],
                    markeredgewidth=1.6, label=channel.replace("_", " "))
        ax.set_xlabel("channel strength (applied to every qubit)")
        ax.set_ylabel({"coherence": r"coherence $|\rho_{0\ldots0,\,1\ldots1}|$",
                       "purity": r"purity Tr($\rho^2$)",
                       "population_0": r"population of $|0\ldots0\rangle$"}[quantity])
        _title(ax, title or "Noise channels on a GHZ reference state", pal)
        ax.legend(ncol=2)
        return _finish(fig, path)


def plot_entanglement_profiles(profiles: Mapping[str, Mapping[str, float]], *,
                               path: str | Path | None = None,
                               ax: "Axes | None" = None,
                               theme: str = "blueprint",
                               title: str | None = None) -> "Figure":
    """Entanglement-entropy mean with min-max whiskers per model / map."""
    if not profiles:
        raise ValueError("profiles must be non-empty")
    labels = list(profiles)
    means = [float(profiles[k]["mean"]) for k in labels]
    lower = [m - float(profiles[k]["min"]) for k, m in zip(labels, means)]
    upper = [float(profiles[k]["max"]) - m for k, m in zip(labels, means)]
    with blueprint_style(theme):
        fig, ax, pal = _new_axes(ax, theme, (7.2, 4.2))
        xs = range(len(labels))
        ax.bar(xs, means, width=0.55, color=pal["secondary"],
               yerr=[lower, upper], error_kw={
                   "ecolor": pal["accent"], "elinewidth": 1.6,
                   "capsize": 5, "capthick": 1.6})
        for x, m in zip(xs, means):
            ax.text(x, m + 0.02, f"{m:.3f}", ha="center",
                    color=pal["ink"], fontsize=9.5)
        ax.set_xticks(list(xs), labels, rotation=18, ha="right")
        ax.set_ylabel("entanglement entropy S(ρ₀)  [bits]")
        top = max(float(profiles[k]["max"]) for k in labels)
        ax.set_ylim(0.0, top * 1.18 + 0.05)   # room for value labels
        _title(ax, title or "Entanglement actually used on the data", pal)
        return _finish(fig, path)


# --------------------------------------------------------------------------
# Composite dashboard
# --------------------------------------------------------------------------

def plot_benchmark_dashboard(benchmark: Mapping[str, Any], *,
                             path: str | Path | None = None,
                             theme: str = "blueprint",
                             title: str | None = None) -> "Figure":
    """Four-panel blueprint dashboard of a full benchmark run.

    Panels: (a) grouped test R² by dataset and model, (b) VQR
    depolarizing-noise sweeps, (c) barren-plateau gradient variance,
    (d) centred kernel target alignment per dataset (when the
    benchmark carries it; otherwise ensemble weights).  This is the
    figure behind ``benchmark --plots``.
    """
    datasets = benchmark.get("datasets") if isinstance(benchmark, Mapping) else None
    if not datasets:
        raise ValueError("benchmark must contain a non-empty 'datasets' mapping")
    plt = _require_matplotlib()
    with blueprint_style(theme):
        pal = _palette(theme)
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
        fig.patch.set_facecolor(pal["background"])
        for ax in axes.flat:
            _style_ax(ax, pal)
        names = list(datasets)
        models = list(next(iter(datasets.values()))["models"])
        # (a) grouped R2
        ax = axes[0][0]
        width = 0.8 / max(1, len(models))
        for i, model in enumerate(models):
            xs = [j + (i - (len(models) - 1) / 2) * width
                  for j in range(len(names))]
            vals = [float(datasets[d]["models"][model]["r2"]) for d in names]
            ax.bar(xs, vals, width=width * 0.92,
                   color=_series_color(pal, i), label=model)
        ax.axhline(0.0, color=pal["ink"], linewidth=0.9)
        ax.set_xticks(range(len(names)), names)
        ax.set_ylabel("test R²")
        _title(ax, "(a) Test R² by dataset and model", pal)
        ax.legend(fontsize=8, ncol=2)
        # (b) noise sweeps
        ax = axes[0][1]
        for i, name in enumerate(names):
            sweep = datasets[name]["noise_sweep"]
            ax.plot([r["noise_p"] for r in sweep],
                    [r["rmse"] for r in sweep], "o-",
                    color=_series_color(pal, i), linewidth=1.9,
                    markersize=5, markerfacecolor=pal["background"],
                    markeredgewidth=1.4, label=name)
        ax.set_xlabel("depolarizing noise p")
        ax.set_ylabel("VQR test RMSE")
        _title(ax, "(b) Trained VQR under noise", pal)
        ax.legend(fontsize=8.5)
        # (c) barren plateau
        ax = axes[1][0]
        rows = benchmark.get("barren_plateau") or []
        if rows:
            plot_barren_plateau(rows, ax=ax, theme=theme,
                                title="(c) Barren plateau")
        else:  # pragma: no cover - benchmark always carries the scan
            _title(ax, "(c) Barren plateau (not computed)", pal)
        # (d) alignment or ensemble weights
        ax = axes[1][1]
        alignment = {d: datasets[d]["kernel_alignment"]
                     for d in names if "kernel_alignment" in datasets[d]}
        if alignment:
            plot_kernel_alignment(
                alignment, ax=ax, theme=theme,
                title="(d) Kernel target alignment (train)")
        else:
            weights = {d: datasets[d]["ensemble_weights"] for d in names}
            plot_kernel_alignment(
                weights, ax=ax, theme=theme,
                title="(d) Hybrid ensemble weights")
        fig.suptitle(title or "Quantum regression — benchmark dashboard",
                     color=pal["ink"], fontsize=15, fontweight="bold",
                     x=0.02, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        if path is not None:
            save_figure(fig, path)
        return fig
