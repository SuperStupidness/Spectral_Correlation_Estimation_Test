"""Figures, block diagrams, and interactive controls for the parameter selection notebook."""
from __future__ import annotations

import json
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from scipy import fft, signal as sp

from parameter_selection import LEVELS, MODULATIONS, auc, signal_weights
from profiles import CONJUGATE_DIR, MIN_RATIO, candidates, coherent, compare_profiles, cost_group, load_profiles, option_label, recommend, ssca_scd
from scf_test.algorithm import ssca
from scf_test.fsk import create_gmsk_signal
from scf_test.psk import create_srrc_qpsk_signal
from scf_test.signals import make_signal
from scf_test.tests import compute_cdp
from theoretical_psd import gmsk, rect, srrc

# Okabe-Ito colour-blind-safe palette
CB_BLUE = "#0072B2"
CB_VERMILION = "#D55E00"
CB_GREEN = "#009E73"
CB_PURPLE = "#CC79A7"
CB_ORANGE = "#E69F00"
CB_SKY = "#56B4E9"
CB_GREY = "#595959"
CB_BLACK = "#1A1A1A"

LEVEL_STYLES = {
    "high": (CB_BLUE, "-", "o"),
    "medium": (CB_VERMILION, "--", "s"),
    "low": (CB_GREEN, "-.", "^"),
}

EST_STYLES = {
    "ssca": (CB_BLUE, "-", "o"),
    "fam": (CB_VERMILION, "--", "s"),
    "fast_scp": (CB_GREEN, ":", "^"),
}
_EXTRA_STYLES = (
    (CB_PURPLE, "-.", "D"),
    (CB_ORANGE, "--", "v"),
    (CB_SKY, ":", "P"),
)
_COLUMN_LABELS = {
    "estimator": "Estimator",
    "Np": "Np",
    "windows": "Windows / options",
    "normalization": "Coherence",
    "score": "Weighted AUC",
    "score_se": "SE",
    "behind": "Behind",
    "verdict": "Verdict",
    "false": "False AUC",
    "worst_false": "Worst false",
    "peak_mib": "Peak RAM (MiB)",
    "storage_mib": "Storage (MiB)",
    "time_ms": "Time (ms)",
    "allowed": "Allowed",
    "note": "Note",
}
_COLUMN_DECIMALS = {
    "Weighted AUC": 3,
    "Score": 3,
    "SE": 3,
    "Behind": 3,
    "False AUC": 3,
    "Worst false": 3,
    "Peak RAM (MiB)": 1,
    "Storage (MiB)": 1,
    "Time (ms)": 1,
}

_PLAIN_FMT = FuncFormatter(lambda v, _: f"{v:g}" if v >= 1 else f"{v:.2g}")


def _est_style(name, extra_idx=0, *, use_default=True):
    """Return (color, linestyle, marker) for an estimator with a shared fallback palette."""
    if use_default and name in EST_STYLES:
        return EST_STYLES[name], extra_idx
    return _EXTRA_STYLES[extra_idx % len(_EXTRA_STYLES)], extra_idx + 1


def _format_table(tbl, cols, *, rename_overrides=None):
    """Rename and round candidate or comparison columns using shared headers and units."""
    show = tbl.copy()
    show["time_ms"] = show["time_s"] * 1000.0
    labels = {k: (rename_overrides or {}).get(k, _COLUMN_LABELS[k]) for k in cols}
    out = show[list(cols)].rename(columns=labels)
    rounds = {lbl: _COLUMN_DECIMALS[lbl] for lbl in out.columns if lbl in _COLUMN_DECIMALS}
    return out.round(rounds)


def _draw_box(ax, x, y, w, h, title, body="", facecolor="#F4F7FA", edgecolor=CB_BLUE, lw=1.6, ls="-"):
    """Draw a rounded block-diagram box with centered title and optional subtitle."""
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=ls,
    )
    ax.add_patch(box)
    if body:
        ax.text(x + w / 2, y + h * 0.69, title, ha="center", va="center", fontsize=9.4, fontweight="bold", color=CB_BLACK)
        ax.text(x + w / 2, y + h * 0.29, body, ha="center", va="center", fontsize=8.1, color="#333333")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=9.4, fontweight="bold", color=CB_BLACK)


def _draw_arrow(ax, p1, p2, label="", color=CB_GREY, ls="-", label_offset=(0.0, 0.03)):
    """Draw a connecting arrow between two points with an optional label."""
    arr = FancyArrowPatch(p1, p2, arrowstyle="-|>,head_length=6,head_width=3.5", color=color, linewidth=1.5, linestyle=ls)
    ax.add_patch(arr)
    if label:
        mx = 0.5 * (p1[0] + p2[0]) + label_offset[0]
        my = 0.5 * (p1[1] + p2[1]) + label_offset[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=8.0, color=CB_BLACK,
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.9))


def make_demo_button(label, callback, button_style="info", width="290px", run_now=False):
    """Show an ipywidgets button for a slow demo, or run immediately when run_now is True."""
    try:
        import ipywidgets as widgets
        from IPython.display import clear_output, display
        btn = widgets.Button(description=label, button_style=button_style, layout=widgets.Layout(width=width))
        out = widgets.Output()

        def _on_click(_):
            with out:
                clear_output(wait=True)
                callback()

        btn.on_click(_on_click)
        display(btn, out)
    except ImportError:
        print("Interactive button needs ipywidgets; set RUN_SLOW = True in cell 1 to run this demo.")
    if run_now:
        callback()


def make_picker(profiles, default_args, on_update=None):
    """Build interactive recommendation controls with full-width labels (no truncation)."""
    rec_init = recommend(**default_args, profiles=profiles)
    try:
        import ipywidgets as widgets
        from IPython.display import clear_output, display
    except ImportError:
        print("Interactive controls need ipywidgets. Using default settings:\n")
        print(rec_init)
        return rec_init

    conj_profiles = load_profiles(CONJUGATE_DIR) if CONJUGATE_DIR.exists() else {}
    desc_style = {"description_width": "initial"}
    box_layout = widgets.Layout(width="255px")

    w_N = widgets.IntText(value=default_args["N"], description="Signal length N (samples):", style=desc_style, layout=box_layout)
    w_mem = widgets.FloatText(value=0.0, description="Max memory (MiB, 0=none):", style=desc_style, layout=box_layout)
    w_stor = widgets.FloatText(value=0.0, description="Max storage (MiB, 0=none):", style=desc_style, layout=box_layout)
    w_time = widgets.FloatText(value=0.0, description="Max time (s/call, 0=none):", style=desc_style, layout=box_layout)

    w_red = widgets.Dropdown(
        options=[("Equal (None)", None), ("High (wide feature)", "high"), ("Medium", "medium"), ("Low (narrow feature)", "low")],
        value=default_args.get("redundancy"),
        description="Redundancy:",
        style=desc_style,
        layout=box_layout,
    )
    w_mod = widgets.Dropdown(
        options=[("None (use redundancy)", None), *((m, m) for m in MODULATIONS)],
        value=default_args.get("modulation"),
        description="Modulation:",
        style=desc_style,
        layout=box_layout,
    )
    w_beta = widgets.FloatSlider(
        value=default_args.get("roll_off", 0.35),
        min=0.1,
        max=1.0,
        step=0.05,
        description="SRRC roll-off:",
        continuous_update=False,
        style=desc_style,
        layout=widgets.Layout(width="280px"),
    )
    w_false = widgets.FloatText(
        value=default_args.get("max_false", 0.6),
        description="Max false AUC (0=none):",
        style=desc_style,
        layout=box_layout,
    )
    w_conj = widgets.Checkbox(
        value=False,
        description="Conjugate SCD (BPSK, ASK, OOK, GMSK)",
        indent=False,
        disabled=not conj_profiles,
        layout=widgets.Layout(width="300px"),
    )
    w_est = widgets.SelectMultiple(
        options=list(profiles.keys()),
        value=tuple(profiles.keys()),
        description="Estimators:",
        rows=min(4, len(profiles)),
        style=desc_style,
        layout=widgets.Layout(width="240px"),
    )
    w_btn = widgets.Button(description="Recommend", button_style="primary", layout=widgets.Layout(width="140px", height="34px"))
    out_picker = widgets.Output()

    def _run(_=None):
        with out_picker:
            clear_output(wait=True)
            use_conj = bool(w_conj.value)
            active_profiles = conj_profiles if use_conj else profiles
            kwargs = dict(
                N=w_N.value,
                max_memory=w_mem.value if w_mem.value > 0 else None,
                max_storage=w_stor.value if w_stor.value > 0 else None,
                max_time=w_time.value if w_time.value > 0 else None,
                redundancy=w_red.value,
                modulation=w_mod.value,
                roll_off=w_beta.value if (w_mod.value or "").startswith("srrc") else None,
                estimators=list(w_est.value) if w_est.value else None,
                max_false=w_false.value if w_false.value > 0 else None,
                conjugate=use_conj,
            )
            try:
                res = recommend(**kwargs, profiles=active_profiles)
                if on_update is not None:
                    on_update(res)
                print(res)
            except Exception as exc:
                print(f"Error: {exc}")

    w_btn.on_click(_run)
    row_gap = widgets.Layout(gap="10px", align_items="center", flex_flow="row wrap")
    controls = widgets.VBox(
        [
            widgets.HBox([w_N, w_mem, w_stor, w_time], layout=row_gap),
            widgets.HBox([w_red, w_mod, w_beta, w_false], layout=row_gap),
            widgets.HBox([w_est, w_conj, w_btn], layout=row_gap),
        ],
        layout=widgets.Layout(gap="8px"),
    )
    display(controls, out_picker)
    return rec_init


def plot_portable_cdp(rec_port, N=4096, snr=-6, seed=42):
    """Run exported portable code on noisy BPSK and plot its cyclic domain profile."""
    ns = {}
    exec(rec_port.code(), ns)
    rng = np.random.default_rng(seed)
    bpsk_sig, _ = make_signal("rect_bpsk", N, snr=snr, rng=rng)
    C_port, _, alpha_port = ns["coherence"](bpsk_sig)
    a_port, peak_port = ns["cdp"](C_port, alpha_port)

    mask = (a_port >= 0.01) & (a_port <= 0.35)
    fig, ax = plt.subplots(figsize=(9.6, 3.4))
    ax.plot(a_port[mask], peak_port[mask], color=CB_BLUE, linestyle="-", linewidth=1.3, label="Portable coherence CDP")
    ax.axvline(0.1, color=CB_VERMILION, linestyle="--", linewidth=1.4, label="Expected cycle frequency (alpha = 0.1)")
    ax.set_xlabel("Cycle frequency alpha (cycles/sample)")
    ax.set_ylabel("max_f |C(f, alpha)|")
    ax.set_title(f"Portable {rec_port.estimator_name} output on noisy BPSK (N = {N}, SNR = {snr} dB)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_spectral_redundancy(seed=0):
    """4-column comparison: shifted PSDs on top, |coherence| at alpha = Rs and 1/Np bar on bottom."""
    f = np.linspace(-0.25, 0.25, 2000)
    alpha = 0.1  # symbol rate Rs = 1/10

    fig, axes = plt.subplots(2, 4, figsize=(14.4, 5.8), sharex=True)

    # Column specifications: (level, name, top_mode, rec_Np, shade_color, width_note)
    cols = [
        ("HIGH", "Rect BPSK", "rect", 32, CB_SKY, "Whole band"),
        ("MEDIUM", "SRRC (roll-off 0.35)", "srrc35", 128, CB_ORANGE, "Width = 0.035"),
        ("LOW", "SRRC (roll-off 0.10)", "srrc10", 256, CB_GREEN, "Width = 0.010"),
        ("LOW", "GMSK (BT = 0.3)", "gmsk", 256, CB_PURPLE, "Simulated (10 dB)"),
    ]

    # Simulate GMSK coherence on 200k samples (10 dB SNR) via csd/welch for a clean width view
    rng = np.random.default_rng(seed)
    N_gmsk = 200_000
    x_gmsk = create_gmsk_signal(N_gmsk // 10 + 60, 10, f_carrier=0.0, BT=0.3, gauss_filter_span=21, rng=rng)[0][:N_gmsk]
    x_gmsk = x_gmsk / np.sqrt(np.mean(np.abs(x_gmsk) ** 2))
    noise_g = (rng.standard_normal(N_gmsk) + 1j * rng.standard_normal(N_gmsk)) / np.sqrt(2)
    x_gmsk = x_gmsk + 10 ** (-10.0 / 20.0) * noise_g
    n_idx = np.arange(N_gmsk)
    x_plus = x_gmsk * np.exp(-1j * np.pi * alpha * n_idx)
    x_minus = x_gmsk * np.exp(1j * np.pi * alpha * n_idx)
    f_g, Pxy = sp.csd(x_plus, x_minus, nperseg=256, return_onesided=False, detrend=False)
    _, Pxx = sp.welch(x_plus, nperseg=256, return_onesided=False, detrend=False)
    _, Pyy = sp.welch(x_minus, nperseg=256, return_onesided=False, detrend=False)
    f_g = fft.fftshift(f_g)
    c_g = fft.fftshift(np.abs(Pxy) / np.sqrt(Pxx * Pyy))
    vis_g = np.abs(f_g) <= 0.25
    fv_g, cv_g = f_g[vis_g], c_g[vis_g]
    # Measure half-height width of the main GMSK coherence peak directly from the curve
    above_half = fv_g[cv_g >= 0.5 * cv_g.max()]
    gmsk_width = float(above_half[-1] - above_half[0])

    p_gmsk = gmsk(f)
    top_ymax = max(14.0, float(p_gmsk.max()) * 1.18)

    for col_i, (lvl, name, mode, rec_np, shade_col, width_note) in enumerate(cols):
        ax_top = axes[0, col_i]
        ax_bot = axes[1, col_i]

        # Top row: shifted PSDs and shaded overlap (or plain PSD for GMSK)
        if mode == "gmsk":
            ax_top.plot(f, p_gmsk, color=CB_PURPLE, linestyle="-", linewidth=1.6, label="GMSK PSD S(f)")
            ax_top.fill_between(f, 0, p_gmsk, color=CB_PURPLE, alpha=0.18)
            ax_top.text(0.14, top_ymax * 0.62, "Non-linear:\nno linear\noverlap", ha="center", va="center", fontsize=8.0, color="#333333")
        else:
            if mode == "rect":
                p1, p2 = rect(f + alpha / 2), rect(f - alpha / 2)
            elif mode == "srrc35":
                p1, p2 = srrc(f + alpha / 2, beta=0.35), srrc(f - alpha / 2, beta=0.35)
            else:
                p1, p2 = srrc(f + alpha / 2, beta=0.10), srrc(f - alpha / 2, beta=0.10)
            ov = np.minimum(p1, p2)
            ax_top.plot(f, p1, color=CB_BLUE, linestyle="-", linewidth=1.4, label="S(f + a/2)")
            ax_top.plot(f, p2, color=CB_VERMILION, linestyle="--", linewidth=1.4, label="S(f - a/2)")
            ax_top.fill_between(f, 0, ov, color=shade_col, alpha=0.38, hatch="///", edgecolor=CB_BLACK, linewidth=0.0, label="Overlap")

        ax_top.set_title(f"{lvl}\n{name}", fontsize=10.5, fontweight="bold", pad=8)
        ax_top.set_ylim(0, top_ymax)
        ax_top.grid(alpha=0.25)
        ax_top.legend(fontsize=7.6, loc="upper left", framealpha=0.9)

        # Bottom row: |coherence| at alpha = Rs = 0.1
        if mode == "gmsk":
            ax_bot.plot(fv_g, cv_g, color=CB_PURPLE, linestyle="-", linewidth=1.6,
                        label="Simulated |C| (10 dB)")
            ax_bot.fill_between(fv_g, 0, cv_g, color=CB_PURPLE, alpha=0.22)
            ax_bot.text(0.0, 0.48, f"Width ~ {gmsk_width:.3f}", ha="center", va="center", fontsize=8.3, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="0.75", alpha=0.92))
        else:
            # Theoretical coherence is 1 across the whole band for rect, and wherever both shifted SRRC spectra overlap
            coh = np.ones_like(f) if mode == "rect" else np.where((p1 > 1e-6) & (p2 > 1e-6), 1.0, 0.0)
            ax_bot.plot(f, coh, color=CB_BLUE, linestyle="-", linewidth=1.6, label="Theoretical |C|")
            ax_bot.fill_between(f, 0, coh, color=shade_col, alpha=0.35, hatch="///", edgecolor=CB_BLUE, linewidth=0.0)
            ax_bot.text(0.0, 0.48, width_note, ha="center", va="center", fontsize=8.3, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="0.75", alpha=0.92))

        # Draw a resolution bar of width df = 1/Np for the recommended Np
        df = 1.0 / rec_np
        y_bar = 1.12
        x_center = 0.13
        ax_bot.plot([x_center - df / 2, x_center + df / 2], [y_bar, y_bar], color=CB_BLACK, linewidth=2.2)
        ax_bot.plot([x_center - df / 2, x_center - df / 2], [y_bar - 0.035, y_bar + 0.035], color=CB_BLACK, linewidth=1.6)
        ax_bot.plot([x_center + df / 2, x_center + df / 2], [y_bar - 0.035, y_bar + 0.035], color=CB_BLACK, linewidth=1.6)
        ax_bot.text(x_center, y_bar + 0.055, f"1/Np={df:.3f} (Np={rec_np})", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=CB_BLACK)

        ax_bot.set_ylim(0, 1.38)
        ax_bot.set_yticks([0.0, 0.5, 1.0])
        ax_bot.set_xlabel("Frequency f (cycles/sample)", fontsize=8.8)
        ax_bot.grid(alpha=0.25)
        ax_bot.legend(fontsize=7.6, loc="upper left", framealpha=0.9)

    axes[0, 0].set_ylabel("Theoretical PSD")
    axes[1, 0].set_ylabel("|Coherence| at alpha = 0.1")
    for col_i in range(1, 4):
        axes[0, col_i].set_yticklabels([])
        axes[1, col_i].set_yticklabels([])

    fig.suptitle("High, Medium, and Low Spectral Redundancy at Symbol Rate Rs = 0.1 cycles/sample", fontsize=11.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def plot_pipeline_diagram():
    """Draw a high-level matplotlib block diagram matching Steps 1-4 in Section 4."""
    fig, ax = plt.subplots(figsize=(12.2, 4.5))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.5)
    ax.axis("off")

    # Offline lane background
    ax.add_patch(FancyBboxPatch((0.15, 2.55), 11.9, 1.75, boxstyle="round,pad=0.05,rounding_size=0.08",
                                facecolor="#F7F9FC", edgecolor="#CBD5E1", linewidth=1.1, linestyle="--"))
    ax.text(0.35, 4.16, "STEP 1 — OFFLINE PROFILING (run once per estimator, saved to new_algorithm/profiles/*.json)",
            fontsize=8.8, fontweight="bold", color=CB_BLUE, va="top")

    _draw_box(ax, 0.35, 2.75, 3.25, 1.02, "1a. Detection Trials", "1200 trials x 5 signals\nReal detection & false alarm AUCs", facecolor="white", edgecolor=CB_BLUE)
    _draw_box(ax, 4.35, 2.75, 3.25, 1.02, "1b. Resource Measurements", "Peak RAM (MiB), output storage (MiB),\nruntime (s) per call", facecolor="white", edgecolor=CB_BLUE)
    _draw_box(ax, 8.35, 2.75, 3.50, 1.02, "1c. Saved JSON Profiles", "ssca.json, fam.json, fast_scp.json", facecolor="#E8F4FA", edgecolor=CB_BLUE, lw=2.0)

    _draw_arrow(ax, (3.62, 3.26), (4.32, 3.26), color=CB_BLUE)
    _draw_arrow(ax, (7.62, 3.26), (8.32, 3.26), color=CB_BLUE)

    # Online lane background
    ax.add_patch(FancyBboxPatch((0.15, 0.15), 11.9, 1.85, boxstyle="round,pad=0.05,rounding_size=0.08",
                                facecolor="#FFF9F5", edgecolor="#F2C9B6", linewidth=1.1, linestyle="-"))
    ax.text(0.35, 1.86, "STEPS 2–4 — ONLINE recommend() (under a second)",
            fontsize=8.8, fontweight="bold", color=CB_VERMILION, va="top")

    _draw_box(ax, 0.35, 0.35, 2.35, 1.08, "Your Inputs", "N, RAM / storage / time\ncaps, signal priority", facecolor="white", edgecolor=CB_GREY, ls="--")
    _draw_box(ax, 3.20, 0.35, 2.55, 1.08, "2. Score & Predict", "Weighted AUC + predicted\nRAM, storage, time at N", facecolor="white", edgecolor=CB_VERMILION)
    _draw_box(ax, 6.25, 0.35, 2.55, 1.08, "3. Filter Limits", "Enough averaging (N/Np >= 16),\nfits limits with 15% margin", facecolor="white", edgecolor=CB_VERMILION)
    _draw_box(ax, 9.30, 0.35, 2.55, 1.08, "4. Pick & Export", "Best score within 20% of\nfastest tied -> estimator/code", facecolor="#EAF7F1", edgecolor=CB_GREEN, lw=2.0)

    _draw_arrow(ax, (2.72, 0.89), (3.18, 0.89), color=CB_VERMILION)
    _draw_arrow(ax, (5.77, 0.89), (6.23, 0.89), color=CB_VERMILION)
    _draw_arrow(ax, (8.82, 0.89), (9.28, 0.89), color=CB_VERMILION)

    # Clean routed connector from Saved JSON Profiles to Step 2 without crossing any text
    ax.plot([10.10, 10.10, 5.45], [2.73, 2.26, 2.26], color=CB_GREY, linestyle="--", linewidth=1.5)
    _draw_arrow(ax, (5.45, 2.26), (5.45, 1.46), color=CB_GREY, ls="--")
    ax.text(7.78, 2.26, "load saved profiles", ha="center", va="center", fontsize=8.2, color=CB_BLACK,
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#CBD5E1"))

    fig.tight_layout()
    return fig


def plot_shaped_noise_diagram():
    """Draw a block diagram showing how shaped noise is built and how the three AUCs work."""
    fig, ax = plt.subplots(figsize=(12.6, 4.2))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    # Left: how the three test inputs are constructed
    _draw_box(ax, 0.20, 3.00, 3.70, 0.88, "1. Modulated Signal + Noise", "True cyclic feature at alpha\n+ signal's spectrum + white noise", facecolor="#E8F4FA", edgecolor=CB_BLUE, lw=1.7)

    # Shaped noise creation chain in middle row
    _draw_box(ax, 0.20, 1.62, 1.15, 0.88, "White\nNoise", "", facecolor="#FFF4EB", edgecolor=CB_VERMILION, lw=1.4, ls="--")
    _draw_box(ax, 1.55, 1.62, 1.10, 0.88, "Filter by\nSignal PSD", "", facecolor="#FFF4EB", edgecolor=CB_VERMILION, lw=1.4, ls="--")
    _draw_box(ax, 2.85, 1.62, 1.75, 0.88, "2. Shaped Noise\n+ Same Noise", "Same spectrum,\nno cyclic feature", facecolor="#FFF4EB", edgecolor=CB_VERMILION, lw=1.7, ls="--")
    _draw_arrow(ax, (1.36, 2.06), (1.54, 2.06), color=CB_VERMILION, ls="--")
    _draw_arrow(ax, (2.66, 2.06), (2.84, 2.06), color=CB_VERMILION, ls="--")

    _draw_box(ax, 0.20, 0.24, 3.70, 0.88, "3. Pure White Noise", "Flat spectrum, no cyclic feature", facecolor="#F4F4F4", edgecolor=CB_GREY, lw=1.5, ls=":")

    # Middle SCD box
    _draw_box(ax, 5.20, 1.48, 2.25, 1.16, "SCD Estimator +\nPSD Normalization", "Peak |coherence|\nnear target alpha", facecolor="white", edgecolor=CB_BLACK, lw=1.7)

    _draw_arrow(ax, (3.92, 3.44), (5.18, 2.38), color=CB_BLUE)
    _draw_arrow(ax, (4.62, 2.06), (5.18, 2.06), color=CB_VERMILION, ls="--")
    _draw_arrow(ax, (3.92, 0.68), (5.18, 1.74), color=CB_GREY, ls=":")

    # Right AUC metric boxes
    _draw_box(ax, 8.40, 2.95, 3.95, 0.94, "Real Detection AUC (maximize)", "Input 1 vs Input 2\nMeasures true cyclic sensitivity only", facecolor="#EAF7F1", edgecolor=CB_GREEN, lw=2.0)
    _draw_box(ax, 8.40, 1.60, 3.95, 0.94, "False Advantage AUC (ideal = 0.50)", "Input 2 vs Input 3\nBlocked when above max_false (0.6)", facecolor="#FDF2F8", edgecolor=CB_PURPLE, lw=1.8, ls="--")
    _draw_box(ax, 8.40, 0.25, 3.95, 0.94, "Against-Noise AUC (reference)", "Input 1 vs Input 3\nMixes cyclic feature + spectral shape", facecolor="#F7F7F7", edgecolor=CB_GREY, lw=1.4, ls=":")

    _draw_arrow(ax, (7.47, 2.38), (8.38, 3.40), label="1 vs 2", color=CB_GREEN, label_offset=(-0.06, 0.16))
    _draw_arrow(ax, (7.47, 2.06), (8.38, 2.06), label="2 vs 3", color=CB_PURPLE, ls="--", label_offset=(0.0, 0.17))
    _draw_arrow(ax, (7.47, 1.74), (8.38, 0.72), label="1 vs 3", color=CB_GREY, ls=":", label_offset=(-0.06, -0.16))

    fig.tight_layout()
    return fig


def plot_shaped_noise_demo(n_trials=40, N=1024, Np=64, snr_db=0.0, seed=11):
    """Show matching spectra of signal vs shaped noise (left) and detection peak histograms (right)."""
    rng = np.random.default_rng(seed)
    # Build shaped noise at 8*N and slice N samples from the middle, matching profiles._draw
    length = 8 * N
    psd_shape = srrc(np.arange(length) / length, beta=0.35)
    psd_shape = psd_shape / np.mean(psd_shape)

    p_sig_avg = np.zeros(N)
    p_shp_avg = np.zeros(N)
    peaks_sig, peaks_shp, peaks_wht = [], [], []
    noise_scale = 10 ** (-snr_db / 20.0)

    for _ in range(n_trials):
        x_clean = create_srrc_qpsk_signal(length // 10 + 60, 10, 21, 0.35, rng=rng)[(length - N) // 2 : (length - N) // 2 + N]
        x_clean = x_clean / np.sqrt(np.mean(np.abs(x_clean) ** 2))
        w0 = (rng.standard_normal(length) + 1j * rng.standard_normal(length)) / np.sqrt(2)
        y_full = fft.ifft(fft.fft(w0) * np.sqrt(psd_shape))
        y_clean = y_full[(length - N) // 2 : (length - N) // 2 + N]
        y_clean = y_clean / np.sqrt(np.mean(np.abs(y_clean) ** 2))

        p_sig_avg += np.abs(fft.fftshift(fft.fft(x_clean))) ** 2 / (N * n_trials)
        p_shp_avg += np.abs(fft.fftshift(fft.fft(y_clean))) ** 2 / (N * n_trials)

        z = noise_scale * (rng.standard_normal(N) + 1j * rng.standard_normal(N)) / np.sqrt(2)
        z_empty = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) / np.sqrt(2)

        for arr, sig_in in ((peaks_sig, x_clean + z), (peaks_shp, y_clean + z), (peaks_wht, z_empty)):
            C, _, alpha = coherent(sig_in, Np=Np, scd=ssca_scd, options={"window_1": "hamming", "window_2": "boxcar"}, normalization="daniell")
            sl = np.abs(alpha - 0.1) <= 0.5 / N + 1e-12
            arr.append(float(np.abs(C[sl]).max()))

    # Compute AUCs directly from the demo trials
    ps, py, pz = np.array(peaks_sig), np.array(peaks_shp), np.array(peaks_wht)
    auc_real = float(auc(ps, py))
    auc_false = float(auc(py, pz))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.0))

    # Left: overlaid spectra
    f_shift = fft.fftshift(fft.fftfreq(N))
    in_b = np.abs(f_shift) <= 0.20
    ax1.plot(f_shift[in_b], 10 * np.log10(np.maximum(p_sig_avg[in_b], 1e-6)), color=CB_BLUE, linestyle="-", linewidth=1.6,
             label="Modulated signal (SRRC 0.35)")
    ax1.plot(f_shift[in_b], 10 * np.log10(np.maximum(p_shp_avg[in_b], 1e-6)), color=CB_VERMILION, linestyle="--", linewidth=1.5,
             label="Shaped random noise (same PSD)")
    ax1.set_xlabel("Spectral frequency f (cycles/sample)")
    ax1.set_ylabel("Power spectral density (dB)")
    ax1.set_title("Same spectrum: signal vs shaped noise", fontsize=10.2, fontweight="bold")
    ax1.set_ylim(-35, 16)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.3, loc="upper right")

    # Right: clean outlined histograms with very light fill
    lo = min(ps.min(), py.min(), pz.min()) * 0.95
    hi = max(ps.max(), py.max(), pz.max()) * 1.05
    bins = np.linspace(lo, hi, 18)
    for data, col, ls, lbl in (
        (pz, CB_GREY, ":", "3. Pure white noise"),
        (py, CB_VERMILION, "--", "2. Shaped noise + same noise"),
        (ps, CB_BLUE, "-", "1. Signal + noise"),
    ):
        ax2.hist(data, bins=bins, histtype="stepfilled", alpha=0.14, color=col)
        ax2.hist(data, bins=bins, histtype="step", linewidth=2.0, linestyle=ls, color=col, label=lbl)
    ax2.set_xlabel("Peak |coherence| at alpha = 0.1")
    ax2.set_ylabel("Trial count")
    ax2.set_title(f"What AUC measures ({n_trials} trials, SNR = {snr_db:.0f} dB)\nReal detection AUC = {auc_real:.2f} | False advantage AUC = {auc_false:.2f}",
                  fontsize=9.8, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.1, loc="upper right")

    fig.tight_layout()
    return fig


def plot_profile_detection(profiles, rec):
    """Plot detection AUC vs Np across redundancy levels and across windows for the reference profile."""
    ref_name = "ssca" if "ssca" in profiles else next(iter(profiles))
    ref = profiles[ref_name]
    tested_N = int(rec.row["tested_N"])
    det = ref.detection[(ref.detection.N == tested_N) & ref.detection.level.isin(LEVELS)].copy()
    det["win_label"] = [option_label(ref.options[int(i)]) for i in det.option]
    norm_ref = "daniell" if "daniell" in set(det.normalization) else ref.normalizations[0]
    det_n = det[det.normalization == norm_ref]

    opt_labels = [option_label(o) for o in ref.options]
    base_opt = "hamming/boxcar" if "hamming/boxcar" in opt_labels else opt_labels[0]
    sub_level = det_n[det_n.win_label == base_opt].groupby(["Np", "level"])["real"].mean().unstack()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), sharey=True)
    for lvl in LEVELS:
        if lvl in sub_level.columns:
            col, ls, mk = LEVEL_STYLES[lvl]
            ax1.plot(sub_level.index, sub_level[lvl], color=col, linestyle=ls, marker=mk, linewidth=1.8, label=f"{lvl} redundancy")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(sub_level.index)
    ax1.set_xticklabels([str(int(v)) for v in sub_level.index])
    ax1.set_xlabel("Channelizer length Np (samples)")
    ax1.set_ylabel("Real-detection AUC")
    ax1.set_title(f"{ref_name.upper()} ({base_opt}, {norm_ref}, N = {tested_N})\nAUC vs Np by redundancy level", fontsize=10.0)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.5, loc="lower right")

    win_styles = [*EST_STYLES.values(), *_EXTRA_STYLES]
    sub_win = det_n.groupby(["Np", "win_label"])["real"].mean().unstack()
    for idx, wlbl in enumerate(sub_win.columns):
        col, ls, mk = win_styles[idx % len(win_styles)]
        ax2.plot(sub_win.index, sub_win[wlbl], color=col, linestyle=ls, marker=mk, linewidth=1.6, label=wlbl)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(sub_win.index)
    ax2.set_xticklabels([str(int(v)) for v in sub_win.index])
    ax2.set_xlabel("Channelizer length Np (samples)")
    ax2.set_title(f"{ref_name.upper()} ({norm_ref}, N = {tested_N})\nEqual-weight AUC vs Np by window", fontsize=10.0)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.0, loc="upper left")

    fig.tight_layout()
    return fig


def plot_resource_scaling(profiles, N_res):
    """Plot predicted peak RAM (MiB), output storage (MiB), and runtime (ms) vs Np with plain ticks."""
    nps_res = sorted({int(v) for p in profiles.values() for v in p.detection.Np.unique() if v <= N_res // MIN_RATIO})
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
    metrics = [
        ("peak_mib", "Peak RAM per call (MiB)", 1.0, [10, 20, 50, 100, 200]),
        ("storage_mib", "Output storage (MiB)", 1.0, [2, 4, 8, 16, 32]),
        ("time_s", "Runtime per call (ms)", 1000.0, [5, 10, 20, 50, 100, 200]),
    ]

    # Predict each (estimator, cost_group) curve once across Np for all three resource panels
    series = []
    extra_i = 0
    for name, p in profiles.items():
        norm = "daniell" if "daniell" in p.normalizations else p.normalizations[0]
        seen = set()
        for opt in p.options:
            grp = cost_group(opt)
            if grp in seen:
                continue
            seen.add(grp)
            grp_items = json.loads(grp)
            lbl = name if not grp_items else f"{name} (" + ", ".join(f"{k}={v}" for k, v in grp_items.items()) + ")"
            rows = pd.DataFrame({"Np": nps_res, "group": grp, "normalization": norm})
            preds = p.predict_rows(N_res, rows)
            style, extra_i = _est_style(name, extra_i, use_default=(len(seen) == 1))
            series.append((lbl, style, preds))

    for ax, (m_key, ylabel, scale, yticks) in zip(axes, metrics):
        for lbl, (col, ls, mk), preds in series:
            ax.plot(nps_res, preds[m_key].to_numpy() * scale, color=col, linestyle=ls, marker=mk, linewidth=1.7, label=lbl)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(nps_res)
        ax.set_xticklabels([str(v) for v in nps_res])
        ax.set_yticks(yticks)
        ax.yaxis.set_major_formatter(_PLAIN_FMT)
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))
        ax.set_xlabel("Channelizer length Np (samples)")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel, fontsize=10.0)
        ax.grid(alpha=0.25, which="both")

    axes[1].text(0.5, 0.14, "Same for all estimators", transform=axes[1].transAxes, ha="center", va="center",
                 fontsize=8.6, fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="0.7"))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=min(5, len(labels)), fontsize=8.5, frameon=True)
    fig.suptitle(f"Predicted per-call resources at N = {N_res} (Daniell normalization)", fontsize=11.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    return fig


def plot_tradeoff(rec_lim, profiles, max_memory_mib=None):
    """Plot runtime (ms) vs weighted AUC using marker shape AND colour for each estimator."""
    tbl = rec_lim.table.copy()
    tbl["time_ms"] = tbl["time_s"] * 1000.0

    fig, ax = plt.subplots(figsize=(9.6, 4.9))
    extra_i = 0
    for name in profiles:
        (col, _, mk), extra_i = _est_style(name, extra_i)
        for norm in sorted(tbl[tbl.estimator == name].normalization.unique()):
            sub = tbl[(tbl.estimator == name) & (tbl.normalization == norm)]
            ok = sub[sub.allowed]
            bad = sub[~sub.allowed]
            # Filled marker for Daniell, white-center thick-edged marker for Welch
            if norm == "daniell":
                fc, ec, lw = col, col, 0.8
            else:
                fc, ec, lw = "white", col, 1.8
            if not ok.empty:
                ax.scatter(ok.time_ms, ok.score, facecolors=fc, edgecolors=ec, marker=mk, s=56, linewidths=lw, alpha=0.95,
                           label=f"{name} ({norm})")
            if not bad.empty:
                ax.scatter(bad.time_ms, bad.score, facecolors="none", edgecolors="0.72", marker=mk, s=44, linewidths=1.0, alpha=0.8)

    ax.scatter([], [], facecolors="none", edgecolors="0.65", marker="o", s=44, label="Outside limit / max_false")

    win = rec_lim.row
    ax.scatter(
        [win["time_s"] * 1000.0],
        [win["score"]],
        color=CB_ORANGE,
        marker="*",
        s=270,
        edgecolors=CB_BLACK,
        linewidths=0.9,
        zorder=6,
        label=f"Chosen: {win['estimator']} Np={int(win['Np'])} ({win['windows']}, {win['normalization']})",
    )
    ax.set_xscale("log")
    ax.set_xticks([5, 10, 20, 50, 100, 200])
    ax.xaxis.set_major_formatter(_PLAIN_FMT)
    ax.set_xlabel("Predicted runtime per call (ms, log scale)")
    ax.set_ylabel("Weighted real-detection AUC")
    lim_parts = []
    mem_cap = rec_lim.limits.get("max_memory") if max_memory_mib is None else max_memory_mib
    if mem_cap is not None:
        lim_parts.append(f"RAM limit = {mem_cap:g} MiB")
    if rec_lim.limits.get("max_storage") is not None:
        lim_parts.append(f"storage <= {rec_lim.limits['max_storage']:g} MiB")
    if rec_lim.limits.get("max_time") is not None:
        lim_parts.append(f"time <= {rec_lim.limits['max_time']:g} s")
    if rec_lim.limits.get("max_false") is not None:
        lim_parts.append(f"max_false = {rec_lim.limits['max_false']:g}")
    lim_suffix = f" ({', '.join(lim_parts)})" if lim_parts else ""
    ax.set_title(f"Speed vs accuracy at N = {rec_lim.N}{lim_suffix}", fontsize=10.4)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=True)
    fig.tight_layout()
    return fig


def compare_with_original(profiles, rec, rec_ex, N=4096, snr=-4, seed=7):
    """Build comparison table vs original SSCA and plot a live noisy SRRC BPSK CDP check."""
    try:
        all_cands = candidates(N, signal_weights(), profiles)
    except ValueError:
        all_cands = pd.DataFrame()

    def _level_row(label, est_name, Np_val, opt_idx, norm):
        hit = all_cands[
            (all_cands.estimator == est_name)
            & (all_cands.Np == Np_val)
            & (all_cands.option == opt_idx)
            & (all_cands.normalization == norm)
        ] if not all_cands.empty else pd.DataFrame()
        row = hit.iloc[0] if not hit.empty else {}
        return {
            "Setting": label,
            "High AUC": row.get("high", np.nan),
            "Medium AUC": row.get("medium", np.nan),
            "Low AUC": row.get("low", np.nan),
            "Worst false": row.get("worst_false", np.nan),
            "Peak RAM (MiB)": row.get("peak_mib", np.nan),
            "Storage (MiB)": row.get("storage_mib", np.nan),
            "Time (ms)": row.get("time_s", np.nan) * 1000.0,
        }

    ssca_prof = profiles["ssca"]
    orig_opt = next(i for i, o in enumerate(ssca_prof.options) if o.get("window_1") == "hamming" and o.get("window_2") == "hamming")
    table = pd.DataFrame([
        _level_row(f"Default ({rec.estimator_name} Np={rec.Np})", rec.estimator_name, rec.Np, int(rec.row["option"]), rec.normalization),
        _level_row(f"50 MiB budget ({rec_ex.estimator_name} Np={rec_ex.Np})", rec_ex.estimator_name, rec_ex.Np, int(rec_ex.row["option"]), rec_ex.normalization),
        _level_row("Original SSCA (Np=64, hamming/hamming, welch)", "ssca", 64, orig_opt, "welch"),
    ]).round({"High AUC": 3, "Medium AUC": 3, "Low AUC": 3, "Worst false": 3, "Peak RAM (MiB)": 1, "Storage (MiB)": 1, "Time (ms)": 1})

    rng = np.random.default_rng(seed)
    sig, _ = make_signal("srrc_bpsk", N, snr=snr, rng=rng)
    rec_demo = recommend(N=N, modulation="srrc_bpsk", roll_off=0.35, profiles=profiles)
    C_rec, _, a_rec = rec_demo.estimator()(sig)
    C_orig, _, a_orig = ssca(sig, Np=64, coherence=True)
    a_r, p_r = compute_cdp(C_rec, a_rec)
    a_o, p_o = compute_cdp(C_orig, a_orig)

    m_r = (a_r >= 0.01) & (a_r <= 0.25)
    m_o = (a_o >= 0.01) & (a_o <= 0.25)
    fig, ax = plt.subplots(figsize=(9.6, 3.6))
    ax.plot(a_r[m_r], p_r[m_r], color=CB_BLUE, linestyle="-", linewidth=1.3,
            label=f"Recommended ({rec_demo.estimator_name}, Np={rec_demo.Np}, {rec_demo.row['windows']}, {rec_demo.normalization})")
    ax.plot(a_o[m_o], p_o[m_o], color=CB_VERMILION, linestyle="--", linewidth=1.2, alpha=0.85,
            label="Original SSCA (Np=64, hamming/hamming, welch)")
    ax.axvline(0.1, color=CB_BLACK, linestyle=":", linewidth=1.3, label="True cycle frequency (alpha = 0.1)")
    ax.set_xlabel("Cycle frequency alpha (cycles/sample)")
    ax.set_ylabel("max_f |C(f, alpha)|")
    ax.set_title(f"SRRC BPSK (roll-off 0.35, N = {N}, SNR = {snr} dB): Recommended vs Original SSCA")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.3)
    fig.tight_layout()
    return table, fig


def format_candidates(tbl, top=12):
    """Return a readable candidate DataFrame with explicit units in column headers."""
    cols = ("estimator", "Np", "windows", "normalization", "score", "false", "worst_false", "peak_mib", "storage_mib", "time_ms", "allowed")
    return _format_table(tbl.head(top), cols)


def format_comparison(tbl):
    """Format compare_profiles() output with explicit units in column headers."""
    cols = ("estimator", "Np", "windows", "normalization", "score", "score_se", "behind", "verdict", "peak_mib", "storage_mib", "time_ms", "note")
    return _format_table(tbl, cols, rename_overrides={"score": "Score"})


def plot_profile_comparison(profiles, N=4096, **kwargs):
    """Compare profiles: score vs Np with +-2 SE bars (left) and per-level AUC of each best setting (right)."""
    by_np = compare_profiles(N, profiles, per_np=True, **kwargs)
    best_each = compare_profiles(N, profiles, per_np=False, **kwargs)

    est_order = best_each["estimator"].tolist()
    hatches = ["", "///", "...", "xxx", "\\\\\\", "+++"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.4))

    # Left panel: score vs Np with +-2 SE error bars
    all_nps = sorted(by_np["Np"].unique().tolist())
    extra_i = 0
    style_map = {}
    for est in est_order:
        style_map[est], extra_i = _est_style(est, extra_i)
        col, ls, mk = style_map[est]
        sub = by_np[by_np["estimator"] == est].sort_values("Np")
        yerr = 2.0 * sub["score_se"].fillna(0.0).values
        ax1.errorbar(sub["Np"], sub["score"], yerr=yerr, color=col, linestyle=ls, marker=mk,
                     linewidth=1.7, markersize=6, capsize=3, label=est)

    ax1.set_xscale("log", base=2)
    ax1.set_xticks(all_nps)
    ax1.set_xticklabels([str(int(v)) for v in all_nps])
    ax1.set_xlabel("Channelizer length Np (samples)")
    ax1.set_ylabel("Weighted real-detection AUC")
    ax1.set_title(f"Best setting per Np at N = {N} (bars = ±2 SE)", fontsize=10.2, fontweight="bold")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.3, loc="upper left")

    # Right panel: each estimator's best setting at high, medium, and low redundancy
    levels = list(LEVELS)
    x = np.arange(len(levels))
    width = 0.78 / max(1, len(est_order))
    for i, est in enumerate(est_order):
        col, _, _ = style_map[est]
        row = best_each[best_each["estimator"] == est].iloc[0]
        vals = [float(row[lvl]) for lvl in levels]
        offset = (i - (len(est_order) - 1) / 2.0) * width
        bars = ax2.bar(x + offset, vals, width=width * 0.92, color=col, alpha=0.82,
                       edgecolor=CB_BLACK, linewidth=0.7, hatch=hatches[i % len(hatches)],
                       label=f"{est} (Np={int(row['Np'])})")
        for bar, v in zip(bars, vals):
            if np.isfinite(v):
                ax2.text(bar.get_x() + bar.get_width() / 2.0, v + 0.012, f"{v:.2f}",
                         ha="center", va="bottom", fontsize=7.3, color=CB_BLACK)

    ax2.set_xticks(x)
    ax2.set_xticklabels(["High\n(wide)", "Medium\n(SRRC 0.35)", "Low\n(narrow)"])
    ax2.set_ylabel("Real-detection AUC")
    ax2.set_ylim(0.5, 1.06)
    ax2.set_title(f"Each estimator's best setting by redundancy (N = {N})", fontsize=10.2, fontweight="bold")
    ax2.grid(alpha=0.25, axis="y")
    ax2.legend(fontsize=8.0, loc="upper right", ncol=2, framealpha=0.92)

    fig.tight_layout()
    return fig
