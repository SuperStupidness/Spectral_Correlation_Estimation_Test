"""Find the largest aliasing-free FAM hop L as a function of a(n) mainlobe width."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import fft, signal as sp
from scipy.signal import get_window

from profiles import RATIO, coherent, resource_rows, safe_hop
from scf_test.psk import create_rect_bpsk_signal, create_srrc_qpsk_signal
from scf_test.tests import _window_label, add_cfo, compute_cdp
from theoretical_psd import CFO

RESULTS = HERE / "results"
STANDARD_WINDOWS: tuple[Any, ...] = (
    "boxcar",
    "hann",
    "hamming",
    "blackman",
    "blackmanharris",
    "nuttall",
    "flattop",
)
KAISER_BETAS: tuple[float, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20)
ALL_WINDOWS: tuple[Any, ...] = STANDARD_WINDOWS + tuple(("kaiser", b) for b in KAISER_BETAS if b > 0)
NP128_WINDOWS: tuple[Any, ...] = STANDARD_WINDOWS + tuple(("kaiser", b) for b in (2, 4, 8, 12, 16))
SIGNALS: tuple[str, ...] = ("bpsk_clean", "bpsk_0dB", "qpsk_clean", "qpsk_0dB", "white")
NOISY_SIGNALS: tuple[str, ...] = ("bpsk_0dB", "qpsk_0dB", "white")


def window_metrics(window: Any, Np: int = 64, pad: int = 64) -> dict[str, float]:
    """Measure mainlobe widths, ENBW, peak sidelobe, and -25 dB envelope width from a padded FFT."""
    a = get_window(window, Np)
    M = Np * pad
    W = np.abs(fft.fft(a, M))
    W /= max(float(W[0]), 1e-15)
    half = W[: M // 2]

    # Locate 6 dB crossing first to skip passband ripples in flattop
    i6 = int(np.argmax(half < 0.5))
    w6db = 2.0 * i6 / pad
    i20 = int(np.argmax(half < 0.1))
    w20db = 2.0 * i20 / pad

    # Locate first local minimum after the 6 dB point
    post = half[i6:]
    d = np.diff(post)
    minima = np.flatnonzero(d > 0)
    i_null = i6 + int(minima[0]) if len(minima) else M // 2 - 1
    null_hw = i_null / pad

    # Measure highest sidelobe beyond first null and -25 dB full envelope width
    sidelobe = float(np.max(half[i_null:])) if i_null < len(half) else 0.0
    psl_db = float(20.0 * np.log10(max(sidelobe, 1e-15)))
    above25 = np.flatnonzero(half > 10.0 ** (-25.0 / 20.0))
    w25_env = 2.0 * (int(above25[-1]) + 1) / pad if len(above25) else 0.0
    enbw = float(Np * np.sum(a**2) / (np.sum(a) ** 2))
    return {
        "null_hw": float(null_hw),
        "w6db": float(w6db),
        "w20db": float(w20db),
        "w25_env": float(w25_env),
        "enbw": enbw,
        "psl_db": psl_db,
    }


def draw_signals(N: int, seed: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Generate clean and 0 dB rect BPSK, SRRC 0.35 QPSK, and white noise with random rate and carrier."""
    rng = np.random.default_rng(seed)
    noise = lambda n: (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    ratio = float(rng.uniform(*RATIO))
    length = 8 * N
    count = int(round(length / ratio))
    f_sym = 0.1 * length / count
    carrier = np.exp(2j * np.pi * rng.uniform(-1 / 32, 1 / 32) * np.arange(N))

    # Resample and normalize BPSK and SRRC 0.35 QPSK identically to profiles._draw
    x_bpsk = add_cfo(create_rect_bpsk_signal(length // 10 + 60, 10, rng=rng)[:length], CFO)
    x_qpsk = add_cfo(create_srrc_qpsk_signal(length // 10 + 60, 10, 21, 0.35, rng=rng)[:length], CFO)
    x_bpsk = sp.resample(x_bpsk, count)[(count - N) // 2 :][:N]
    x_qpsk = sp.resample(x_qpsk, count)[(count - N) // 2 :][:N]
    x_bpsk = x_bpsk / np.sqrt(np.mean(np.abs(x_bpsk) ** 2)) * carrier
    x_qpsk = x_qpsk / np.sqrt(np.mean(np.abs(x_qpsk) ** 2)) * carrier

    # Collect every true cyclic harmonic inside (-1, 1)
    max_k = int(np.floor((1.0 - 1e-9) / f_sym))
    bpsk_alphas = np.arange(-max_k, max_k + 1) * f_sym
    qpsk_alphas = np.array([-f_sym, 0.0, f_sym])
    zero_alpha = np.array([0.0])

    return {
        "bpsk_clean": (x_bpsk, bpsk_alphas),
        "bpsk_0dB": (x_bpsk + noise(N), bpsk_alphas),
        "qpsk_clean": (x_qpsk, qpsk_alphas),
        "qpsk_0dB": (x_qpsk + noise(N), qpsk_alphas),
        "white": (noise(N), zero_alpha),
    }


def _fam_coherence(x: np.ndarray, Np: int, hop: int, window_1: Any, window_2: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Daniell-normalized FAM coherence via profiles.coherent."""
    return coherent(x, Np, scd="profiles:fam_scd", options={"window_1": window_1, "window_2": window_2, "hop_ratio": hop}, normalization="daniell")


def _off_mask(alphas: np.ndarray, true_alphas: np.ndarray, N: int, radius_bins: float = 3.0) -> np.ndarray:
    """Boolean mask excluding +-radius_bins around every true feature and alpha = 0."""
    mask = np.ones(len(alphas), dtype=bool)
    tol = radius_bins / N
    for a0 in true_alphas:
        mask &= np.abs(alphas - a0) > tol
    return mask


def _true_peak(aa: np.ndarray, pp: np.ndarray, true_alphas: np.ndarray, N: int) -> float:
    """Primary nonzero true-feature CDP peak near +f_sym."""
    pos = true_alphas[true_alphas > 1e-6]
    if len(pos) == 0:
        return float("nan")
    target = float(pos.min())
    d = np.abs(aa - target)
    sel = d <= max(1.0 / N, float(d.min())) + 1e-12
    return float(pp[sel].max())


def _eval_window_task(task: tuple[int, Any, int, int, tuple[int, ...], str, int, int]) -> tuple[int, dict[str, np.ndarray]]:
    """Evaluate all ratios, signals, and trials for one window against the exact L = 1 FAM reference."""
    wi, window, N, Np, ratios, window_2, trials, seed_base = task
    n_s, n_r = len(SIGNALS), len(ratios)
    shape = (n_s, trials, n_r)
    metrics = {
        "off_max_db": np.full(shape, np.nan),
        "local_spike_db": np.full(shape, np.nan),
        "floor_db": np.full(shape, np.nan),
        "true_err_db": np.full(shape, np.nan),
        "plane_diff": np.full(shape, np.nan),
        "plane_rel": np.full(shape, np.nan),
        "ref_off_max": np.full((n_s, trials), np.nan),
    }

    for t in range(trials):
        sigs = draw_signals(N, seed_base + t)
        for si, sname in enumerate(SIGNALS):
            x, true_alphas = sigs[sname]
            C_ref, f_ref, a_ref = _fam_coherence(x, Np, Np, window, window_2)
            aa_r, pp_r = compute_cdp(C_ref, a_ref)
            off_r = _off_mask(aa_r, true_alphas, N)
            ref_off_max = float(pp_r[off_r].max())
            ref_floor = float(np.median(pp_r[off_r]))
            ref_q90 = float(np.percentile(pp_r[off_r], 90))
            ref_true = _true_peak(aa_r, pp_r, true_alphas, N)
            ref_plane_max = float(np.max(np.abs(C_ref)))
            metrics["ref_off_max"][si, t] = ref_off_max

            for ri, r in enumerate(ratios):
                L = Np // r
                if L == 1:
                    metrics["off_max_db"][si, t, ri] = 0.0
                    metrics["local_spike_db"][si, t, ri] = 0.0
                    metrics["floor_db"][si, t, ri] = 0.0
                    metrics["true_err_db"][si, t, ri] = 0.0 if np.isfinite(ref_true) else np.nan
                    metrics["plane_diff"][si, t, ri] = 0.0
                    metrics["plane_rel"][si, t, ri] = 0.0
                    continue
                C, _, a = _fam_coherence(x, Np, r, window, window_2)
                aa, pp = compute_cdp(C, a)
                off = _off_mask(aa, true_alphas, N)

                # Global off-feature CDP peak relative to reference
                metrics["off_max_db"][si, t, ri] = 20.0 * np.log10(max(float(pp[off].max()), 1e-12) / max(ref_off_max, 1e-12))

                # Worst pointwise CDP spike above reference (floored against noiseless stopband zeros)
                if len(aa) == len(aa_r) and np.allclose(aa, aa_r, atol=1e-12):
                    floor_spike = max(ref_q90, 0.5 * ref_off_max, 1e-12)
                    num = np.maximum(pp[off], floor_spike)
                    den = np.maximum(pp_r[off_r], floor_spike)
                    metrics["local_spike_db"][si, t, ri] = float(np.max(20.0 * np.log10(num / den)))
                else:
                    metrics["local_spike_db"][si, t, ri] = metrics["off_max_db"][si, t, ri]

                # Off-feature median floor shift
                metrics["floor_db"][si, t, ri] = 20.0 * np.log10(max(float(np.median(pp[off])), 1e-12) / max(ref_floor, 1e-12))

                # True-peak height ratio
                tp = _true_peak(aa, pp, true_alphas, N)
                if np.isfinite(ref_true) and ref_true > 0:
                    metrics["true_err_db"][si, t, ri] = 20.0 * np.log10(max(tp, 1e-12) / ref_true)

                # Full coherence-plane difference
                diff = float(np.max(np.abs(C - C_ref)))
                metrics["plane_diff"][si, t, ri] = diff
                metrics["plane_rel"][si, t, ri] = diff / max(ref_plane_max, 1e-12)

    return wi, metrics


def run_sweep(
    windows: tuple[Any, ...],
    N: int,
    Np: int,
    ratios: tuple[int, ...],
    *,
    window_2: str = "boxcar",
    trials: int = 3,
    seed_base: int = 100,
    workers: int = 3,
) -> dict[str, Any]:
    """Run one FAM hop sweep across windows with at most `workers` processes."""
    n_w, n_s, n_r = len(windows), len(SIGNALS), len(ratios)
    wm = [window_metrics(w, Np) for w in windows]
    out: dict[str, Any] = {
        "N": N,
        "Np": Np,
        "window_2": window_2,
        "windows": np.array([_window_label(w) for w in windows]),
        "ratios": np.array(ratios, dtype=int),
        "signals": np.array(SIGNALS),
        "trials": trials,
        "null_hw": np.array([m["null_hw"] for m in wm]),
        "w6db": np.array([m["w6db"] for m in wm]),
        "enbw": np.array([m["enbw"] for m in wm]),
        "psl_db": np.array([m["psl_db"] for m in wm]),
    }
    for key in ("off_max_db", "local_spike_db", "floor_db", "true_err_db", "plane_diff", "plane_rel"):
        out[key] = np.full((n_w, n_s, trials, n_r), np.nan)
    out["ref_off_max"] = np.full((n_w, n_s, trials), np.nan)

    tasks = [(i, w, N, Np, ratios, window_2, trials, seed_base) for i, w in enumerate(windows)]
    if workers <= 1:
        for task in tasks:
            wi, res = _eval_window_task(task)
            for k, v in res.items():
                out[k][wi] = v
            print(f"  N={N} Np={Np} g={window_2} [{wi + 1}/{n_w}] {out['windows'][wi]} done", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            for wi, res in pool.map(_eval_window_task, tasks):
                for k, v in res.items():
                    out[k][wi] = v
                print(f"  N={N} Np={Np} g={window_2} [{wi + 1}/{n_w}] {out['windows'][wi]} done", flush=True)
    return out


def measure_fam_resources(Ns: tuple[int, ...] = (4096, 16384), Np: int = 128, hops: tuple[int, ...] = (2, 4, 8, 16)) -> dict[str, Any]:
    """Measure FAM memory, storage, and runtime at Np across candidate hop ratios r = Np / L."""
    options = [{"window_1": "hamming", "window_2": "boxcar", "hop_ratio": r} for r in hops]
    raw = resource_rows("profiles:fam_scd", options, Ns=Ns, normalizations=("daniell",), nps=[Np], max_memory=2000, runs=3, min_time=0.0)
    rows = []
    for rec in raw:
        r = int(json.loads(rec["group"])["hop_ratio"])
        L = max(1, Np // r)
        rows.append((rec["N"], rec["Np"], r, L, rec["peak_mib"], rec["storage_mib"], rec["time_s"]))
        print(f"  resource N={rec['N']} Np={rec['Np']} r={r:2d} (L={L:2d}): {rec['peak_mib']:.1f} MiB, {rec['time_s']*1e3:.1f} ms", flush=True)
    arr = np.array(rows, dtype=float)
    return {
        "N": arr[:, 0].astype(int),
        "Np": arr[:, 1].astype(int),
        "r": arr[:, 2].astype(int),
        "L": arr[:, 3].astype(int),
        "peak_mib": arr[:, 4],
        "storage_mib": arr[:, 5],
        "time_s": arr[:, 6],
    }


def min_passing_ratio(
    data: dict[str, Any],
    *,
    metric: str = "off_max_db",
    threshold_db: float = 1.0,
    signal_subset: tuple[str, ...] = SIGNALS,
) -> np.ndarray:
    """Smallest ratio r = Np / L (largest passing L) that passes across all signals and trials."""
    sigs = list(data["signals"])
    s_idx = [sigs.index(s) for s in signal_subset]
    ratios = np.asarray(data["ratios"], dtype=int)
    order = np.argsort(ratios)
    vals = data[metric][:, s_idx, :, :]
    worst = np.nanmax(vals, axis=(1, 2))
    out = np.full(len(data["windows"]), np.nan)
    for wi in range(len(out)):
        # Require r and every larger tested ratio to stay below threshold
        w_ord = worst[wi, order]
        ok = w_ord <= threshold_db
        for pos in range(len(order)):
            if np.all(ok[pos:]):
                out[wi] = float(ratios[order[pos]])
                break
    return out


def _save_prefixed(path: Path, blocks: dict[str, dict[str, Any]]) -> None:
    """Save multiple sweep dicts into one npz file with prefix keys."""
    flat: dict[str, Any] = {}
    for prefix, d in blocks.items():
        for k, v in d.items():
            flat[f"{prefix}__{k}"] = v
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **flat)


def _load_prefixed(path: Path) -> dict[str, dict[str, Any]]:
    """Load prefixed sweep dicts from an npz file."""
    blocks: dict[str, dict[str, Any]] = {}
    with np.load(path, allow_pickle=True) as z:
        for key in z.files:
            prefix, field = key.split("__", 1)
            val = z[key]
            blocks.setdefault(prefix, {})[field] = val.item() if val.ndim == 0 else val
    return blocks


recommended_hop_ratio = safe_hop


def _merged_rcrit(bfine: dict[str, Any], d64: dict[str, Any], metric: str, thr: float, sigs: tuple[str, ...]) -> np.ndarray:
    """Interpolated continuous r_min crossing `thr` across merged fine and power-of-two grids."""
    s_idx = [list(bfine["signals"]).index(s) for s in sigs]
    out = np.full(len(bfine["windows"]), np.nan)
    for i in range(len(out)):
        pts: dict[int, float] = {}
        for d in (bfine, d64):
            rs = np.asarray(d["ratios"], dtype=int)
            y = np.nanmax(d[metric][i, s_idx, :, :], axis=(0, 1))
            for r, v in zip(rs, y):
                pts[int(r)] = max(pts.get(int(r), -1e9), float(v))
        rs_s = np.array(sorted(pts), dtype=float)
        ys_s = np.array([pts[int(r)] for r in rs_s])
        bad = np.flatnonzero(ys_s > thr)
        if len(bad) == 0:
            out[i] = rs_s[0]
        elif bad[-1] < len(rs_s) - 1:
            j = int(bad[-1])
            t = (ys_s[j] - thr) / max(ys_s[j] - ys_s[j + 1], 1e-12)
            out[i] = rs_s[j] + t * (rs_s[j + 1] - rs_s[j])
    return out


def make_figures(results_dir: Path = RESULTS) -> None:
    """Build boundary, CDP, and coherence-plane figures from saved sweep results."""
    b4096 = _load_prefixed(results_dir / "hop_judge_4096.npz")
    bfine = _load_prefixed(results_dir / "hop_judge_fine.npz")["n3600_np60"]
    d64 = b4096["np64"]

    w_names = list(bfine["windows"])
    wspecs = [n if not n.startswith("kaiser(") else ("kaiser", float(n[7:-1])) for n in w_names]
    w6 = bfine["w6db"]
    w25 = np.array([window_metrics(w, 64)["w25_env"] for w in wspecs])

    # Continuous crossings from merged N=3600 (Np=60) and N=4096 (Np=64) sweeps
    rc_cdp_noisy = _merged_rcrit(bfine, d64, "off_max_db", 1.0, NOISY_SIGNALS)
    rc_plane = _merged_rcrit(bfine, d64, "plane_diff", 0.05, NOISY_SIGNALS)

    kaiser_idx = [w_names.index("boxcar")] + [w_names.index(f"kaiser({b})") for b in KAISER_BETAS if b > 0]
    taper_idx = [i for i in range(len(w_names)) if bfine["psl_db"][i] <= -30.0]
    c_w6_cdp = float(np.sum(w6[taper_idx] * rc_cdp_noisy[taper_idx]) / np.sum(w6[taper_idx] ** 2))
    c_w6_plane = float(np.sum(w6[taper_idx] * rc_plane[taper_idx]) / np.sum(w6[taper_idx] ** 2))

    # Figure 1: L_max/Np vs 6 dB width (left) and -25 dB envelope width (right)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), sharey=True)
    std_colors = {
        "boxcar": "#9467bd",
        "hann": "#1f77b4",
        "hamming": "#ff7f0e",
        "blackman": "#2ca02c",
        "blackmanharris": "#d62728",
        "nuttall": "#8c564b",
        "flattop": "#17becf",
    }

    # Left panel: 6 dB full width
    ax1.plot(w6[kaiser_idx], 1.0 / rc_cdp_noisy[kaiser_idx], "o--", color="#4c78a8", linewidth=1.6, label="Kaiser: 1 dB CDP (0 dB + white)")
    ok_p = [i for i in kaiser_idx if np.isfinite(rc_plane[i])]
    ax1.plot(w6[ok_p], 1.0 / rc_plane[ok_p], "s-", color="#e45756", linewidth=1.8, label="Kaiser: |C_L - C_1| <= 0.05 (noisy)")
    xs1 = np.linspace(1.2, 4.8, 200)
    ax1.plot(xs1, 1.0 / (c_w6_cdp * xs1), ":", color="#4c78a8", linewidth=1.4, label=f"Fit (CDP): L/Np = 1 / ({c_w6_cdp:.2f} W_6dB)")
    ax1.plot(xs1, 1.0 / (c_w6_plane * xs1), "-.", color="#e45756", linewidth=1.4, label=f"Fit (plane): L/Np = 1 / ({c_w6_plane:.2f} W_6dB)")
    offsets1 = {
        "hann": (2, 26),
        "hamming": (-50, -17),
        "blackman": (-28, -19),
        "blackmanharris": (12, 22),
        "nuttall": (-26, -19),
        "flattop": (-24, 14),
    }
    for sname in STANDARD_WINDOWS:
        i = w_names.index(sname)
        yval = 1.0 / rc_plane[i] if np.isfinite(rc_plane[i]) else 1.0 / 16.0
        ax1.scatter([w6[i]], [yval], marker="D", s=64, color=std_colors[sname], edgecolors="black", linewidths=0.7, zorder=6)
        if sname == "boxcar":
            ax1.annotate(
                "boxcar (sidelobes)",
                xy=(w6[i], yval),
                xytext=(1.70, 1.0 / 16.0),
                fontsize=8.0,
                va="center",
                arrowprops=dict(arrowstyle="->", color="0.35", lw=0.8),
            )
        else:
            arrow = dict(arrowstyle="-", color="0.45", lw=0.7) if sname in ("hann", "blackmanharris") else None
            ax1.annotate(sname, (w6[i], yval), xytext=offsets1[sname], textcoords="offset points", fontsize=8.0, arrowprops=arrow)

    # Right panel: -25 dB envelope width unifies mainlobe and sidelobes
    k_main = [w_names.index(f"kaiser({b})") for b in KAISER_BETAS if b >= 4]
    k_side = [w_names.index("boxcar")] + [w_names.index(f"kaiser({b})") for b in KAISER_BETAS if 0 < b < 4]
    ax2.plot(w25[k_main], 1.0 / rc_cdp_noisy[k_main], "o--", color="#4c78a8", linewidth=1.6, label="Kaiser beta>=4: 1 dB CDP")
    ax2.plot(w25[k_main], 1.0 / rc_plane[k_main], "s-", color="#e45756", linewidth=1.8, label="Kaiser beta>=4: |C_L - C_1| <= 0.05")
    ax2.scatter(w25[k_side], 1.0 / rc_cdp_noisy[k_side], marker="o", facecolors="none", edgecolors="#4c78a8", s=44, linewidths=1.3, label="Kaiser beta<=3 (sidelobe branch)")
    ok_ks = [i for i in k_side if np.isfinite(rc_plane[i])]
    ax2.scatter(w25[ok_ks], 1.0 / rc_plane[ok_ks], marker="s", facecolors="none", edgecolors="#e45756", s=44, linewidths=1.3)
    xs2 = np.linspace(2.5, 12.0, 300)
    ax2.plot(xs2, 1.0 / xs2, ":", color="0.25", linewidth=1.5, label="Boundary: L/Np = 1 / W_-25dB")
    rec_step = [1.0 / (2 ** int(np.ceil(np.log2(max(1.0, 1.05 * x))))) for x in xs2]
    ax2.step(xs2, rec_step, where="post", color="#2ca02c", linewidth=1.9, label="Recommended: next_pow2(1.05 W_-25dB)")
    offsets2 = {
        "boxcar": (-42, 12),
        "hann": (8, 28),
        "hamming": (-48, -17),
        "blackman": (-28, -19),
        "blackmanharris": (14, 24),
        "nuttall": (-26, -19),
        "flattop": (10, 12),
    }
    for sname in STANDARD_WINDOWS:
        i = w_names.index(sname)
        yval = 1.0 / rc_plane[i] if np.isfinite(rc_plane[i]) else 1.0 / 16.0
        ax2.scatter([w25[i]], [yval], marker="D", s=64, color=std_colors[sname], edgecolors="black", linewidths=0.7, zorder=6)
        arrow = dict(arrowstyle="-", color="0.45", lw=0.7) if sname in ("hann", "blackmanharris") else None
        ax2.annotate(sname, (w25[i], yval), xytext=offsets2[sname], textcoords="offset points", fontsize=8.0, arrowprops=arrow)

    for ax, xlabel in (
        (ax1, "6 dB mainlobe full width W_6dB (bins of 1/Np)"),
        (ax2, "-25 dB envelope full width W_-25dB (bins of 1/Np)"),
    ):
        for r_line in (2, 4, 8, 16, 32):
            ax.axhline(1.0 / r_line, color="0.86", linewidth=0.8, zorder=0)
        ax.set_yscale("log", base=2)
        ax.set_yticks([1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2], ["Np/32", "Np/16", "Np/8", "Np/4", "Np/2"])
        ax.set_ylim(1 / 36, 0.65)
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.25, axis="x")
        ax.legend(fontsize=7.9, loc="lower left")

    ax1.set_ylabel("Largest safe hop L_max / Np")
    fig.suptitle("FAM aliasing-free hop boundary vs window width (merged N=3600/Np=60 and N=4096/Np=64)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(results_dir / "hop_judge_boundary.png", dpi=150)
    plt.close(fig)

    # Figure 2: CDPs either side of the boundary (hamming, blackmanharris, flattop, boxcar)
    N_fig, Np_fig = 4096, 64
    sigs_h = draw_signals(N_fig, 103)
    sigs_0 = draw_signals(N_fig, 100)
    sigs_16 = draw_signals(16384, 601)

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 6.8), sharex=True)
    panels = [
        ("hamming", (2, 4), sigs_h["qpsk_0dB"], "Hamming on SRRC 0.35 QPSK (0 dB, N=4096): r=2 fails, r=4 passes"),
        ("blackmanharris", (2, 4, 8), sigs_0["qpsk_0dB"], "Blackman-Harris on SRRC 0.35 QPSK (0 dB, N=4096): r=2 fails, r=8 matches L=1"),
        ("flattop", (4, 8), sigs_0["qpsk_0dB"], "Flattop on SRRC 0.35 QPSK (0 dB, N=4096): r=4 fails, r=8 passes"),
        ("boxcar", (4, 8, 16), sigs_16["bpsk_0dB"], "Boxcar on rect BPSK (0 dB, N=16384): r=4 fails, r=16 matches L=1"),
    ]
    for ax, (win, r_list, (sig, trues), title) in zip(axes.ravel(), panels):
        C1, _, a1 = _fam_coherence(sig, Np_fig, Np_fig, win, "boxcar")
        aa1, pp1 = compute_cdp(C1, a1)
        m1 = (aa1 >= 0.01) & (aa1 <= 0.35)
        ax.plot(aa1[m1], pp1[m1], color="black", linewidth=1.6, label="Reference (L=1)", zorder=4)
        for r, col, ls in zip(r_list, ("#e45756", "#4c78a8", "#2ca02c"), ("-", "--", ":")):
            L = Np_fig // r
            CL, _, aL = _fam_coherence(sig, Np_fig, r, win, "boxcar")
            aaL, ppL = compute_cdp(CL, aL)
            mL = (aaL >= 0.01) & (aaL <= 0.35)
            ax.plot(aaL[mL], ppL[mL], color=col, linestyle=ls, linewidth=1.15, alpha=0.9, label=f"L = Np/{r} (L={L})")
        for a0 in trues:
            if 0.01 <= a0 <= 0.35:
                ax.axvline(a0, color="0.5", linestyle=":", linewidth=0.9)
        ax.set_title(title, fontsize=9.4)
        ax.set_ylabel("max_f |C(f, alpha)|")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="upper right")
    axes[1, 0].set_xlabel("Cycle frequency alpha")
    axes[1, 1].set_xlabel("Cycle frequency alpha")
    fig.suptitle(f"Cyclic Domain Profiles across FAM hop boundaries (Np={Np_fig}, Daniell)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(results_dir / "hop_judge_cdp.png", dpi=150)
    plt.close(fig)

    # Figure 3: 2D coherence plane showing false aliased ridges for flattop at L = Np/4 vs L = Np/8
    sig_q, trues_q = sigs_0["qpsk_0dB"]
    f_sym = float(trues_q[trues_q > 0][0])
    C_bad, f_b, a_b = _fam_coherence(sig_q, Np_fig, 4, "flattop", "boxcar")
    C_ok, f_o, a_o = _fam_coherence(sig_q, Np_fig, 8, "flattop", "boxcar")
    C_ref, _, _ = _fam_coherence(sig_q, Np_fig, Np_fig, "flattop", "boxcar")

    def _bin_plane(C: np.ndarray, f_arr: np.ndarray, a_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project FAM samples onto native-width f bins and fine alpha bins for plotting."""
        f_edges = np.linspace(-0.35, 0.35, 45)
        a_edges = np.linspace(-0.22, 0.22, 177)
        grid = np.zeros((len(a_edges) - 1, len(f_edges) - 1))
        m = (f_arr >= -0.35) & (f_arr < 0.35) & (a_arr >= -0.22) & (a_arr < 0.22)
        fi = np.searchsorted(f_edges, f_arr[m]) - 1
        ai = np.searchsorted(a_edges, a_arr[m]) - 1
        ok = (fi >= 0) & (fi < grid.shape[1]) & (ai >= 0) & (ai < grid.shape[0])
        np.maximum.at(grid, (ai[ok], fi[ok]), np.abs(C[m])[ok])
        return grid, f_edges, a_edges

    g_bad, fe, ae = _bin_plane(C_bad, f_b, a_b)
    g_ok, _, _ = _bin_plane(C_ok, f_o, a_o)
    g_diff, _, _ = _bin_plane(C_bad - C_ref, f_b, a_b)

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.6), sharey=True, gridspec_kw={"wspace": 0.14})
    extent = [fe[0], fe[-1], ae[0], ae[-1]]
    titles = [
        "Flattop L = Np/4 (L=16)\nFalse ridges at +-1/L and alpha +- 1/L",
        "Flattop L = Np/8 (L=8)\nMatches L = 1 reference",
        "Difference |C(L=16) - C(L=1)|\nIsolated decimation aliasing",
    ]
    for ax, img, title in zip(axes, (g_bad, g_ok, g_diff), titles):
        im = ax.imshow(img, origin="lower", aspect="auto", extent=extent, cmap="inferno", vmin=0.0, vmax=0.85)
        ax.axhline(f_sym, color="#56b4e9", linestyle=":", linewidth=1.0)
        ax.axhline(-f_sym, color="#56b4e9", linestyle=":", linewidth=1.0)
        ax.set_xlabel("Spectral frequency f")
        ax.set_title(title, fontsize=9.8)

    # Annotate false alias ridges cleanly inside panel 1
    for a_alias, lbl, y_off in ((1 / 16, "+1/L alias", 0.02), (f_sym + 1 / 16, "alpha + 1/L", 0.025)):
        axes[0].annotate(
            lbl,
            xy=(0.05, a_alias),
            xytext=(0.13, a_alias + y_off),
            color="white",
            fontsize=8.3,
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="white", lw=1.0),
        )
    axes[0].set_ylabel("Cycle frequency alpha")
    fig.colorbar(im, ax=axes, shrink=0.88, pad=0.02, label="|C(f, alpha)|")
    fig.suptitle(f"Coherence-plane aliasing for flattop (SRRC 0.35 QPSK, 0 dB, N={N_fig}, Np={Np_fig})", fontsize=11.5, y=1.01)
    fig.savefig(results_dir / "hop_judge_plane.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figures in {results_dir} (c_w6_cdp={c_w6_cdp:.3f}, c_w6_plane={c_w6_plane:.3f})")


def print_summary(results_dir: Path = RESULTS) -> None:
    """Print full boundary, threshold-sensitivity, spot-check, and resource-savings summary."""
    b4096 = _load_prefixed(results_dir / "hop_judge_4096.npz")
    bfine = _load_prefixed(results_dir / "hop_judge_fine.npz")["n3600_np60"]
    b16384 = _load_prefixed(results_dir / "hop_judge_16384.npz")["n16384_np64"]
    bres = _load_prefixed(results_dir / "hop_judge_resources.npz")["fam_np128"]

    d64, d32, d128, dham = b4096["np64"], b4096["np32"], b4096["np128"], b4096["np64_hamming"]

    print("\n=== 1. Window metrics and min passing r = Np/L (1 dB off_max_db) ===")
    r_fine_all = min_passing_ratio(bfine, metric="off_max_db", threshold_db=1.0, signal_subset=SIGNALS)
    r_fine_noisy = min_passing_ratio(bfine, metric="off_max_db", threshold_db=1.0, signal_subset=NOISY_SIGNALS)
    r64_all = min_passing_ratio(d64, metric="off_max_db", threshold_db=1.0, signal_subset=SIGNALS)
    r64_noisy = min_passing_ratio(d64, metric="off_max_db", threshold_db=1.0, signal_subset=NOISY_SIGNALS)
    r64_loc = min_passing_ratio(d64, metric="local_spike_db", threshold_db=1.0, signal_subset=SIGNALS)
    r32_all = min_passing_ratio(d32, metric="off_max_db", threshold_db=1.0, signal_subset=SIGNALS)
    r128_all = min_passing_ratio(d128, metric="off_max_db", threshold_db=1.0, signal_subset=SIGNALS)
    rham_all = min_passing_ratio(dham, metric="off_max_db", threshold_db=1.0, signal_subset=SIGNALS)

    hdr = f"{'window':16s} {'nhw':>4s} {'w6':>4s} {'w25':>5s} {'psl':>5s} | {'fineN':>5s} {'fineA':>5s} | {'64N':>4s} {'64A':>4s} {'64L':>4s} {'32A':>4s} {'128A':>4s} {'16kN':>4s} {'gHam':>4s} | {'rec':>4s}"
    print(hdr)
    r16k_noisy = min_passing_ratio(b16384, metric="off_max_db", threshold_db=1.0, signal_subset=NOISY_SIGNALS)
    w64 = list(d64["windows"])
    w128 = list(d128["windows"])
    w16k = list(b16384["windows"])
    wham = list(dham["windows"])
    fmt = lambda v: "fail" if np.isnan(v) else f"{int(v):4d}"
    for i, name in enumerate(w64):
        wspec = name if not name.startswith("kaiser(") else ("kaiser", float(name[7:-1]))
        v128 = r128_all[w128.index(name)] if name in w128 else np.nan
        v16k = r16k_noisy[w16k.index(name)] if name in w16k else np.nan
        vham = rham_all[wham.index(name)] if name in wham else np.nan
        w25_val = window_metrics(wspec, 64)["w25_env"]
        rec_r = recommended_hop_ratio(wspec, 64)
        print(
            f"{name:16s} {d64['null_hw'][i]:4.2f} {d64['w6db'][i]:4.2f} {w25_val:5.2f} {d64['psl_db'][i]:5.1f} | "
            f"{fmt(r_fine_noisy[i]):>5s} {fmt(r_fine_all[i]):>5s} | "
            f"{fmt(r64_noisy[i])} {fmt(r64_all[i])} {fmt(r64_loc[i])} {fmt(r32_all[i])} "
            f"{fmt(v128) if name in w128 else '   -'} {fmt(v16k) if name in w16k else '   -'} "
            f"{fmt(vham) if name in wham else '   -'} | {rec_r:4d}"
        )

    print("\n=== 2. Threshold sensitivity at N=4096, Np=64 (standard windows, all signals) ===")
    for metric in ("off_max_db", "local_spike_db"):
        for thr in (0.5, 1.0, 2.0, 3.0):
            r_thr = min_passing_ratio(d64, metric=metric, threshold_db=thr, signal_subset=SIGNALS)
            row = " ".join(f"{name[:6]}:{fmt(r_thr[w64.index(name)]).strip()}" for name in STANDARD_WINDOWS)
            print(f"  {metric:14s} <= {thr:3.1f} dB: {row}")

    print("\n=== 3. FAM resource measurements at Np=128 (Daniell) ===")
    for i in range(len(bres["N"])):
        print(
            f"  N={bres['N'][i]:5d} r={bres['r'][i]:2d} (L={bres['L'][i]:2d}): "
            f"peak={bres['peak_mib'][i]:6.1f} MiB, storage={bres['storage_mib'][i]:5.1f} MiB, "
            f"time={bres['time_s'][i]*1e3:6.1f} ms"
        )


def main(argv: list[str] | None = None) -> int:
    """Run FAM hop sweeps, resource checks, and figure generation."""
    parser = argparse.ArgumentParser(description="Find largest safe FAM hop L vs a(n) mainlobe width.")
    parser.add_argument("--workers", type=int, default=3, help="Max worker processes (at most 3).")
    parser.add_argument("--plot-only", action="store_true", help="Rebuild figures and summary from saved npz.")
    args = parser.parse_args(argv)
    workers = max(1, min(3, args.workers))

    if not args.plot_only:
        print("Running primary N=4096 sweeps...", flush=True)
        d64 = run_sweep(ALL_WINDOWS, 4096, 64, (1, 2, 4, 8, 16, 32), trials=5, seed_base=100, workers=workers)
        d32 = run_sweep(ALL_WINDOWS, 4096, 32, (1, 2, 4, 8, 16), trials=3, seed_base=200, workers=workers)
        d128 = run_sweep(NP128_WINDOWS, 4096, 128, (1, 2, 4, 8, 16, 32), trials=3, seed_base=300, workers=workers)
        dham = run_sweep(STANDARD_WINDOWS, 4096, 64, (1, 2, 4, 8, 16, 32), window_2="hamming", trials=3, seed_base=400, workers=workers)
        _save_prefixed(RESULTS / "hop_judge_4096.npz", {"np64": d64, "np32": d32, "np128": d128, "np64_hamming": dham})

        print("Running continuous-ratio N=3600 Np=60 sweep...", flush=True)
        dfine = run_sweep(ALL_WINDOWS, 3600, 60, (1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30), trials=3, seed_base=500, workers=workers)
        _save_prefixed(RESULTS / "hop_judge_fine.npz", {"n3600_np60": dfine})

        print("Running N=16384 spot check...", flush=True)
        d16k = run_sweep(STANDARD_WINDOWS, 16384, 64, (1, 2, 4, 8, 16), trials=2, seed_base=600, workers=min(2, workers))
        _save_prefixed(RESULTS / "hop_judge_16384.npz", {"n16384_np64": d16k})

        print("Measuring FAM Np=128 resources...", flush=True)
        res = measure_fam_resources(Ns=(4096, 16384), Np=128, hops=(2, 4, 8, 16))
        _save_prefixed(RESULTS / "hop_judge_resources.npz", {"fam_np128": res})

    print_summary(RESULTS)
    make_figures(RESULTS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
