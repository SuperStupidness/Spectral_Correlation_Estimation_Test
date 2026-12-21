"""Benchmarks of new_algorithm.py (arguments: speed, memory, validation, leakage, roc, pareto, figures, --smoke)."""
import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import sys
import time
import tracemalloc
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "new_algorithm"), str(ROOT), str(ROOT / "experiments")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import scf_test.tests as test
from new_algorithm import fast_scp, faster_sc, zfam, zssca
from revision_runs import CFO, SAMPLES_PER_SYMBOL, SNRS, leakage_region
from revision_summary import auc
from scf_test.algorithm import fam, fam_flattop, fast_sc_wrapper, ssca, ssca_flattop
from scf_test.fsk import create_cpfsk_signal, create_gmsk_signal
from scf_test.psk import create_rect_bpsk_signal, create_srrc_bpsk_signal, create_srrc_qpsk_signal

OUT = Path(__file__).resolve().parent / "results"
SEED = 2026
ZOOM = 64  # cycle frequencies computed by the zoom estimators


def zoom_band(target, N):
    first = round(target * N) - ZOOM // 2
    return first / N, (first + ZOOM) / N


def zoom_ssca(x, Np, target, **kwargs):
    return zssca(x, Np=Np, alpha_range=zoom_band(target, len(x)), n_nu=Np, n_alpha=ZOOM, **kwargs)


def zoom_fam(x, Np, target, **kwargs):
    return zfam(x, (-0.5, 0.5), zoom_band(target, len(x)), Np=Np, n_f=Np, n_alpha=ZOOM, **kwargs)


FLAT = dict(window_1="flattop", window_2="boxcar")
# name: (function of x, Np, target, conjugate, coherence), label, colour, marker. FAM hops Np/8 with flattop, not Np/4
ESTIMATORS = {
    "ssca": (lambda x, Np, target, **k: ssca(x, Np=Np, **k), "SSCA", "blue", "x"),
    "ssca_flattop": (lambda x, Np, target, **k: ssca_flattop(x, Np=Np, **k), "SSCA flattop", "green", "^"),
    "fam": (lambda x, Np, target, **k: fam(x, Np=Np, L=Np // 4, **k), "FAM", "red", "o"),
    "fam_flattop": (lambda x, Np, target, **k: fam_flattop(x, Np=Np, L=Np // 8, **k), "FAM flattop", "orange", "s"),
    "fastsc": (lambda x, Np, target, conjugate=False, **k: fast_sc_wrapper(x, Np=Np, builtin_coherence=False, **k),
               "FastSC (Welch coherence)", "brown", "."),
    "faster_sc": (lambda x, Np, target, **k: faster_sc(x, Np=Np, **k), "FasterSC", "black", "D"),
    "faster_sc_flattop": (lambda x, Np, target, **k: faster_sc(x, Np=Np, window="flattop", **k), "FasterSC flattop", "grey", "d"),
    "fast_scp": (lambda x, Np, target, **k: fast_scp(x, Np=Np, **k), "FastSCP", "magenta", "v"),
    "zssca": (zoom_ssca, "Zoom SSCA", "deepskyblue", "P"),
    "zssca_flattop": (lambda *a, **k: zoom_ssca(*a, **FLAT, **k), "Zoom SSCA flattop", "teal", "p"),
    "zfam": (zoom_fam, "Zoom FAM", "purple", "*"),
    "zfam_flattop": (lambda x, Np, target, **k: zoom_fam(x, Np, target, L=max(1, Np // 8), **FLAT, **k), "Zoom FAM flattop", "olive", "h"),
    # Leakage only: block shift of 2, so that the Dirichlet kernel is used. At alpha_max = 0.5 FasterSC is the SSCA
    "faster_sc_amax0.2": (lambda x, Np, target, **k: faster_sc(x, Np=Np, alpha_max=0.2, **k), "FasterSC, alpha_max 0.2", "black", "1"),
}
# Part of the plane computed, for the speed and memory figures. The others compute all of it
SCOPE = {"zssca": " (64 alphas)", "zfam": " (64 alphas)", "zfam_flattop": " (64 alphas)", "fastsc": " (f, alpha >= 0)",
         "fastsc amax=0.05": " (f, alpha >= 0)"}
NEW = ("faster_sc", "fast_scp", "zssca", "zfam")


def allowed(name, Np, conjugate, kind="roc"):
    if name == "faster_sc_amax0.2":
        return kind == "leakage"
    return name != "fastsc" or (not conjugate and Np <= 64)  # no conjugate SCD; time grows with Np^2


def rng_for(*key):
    return np.random.default_rng([SEED, zlib.crc32(repr(key).encode())])


def save(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with open(partial, "wb") as file:
        np.savez(file, **arrays)
    os.replace(partial, path)


def log(message):
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%H:%M:%S')}  {message}"
    print(line, flush=True)
    with open(OUT / "log.txt", "a") as file:
        file.write(line + "\n")


def roc_signals(N, conjugate, rng):
    """The three signals of the robustness test and the cycle frequency looked for in each (revision_runs.roc_job)."""
    symbols = N // 8
    bpsk = test.add_cfo(create_rect_bpsk_signal(symbols, SAMPLES_PER_SYMBOL, rng=rng), CFO)
    if conjugate:
        msk = create_cpfsk_signal(symbols, SAMPLES_PER_SYMBOL, modulation_index=0.5, f_carrier=CFO, rng=rng)[0]
        srrc = test.add_cfo(create_srrc_bpsk_signal(symbols, SAMPLES_PER_SYMBOL, 21, 0.1, rng=rng), CFO)
        return (("bpsk", bpsk, 2*CFO + 4/SAMPLES_PER_SYMBOL), ("msk", msk, CFO + 2/SAMPLES_PER_SYMBOL),
                ("srrc_bpsk", srrc, 2*CFO + 1/SAMPLES_PER_SYMBOL))
    qpsk = test.add_cfo(create_srrc_qpsk_signal(symbols, SAMPLES_PER_SYMBOL, 21, 0.1, rng=rng), CFO)
    gmsk = create_gmsk_signal(symbols, SAMPLES_PER_SYMBOL, f_carrier=CFO, BT=0.3, gauss_filter_span=21, rng=rng)[0]
    return (("bpsk", bpsk, 4/SAMPLES_PER_SYMBOL), ("qpsk", qpsk, 1/SAMPLES_PER_SYMBOL),
            ("gmsk", gmsk, 1/SAMPLES_PER_SYMBOL))


def roc(name, Np, N, snr, conjugate, trials):
    func = ESTIMATORS[name][0]
    rng = rng_for("roc", N, snr, conjugate)
    statistic = np.zeros((3, 2, trials))  # signal, [present, absent], trial
    slices = {}
    for j in range(2 * trials):
        for s, (_, clean, target) in enumerate(roc_signals(N, conjugate, rng)):
            noisy = test.add_awgn_snr(clean, desired_snr=snr, rng=rng)
            x = (noisy if j % 2 == 0 else noisy - clean)[:N]
            coherence, _, alpha = func(x, Np, target, conjugate=conjugate, coherence=True)
            if s not in slices:  # the grid is the same on every call
                slices[s] = np.flatnonzero(np.abs(alpha - target) <= 1 / (2 * N) + 1e-12)
                assert len(slices[s]), f"{name}: no output at alpha = {target}"
            statistic[s, j % 2, j // 2] = np.abs(coherence.ravel()[slices[s]]).max()
    return {"statistic": statistic}


def leakage(name, Np, N, snr, conjugate, trials):
    """Mean SCD magnitude between the strongest cycle frequency and the next (tests.window_test). Full plane only."""
    func = ESTIMATORS[name][0]
    rng = rng_for("leakage", N, snr, conjugate)
    per_run, region = np.zeros(trials), None
    for j in range(trials):
        bpsk = test.add_cfo(create_rect_bpsk_signal(N // 8, SAMPLES_PER_SYMBOL, rng=rng), CFO)
        x = test.add_awgn_snr(bpsk, desired_snr=snr, rng=rng)[:N]
        scd, _, alpha = func(x, Np, 0.1, conjugate=conjugate)
        if region is None:
            region = leakage_region(alpha, N, conjugate)
        per_run[j] = np.abs(scd).ravel()[region].mean()
    return {"per_run": per_run}


def validation(name, Np, conjugate, trials, max_log_2):
    rmse = []
    for k in range(trials):
        magnitude, _, complex_values = test.validation_test(
            lambda x, Np, conjugate, **_: ESTIMATORS[name][0](x, Np, 0.1, conjugate=conjugate), Np=Np,
            max_log_2=max_log_2, conjugate=conjugate, alpha_max=0.5, plot=False, save=False,
            rng=rng_for("validation", conjugate, k), complex_rmse=True)
        rmse.append((magnitude, complex_values))
    return {"rmse": np.array(rmse)}  # trial, [magnitude, complex], signal length


def run(kind, name, function, *settings):
    path = OUT / kind / ("_".join([name, *map(str, settings)]) + ".npz")
    if path.exists():
        return
    start = time.perf_counter()
    try:
        result = function(name, *settings)
    except Exception as error:
        log(f"{kind} {path.stem}: FAILED {error!r}")
        return
    save(path, **result)
    log(f"{kind} {path.stem}: {time.perf_counter() - start:.0f} s")


FULL = [name for name in ESTIMATORS if not name.startswith("z")]


def jobs(kind, smoke):
    """Every job of one kind, the most useful first."""
    if kind == "roc":
        for conjugate in (False, True):
            for snr in SNRS:
                for name in ESTIMATORS:
                    if allowed(name, 64, conjugate):
                        run("roc", name, roc, 64, 1024 if smoke else 4096, snr, conjugate, 3 if smoke else 500)
    elif kind == "pareto":
        for Np in (32, 128, 16, 256, 8):
            for snr in SNRS:
                for name in ESTIMATORS:
                    if allowed(name, Np, False):
                        run("roc", name, roc, Np, 1024 if smoke else 4096, snr, False, 3 if smoke else 500)
    elif kind == "leakage":
        for conjugate in (False, True):
            for snr in (0, 30):
                for N in (1024,) if smoke else (1024, 4096, 16384):
                    for name in FULL:
                        if allowed(name, 64, conjugate, "leakage"):
                            run("leakage", name, leakage, 64, N, snr, conjugate, 3 if smoke else 100)
    elif kind == "validation":
        # Np = 512 is the default of validation_test. The longest signals, 2^15 and 2^18, need about 2 GB
        for Np, max_log_2 in ((512, 16), (64, 19)):
            for conjugate in (False, True):
                for name in FULL:
                    if name != "fastsc":
                        run("validation", name, validation, Np, conjugate, 1 if smoke else 20, 12 if smoke else max_log_2)
            # FastSC takes minutes per trial at Np = 512, so it has the first 5 of the trials there
            run("validation", "fastsc", validation, Np, False, 1 if smoke else 5 if Np > 64 else 20, 12 if smoke else max_log_2)


def measure(kind, smoke):
    """Minimum run time, or peak traced memory, of one call against N and Np. The zooms are around alpha = 0.1."""
    cases = [(64, N) for N in (1024, 2048, 4096, 8192, 16384, 32768)] + [(Np, 4096) for Np in (8, 16, 32, 128, 256)]
    rows = []
    functions = {name: ESTIMATORS[name][0] for name in ESTIMATORS if name not in ("zssca_flattop", "faster_sc_amax0.2")}
    functions["faster_sc amax=0.05"] = lambda x, Np, target: faster_sc(x, Np=Np, alpha_max=0.05)
    functions["fastsc amax=0.05"] = lambda x, Np, target: fast_sc_wrapper(x, Np=Np, alpha_max=0.05)
    functions["fast_scp 64 alphas"] = lambda x, Np, target: fast_scp(x, Np=Np, alpha_range=zoom_band(target, len(x)))
    functions["zssca full plane"] = lambda x, Np, target: zssca(x, Np=Np)
    for Np, N in cases[:2] if smoke else cases:
        rng = np.random.default_rng(0)
        x = rng.uniform(-1, 1, N) + 1j * rng.uniform(-1, 1, N)
        for name, func in functions.items():
            if name.startswith("fastsc") and Np**2 * N > 64**2 * 32768:
                continue
            func(x, Np, 0.1)  # plans and caches
            if kind == "memory":
                tracemalloc.start()
                func(x, Np, 0.1)
                value, calls = tracemalloc.get_traced_memory()[1] / 2**20, 1
                tracemalloc.stop()
            else:
                times, begin = [], time.perf_counter()
                while len(times) < 5 or (time.perf_counter() - begin < 2 and len(times) < 200):
                    start = time.perf_counter()
                    func(x, Np, 0.1)
                    times.append(time.perf_counter() - start)
                value, calls = min(times) * 1e3, len(times)
            rows.append({"estimator": name, "Np": Np, "N": N, "value": value, "calls": calls})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"{kind}.csv", index=False)
    log(f"{kind} done")


def load(kind, columns):
    rows = []
    for path in sorted((OUT / kind).glob("*.npz")):
        name = next(n for n in sorted(ESTIMATORS, key=len, reverse=True) if path.stem.startswith(n + "_"))
        settings = dict(zip(columns, path.stem[len(name) + 1:].split("_")))
        rows.append({"estimator": name, **settings, "data": np.load(path)})
    return rows


def figures():
    # Robustness: mean AUC over the three signals, with the standard error from splitting the trials in 10
    rows = []
    for r in load("roc", ("Np", "N", "snr", "conjugate", "trials")):
        s = r.pop("data")["statistic"]
        parts = np.array_split(np.arange(s.shape[2]), min(10, s.shape[2]))
        groups = [np.mean([auc(q[0][p], q[1][p]) for q in s]) for p in parts]
        each = [auc(q[0], q[1]) for q in s]
        rows.append(r | {"mean_auc": np.mean(each), "standard_error": np.std(groups, ddof=1) / len(parts)**0.5,
                         "auc_1": each[0], "auc_2": each[1], "auc_3": each[2]})
    if rows:
        table = pd.DataFrame(rows).astype({"Np": int, "N": int, "snr": int})
        table.to_csv(OUT / "roc.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
        for ax, conjugate in zip(axes, ("False", "True")):
            for name, (_, label, color, marker) in ESTIMATORS.items():
                t = table[(table.estimator == name) & (table.conjugate == conjugate) & (table.Np == 64)].sort_values("snr")
                if len(t):
                    ax.errorbar(t.snr, t.mean_auc, t.standard_error, label=label, color=color, marker=marker, capsize=2,
                                linestyle="-" if name.startswith(NEW) else "--", linewidth=1)
            ax.invert_xaxis(); ax.set_xlabel("SNR (dB)"); ax.set_title("conjugate" if conjugate == "True" else "non-conjugate")
        axes[0].set_ylabel("Mean AUC"); axes[0].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(OUT / "roc.png", dpi=150); plt.close(fig)

        if (OUT / "speed.csv").exists():
            speed = pd.read_csv(OUT / "speed.csv").set_index(["estimator", "Np", "N"])["value"]
            fig, ax = plt.subplots(figsize=(10, 6))
            t = table[table.conjugate == "False"].groupby(["estimator", "Np", "N"]).filter(lambda g: len(g) == 3)
            score = t.groupby(["estimator", "Np", "N"]).mean_auc.mean()
            for name, (_, label, color, marker) in ESTIMATORS.items():
                timed = {"zssca_flattop": "zssca"}.get(name, name)  # same work
                points = [(speed[(timed, Np, N)], s, Np) for (n, Np, N), s in score.items()
                          if n == name and (timed, Np, N) in speed.index]
                if points:
                    ax.scatter([p[0] for p in points], [p[1] for p in points], color=color, marker=marker, label=label)
                    for p in points:
                        ax.annotate(p[2], p[:2], fontsize=6, xytext=(3, 3), textcoords="offset points")
            ax.set_xscale("log"); ax.set_xlabel("Time of one call (ms); zooms: 64 cycle frequencies only")
            ax.set_ylabel("Mean AUC, three signals and three SNRs"); ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
            fig.tight_layout(); fig.savefig(OUT / "pareto.png", dpi=150); plt.close(fig)

    rows = [{k: v for k, v in r.items() if k != "data"} | {"median": np.median(r["data"]["per_run"]),
             "mean": r["data"]["per_run"].mean(), "std": r["data"]["per_run"].std(ddof=1)}
            for r in load("leakage", ("Np", "N", "snr", "conjugate", "trials"))]
    if rows:
        pd.DataFrame(rows).to_csv(OUT / "leakage.csv", index=False)

    rows = []
    for r in load("validation", ("Np", "conjugate", "trials", "max_log_2")):
        rmse = r.pop("data")["rmse"].mean(axis=0)
        rows += [r | {"N": 2**(10 + i), "rmse": rmse[0, i], "rmse_complex": rmse[1, i]} for i in range(rmse.shape[1])]
    if rows:
        pd.DataFrame(rows).to_csv(OUT / "validation.csv", index=False)

    for kind, unit in (("speed", "ms"), ("memory", "MB")):
        if (OUT / f"{kind}.csv").exists():
            t = pd.read_csv(OUT / f"{kind}.csv")
            fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
            for ax, x, fixed in ((axes[0], "N", t.Np == 64), (axes[1], "Np", t.N == 4096)):
                for i, name in enumerate(t.estimator.unique()):
                    g = t[fixed & (t.estimator == name)].sort_values(x)
                    ax.plot(g[x], g.value, marker="o^sD"[i % 4], markersize=4, color=plt.cm.tab20(i), label=name + SCOPE.get(name, ""), linestyle="-" if name.startswith(NEW) else "--")
                ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel(x)
            axes[0].set_title("Np = 64"); axes[1].set_title("N = 4096")
            axes[0].set_ylabel(f"{kind} ({unit})"); axes[1].legend(fontsize=7, bbox_to_anchor=(1, 1))
            fig.tight_layout(); fig.savefig(OUT / f"{kind}.png", dpi=150); plt.close(fig)
    log("figures done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", nargs="+", choices=("speed", "memory", "validation", "leakage", "roc", "pareto", "figures"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        OUT = OUT / "smoke"
    for what in args.what:
        if what == "figures":
            figures()
        elif what in ("speed", "memory"):
            measure(what, args.smoke)
        else:
            jobs(what, args.smoke)
