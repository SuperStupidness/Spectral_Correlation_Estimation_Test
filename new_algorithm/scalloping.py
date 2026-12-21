"""experiments/scalloping.py with FasterSC and FastSCP added (option: --plot-only)."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results"
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from new_algorithm import faster_sc, fast_scp

# Loaded under another name, since this file is also called scalloping
spec = importlib.util.spec_from_file_location("scalloping_experiment", ROOT / "experiments" / "scalloping.py")
experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)
NP = experiment.NP
experiment.ESTIMATORS |= {"FasterSC": lambda x: faster_sc(x, Np=NP), "FastSCP": lambda x: fast_scp(x, Np=NP)}

ANY_LENGTH = ("FasterSC", "FastSCP", "Fast-SC")       # on the 1/N grid for every N, so they get the fine sweep
COLUMNS = ["estimator", "N", "realization", "bin_offset", "amplitude"]
# name, colour, marker, sideways nudge
STYLE = (("SSCA", "#257de0", "o", -0.005), ("FAM", "#257de0", "s", 0.005),
         ("SSCA flattop/boxcar", "#f47230", "o", -0.011), ("FAM flattop/boxcar", "#f47230", "s", -0.004),
         ("FasterSC", "#008a17", "D", 0.004), ("FastSCP", "#6a4ce2", "v", 0.011), ("Fast-SC", "#191919", "^", 0.0))


def compute(path):
    table = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLUMNS)
    done = set(zip(table["estimator"], table["N"], table["realization"]))
    names = [name for name in experiment.ESTIMATORS if name != "Fast-SC"] + ["Fast-SC"]
    rows = table.values.tolist()
    for name in names:
        lengths = sorted({*experiment.GRID_LENGTHS, *(experiment.FINE_LENGTHS if name in ANY_LENGTH else ())})
        for N in lengths:
            for r in range(experiment.REALIZATIONS):
                if (name, N, r) not in done:
                    rows.append(experiment.amplitude((name, N, r)))
            pd.DataFrame(rows, columns=COLUMNS).to_csv(path, index=False)
        print(name, "done", flush=True)


def plot(path):
    table = pd.read_csv(path)
    means = table.groupby(["estimator", "bin_offset"])["amplitude"].mean().unstack(0)
    means["boxcar predicts"] = [experiment.window_response("rectangular", d) for d in means.index]
    means["Hamming predicts"] = [experiment.window_response("hamming", d) for d in means.index]
    print(means.round(3).to_string())

    grid = np.linspace(0, 0.5, 101)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True)
    for ax, hamming, title in ((axes[0], False, "No window along time"), (axes[1], True, "Hamming window along time")):
        for window, dark in (("rectangular", not hamming), ("hamming", hamming)):
            ax.plot(grid, [experiment.window_response(window, d) for d in grid], color="0.25" if dark else "0.8",
                    linewidth=1.6, label="Predicted by the window" if dark else None, zorder=1)
        for name, color, marker, nudge in STYLE:
            stats = table[table["estimator"] == name].groupby("bin_offset")["amplitude"].agg(["mean", "std"])
            if (name in ("SSCA", "FAM")) == hamming and len(stats):
                ax.errorbar(stats.index + nudge, stats["mean"], yerr=stats["std"], fmt=marker, color=color, ms=6,
                            markeredgecolor="white", markeredgewidth=0.6, elinewidth=1, label=name)
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("Distance of the feature from the nearest bin (bins of $1/N$)")
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, loc="lower left", frameon=False)
    axes[0].set(xlim=(-0.02, 0.52), ylim=(0.5, 1.1), ylabel="Amplitude / theory")
    fig.suptitle(f"BPSK feature at α = 0.1, {experiment.SNR} dB, Np = {NP}", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    if "--plot-only" not in sys.argv:
        compute(OUT / "scalloping.csv")
    plot(OUT / "scalloping.csv")
