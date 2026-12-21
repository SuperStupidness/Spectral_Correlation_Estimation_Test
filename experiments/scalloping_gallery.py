"""Figures of the scalloping and feature height tests (options: --plot-only, --height)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import scf_test.tests as test
from resolution_gallery import save_instead_of_show
from scf_test.algorithm import ssca, ssca_flattop

DATA, FIG = ROOT / "data", ROOT / "fig"
SHOWN = (("boxcar", "#257de0"), (("tukey", 0.2), "#f47230"), ("hamming", "#00b894"), ("flattop", "#6a4ce2"))


def position_figure(summary):
    """Leakage plus scalloping against the position of the feature, for four g(n)."""
    position = np.linspace(-0.5, 1.5, 801)
    offset = np.abs(position - np.rint(position))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for window, color in SHOWN:
        label = test._window_label(window)
        level = -summary.loc[label, "leakage_g"] + 20 * np.log10(test.window_response(window, offset))
        ax.plot(position, level, color=color, linewidth=2)
        ax.annotate(label, (1.5, level[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
    for centre in (0, 1):
        ax.axvline(centre, color="0.85", linewidth=1, zorder=0)
    ax.set(xlim=(-0.5, 1.5), ylim=(-6.6, 0.3), ylabel="Feature above the leakage (dB)\nrelative to boxcar on a bin",
           xlabel="Cycle frequency of the feature (bins of $1/N$)")
    ax.set_title("SSCA: feature height above the leakage for different g(n), with flattop a(n)", fontsize=11, loc="left")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    plt.show()


def height_figures():
    save_instead_of_show(FIG / "ssca_feature_height_test.png")
    test.feature_height_test(ssca, name="SSCA")
    for N, snr, runs in ((4096, 0, 50), (16384, 0, 12)):
        save_instead_of_show(FIG / f"ssca_window_feature_height_N{N}.png")
        results = test.window_feature_height_test(ssca_flattop, name="SSCA", N=N, snr=snr, runs=runs)
        results.to_csv(DATA / f"window_feature_height_ssca_N{N}.csv")


def main():
    DATA.mkdir(exist_ok=True)
    if "--height" in sys.argv:
        return height_figures()
    scalloping_file, resolution_file = DATA / "window_scalloping_ssca.csv", DATA / "window_resolution_ssca.csv"
    leakage_file = DATA / "window_leakage_ssca.npy"
    if "--plot-only" not in sys.argv:
        save_instead_of_show(FIG / "ssca_scalloping_test.png")
        test.scalloping_test(ssca, name="SSCA", window_1="hamming", window_2="hamming")
        save_instead_of_show(FIG / "ssca_window_scalloping_test.png")
        test.window_scalloping_test(ssca_flattop, name="SSCA").to_csv(scalloping_file)
        test.window_resolution_test(ssca_flattop, name="SSCA", plot=False)[0].to_csv(resolution_file)
        if not leakage_file.exists():
            np.save(leakage_file, test.extended_window_test(ssca_flattop, number_of_runs=100, plot=False))
    save_instead_of_show(FIG / "ssca_window_summary.png")
    summary = test.window_summary(pd.read_csv(scalloping_file, index_col="window"),
                                  pd.read_csv(resolution_file, index_col="window"), np.load(leakage_file), name="SSCA")
    save_instead_of_show(FIG / "ssca_window_position.png")
    position_figure(summary)
    if "--plot-only" not in sys.argv:
        height_figures()


if __name__ == "__main__":
    main()
