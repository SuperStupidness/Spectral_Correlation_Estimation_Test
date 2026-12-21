"""Maximum cycle leakage of every window pair (arguments: N Np runs)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter
from scf_test.psk import create_rect_bpsk_signal
from scf_test.tests import WINDOW_LIST, _window_label, add_awgn_snr, add_cfo


def plot_matrix(largest, title, path):
    labels, count = [_window_label(w) for w in WINDOW_LIST], len(WINDOW_LIST)
    fig, ax = plt.subplots(figsize=(11, 8.5))
    image = ax.imshow(largest, cmap="viridis", norm=LogNorm(), aspect="auto")
    for row in range(count):
        for column in range(count):
            value = largest[row, column]
            ax.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=7.5,
                    color="black" if image.norm(value) > 0.6 else "white")
    ax.set_xticks(range(count), labels, rotation=90)
    ax.set_yticks(range(count), labels)
    ax.set(xlabel="a(n), first window (Np points)", ylabel="g(n), second window (N points)", title=title)
    bar = fig.colorbar(image, label="Maximum |S| in the region (log colour scale)", pad=0.02)
    bar.ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 3, 5)))
    bar.ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    bar.ax.yaxis.set_minor_formatter(NullFormatter())
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.show()


def window_max_leakage_test(scf_func, name="ssca", signal_length=4096, Np=64, L=16, fam=False, conjugate=False, snr=0,
                            number_of_runs=100, margin=1, seed=0, plot=True):
    """Mean over the runs of the maximum |S| more than `margin` bins from each feature, and its median position (g(n) x a(n))."""
    N, count = signal_length, len(WINDOW_LIST)
    centre = 0.1 if conjugate else 0
    options = {"L": L} if fam else {}
    rng = np.random.default_rng(seed)
    margin = np.broadcast_to(margin, count)
    largest, where = np.zeros((2, number_of_runs, count, count))

    for run in range(number_of_runs):
        signal = add_cfo(create_rect_bpsk_signal(N//8, 10, rng=rng), 0.05)
        signal = add_awgn_snr(signal, desired_snr=snr, rng=rng)[:N]
        for column, a in enumerate(WINDOW_LIST):
            for row, g in enumerate(WINDOW_LIST):
                scd, _, alpha = scf_func(signal, Np=Np, window_1=a, window_2=g, conjugate=conjugate, **options)
                distance = np.abs(alpha - centre)
                region = (distance > margin[row]/N) & (distance < 0.1 - margin[row]/N)
                values = np.abs(scd[region])
                k = values.argmax()
                largest[run, row, column], where[run, row, column] = values[k], distance[region][k]*N

    largest, where = largest.mean(axis=0), np.median(where, axis=0)
    labels = [_window_label(w) for w in WINDOW_LIST]
    print("Lowest maximum leakage, a(n)/g(n):", ", ".join(
        f"{labels[k % count]}/{labels[k//count]} {largest.flat[k]:.3f}" for k in np.argsort(largest, axis=None)[:5]))

    if plot:
        plot_matrix(largest, f"Maximum cycle leakage, {name.upper()}, N={N}, Np={Np}, SNR={snr} dB, mean of {number_of_runs} runs\n"
                    f"Margin from the features: {margin.min():.1f} to {margin.max():.1f} bins of 1/N, depending on g(n)",
                    ROOT / "fig" / f"{name}_window_max_leakage_N{N}.png")

    return largest, where


if __name__ == "__main__":
    import pandas as pd
    from scf_test.algorithm import ssca_flattop
    from scf_test.tests import window_resolution_test

    N, Np, runs = [int(v) for v in sys.argv[1:]] + [4096, 64, 100][len(sys.argv) - 1:]
    path = ROOT / "data" / "window_resolution_ssca.csv"
    if not path.exists():
        window_resolution_test(ssca_flattop, name="ssca", plot=False)[0].to_csv(path)
    resolution = pd.read_csv(path, index_col=0)["cycle_frequency"]
    labels = [_window_label(w) for w in WINDOW_LIST]
    margin = resolution[labels].to_numpy()
    largest, where = window_max_leakage_test(ssca_flattop, signal_length=N, Np=Np, number_of_runs=runs, margin=margin)
    np.savez(ROOT / "data" / f"window_max_leakage_ssca_N{N}.npz", maximum=largest, where=where, margin=margin, windows=labels)
