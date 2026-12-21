"""Scores the window picks of Claude and Gemini with the results of window_judge.py (option: random)."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import numpy as np
from scipy.stats import spearmanr
from scf_test.tests import WINDOW_LIST, _window_label
from parameter_selection import auc

LABELS = [_window_label(w) for w in WINDOW_LIST]
SIGNALS = ("bpsk", "qpsk", "gmsk")
PICKS = {4096: {"Claude": {"universal": "hamming/taylor", "bpsk": "flattop/taylor", "qpsk": "taylor/taylor", "gmsk": "cosine/taylor"},
                "Gemini": {"universal": "bohman/taylor", "bpsk": "flattop/taylor", "qpsk": "taylor/cosine", "gmsk": "cosine/taylor"}}}
PICKS[16384] = {"Claude": PICKS[4096]["Claude"], "Gemini": {**PICKS[4096]["Gemini"], "qpsk": "taylor/taylor"}}
BASELINES = {"original SSCA": "hamming/hamming", "SSCA flattop": "flattop/boxcar"}


def pair(label):
    return tuple(LABELS.index(w) for w in label.split("/"))


def bootstrap(d, first, second, count=500, seed=0):
    """Interval of mean AUC(first) - mean AUC(second); each is {signal: pair}."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(count):
        differences = []
        for name in first:
            h1, h0 = d[f"h1_{name}"], d[f"h0_{name}"]
            i, j = rng.integers(0, len(h0), (2, len(h0)))
            columns = np.array([first[name], second[name]]).T
            a = np.array([auc(h[i][:, columns[0], columns[1]], h0[j][:, columns[0], columns[1]]) for h in h1]).mean(axis=0)
            differences.append(a[0] - a[1])
        out.append(np.mean(differences))
    return np.quantile(out, (0.025, 0.975))


# Chosen by window_selection_claude.py random, which averages over the position of the feature
RANDOM = {4096: {"universal": "kaiser(4)/boxcar", "bpsk": "flattop/boxcar", "qpsk": "boxcar/boxcar", "gmsk": "cosine/boxcar"},
          16384: {"universal": "hamming/boxcar", "bpsk": "kaiser(14)/boxcar", "qpsk": "boxcar/boxcar", "gmsk": "cosine/boxcar"}}


def random_positions():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, N in zip(axes, (4096, 16384)):
        d = np.load(Path(__file__).parent / "results" / f"window_judge_random_{N}.npz")
        names = list(d["names"])
        by = {n: d["auc"].mean(axis=1)[names.index(n)][0] for n in names}
        mean = np.mean([by[n] for n in SIGNALS], axis=0)
        order = np.argsort(-mean, axis=None)
        print(f"\n===== random positions, N = {N}, SNRs {dict(zip(map(str, names), d['snrs'].tolist()))}")
        print("control AUC, min and max over pairs and SNRs:", d["control"][:, :, 0].min().round(3), d["control"][:, :, 0].max().round(3))
        print("best universal pairs:", ", ".join(f"{LABELS[k//17]}/{LABELS[k%17]} {mean.flat[k]:.4f}" for k in order[:6]))
        picks = {"Claude, random positions": RANDOM[N]["universal"], "Claude, first contest": "hamming/taylor",
                 "Gemini, first contest": "bohman/taylor", **BASELINES}
        for who, label in picks.items():
            p = pair(label)
            print(f"   {who:25s} {label:17s} {mean[p]:.4f}  rank {int((mean > mean[p]).sum()) + 1:3d}   " +
                  "  ".join(f"{n} {by[n][p]:.3f}" for n in names))
        for n in SIGNALS:
            b, p = np.unravel_index(by[n].argmax(), mean.shape), pair(RANDOM[N][n])
            print(f"   {n}: best {LABELS[b[0]]}/{LABELS[b[1]]} {by[n].max():.3f}, picked {RANDOM[N][n]} {by[n][p]:.3f}"
                  f" (rank {int((by[n] > by[n][p]).sum()) + 1}), original {by[n][3, 3]:.3f}")
        print("   g(n), AUC averaged over every a(n) and the three signals:",
              ", ".join(f"{LABELS[g]} {mean[:, g].mean():.4f}" for g in np.argsort(-mean.mean(axis=0))[:6]))
        same = lambda label: {n: pair(label) for n in SIGNALS}
        for x, y in ((RANDOM[N]["universal"], "hamming/taylor"), ("hamming/boxcar", "hamming/taylor"), ("hamming/boxcar", "hamming/hamming"),
                     ("hamming/taylor", "hamming/hamming")):
            print(f"   {x} - {y}: {mean[pair(x)] - mean[pair(y)]:+.4f}, 95% interval {np.round(bootstrap(d, same(x), same(y)), 4)}")
        own = {n: pair(RANDOM[N][n]) for n in SIGNALS}
        print(f"   pair per signal - original: 95% interval {np.round(bootstrap(d, own, same('hamming/hamming')), 4)}")
        path = Path(__file__).parent / "results" / f"window_selection_claude_random_{N}.npy"
        h = np.load(path)
        print("   height against AUC, rank correlation:", ", ".join(f"{n} {spearmanr(h[s].ravel(), by[n].ravel())[0]:.2f}" for s, n in enumerate(SIGNALS)))

        # AUC against the distance from the bin, Hamming a(n)
        edges, centres = np.linspace(0, 0.5, 6), np.arange(5)/10 + 0.05
        ends = []
        print("   AUC by distance from the bin (0-.1, ... .4-.5), Hamming a(n):")
        for g, color in (("boxcar", "#257de0"), ("taylor", "#f47230"), ("hamming", "#00b894"), ("flattop", "#6a4ce2")):
            curve = []
            for low, high in zip(edges[:-1], edges[1:]):
                values = []
                for n in SIGNALS:
                    inside = (np.abs(d[f"offset_{n}"]) >= low) & (np.abs(d[f"offset_{n}"]) < high)
                    q = pair(f"hamming/{g}")
                    values += [auc(h1[inside][:, q[0], q[1]], d[f"h0_{n}"][:, q[0], q[1]]) for h1 in d[f"h1_{n}"]]
                curve.append(np.mean(values))
            print(f"      {g:8s}", np.round(curve, 3))
            ax.plot(centres, curve, "o-", color=color, linewidth=2, markersize=6, markeredgecolor="white")
            ends.append((curve[-1], g))
        place = -np.inf                                      # labels from the bottom up, at least 0.014 apart
        for value, g in sorted(ends):
            place = max(value - 0.006*(g == "boxcar"), place + 0.014)
            ax.text(centres[-1] + 0.012, place, g, va="center", fontsize=9)
        ax.set(title=f"N = {N}", xlabel="Distance of the feature from the nearest bin (bins of $1/N$)", xlim=(0, 0.55))
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("AUC, mean of three signals and SNRs")
    fig.suptitle("SSCA detection against feature position, for four g(n) with Hamming a(n)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(Path(__file__).parent / "results" / "window_position.png", dpi=150, bbox_inches="tight")


def fixed_positions():
    for N in (4096, 16384):
        d = np.load(Path(__file__).parent / "results" / f"window_judge_{N}.npz")
        names = list(d["names"])
        table = d["auc"].mean(axis=1)                                  # signal, normalization, a, g
        by = {n: table[names.index(n)] for n in names}
        print(f"\n===== N = {N}, SNRs {dict(zip(names, d['snrs'].tolist()))}")
        for k, norm in enumerate(("smoothed", "point")):
            mean = np.mean([by[n][k] for n in SIGNALS], axis=0)
            rank = lambda p, t: int((t > t[p]).sum()) + 1
            best = np.unravel_index(mean.argmax(), mean.shape)
            print(f"-- {norm} PSD. Universal: best of 289 {LABELS[best[0]]}/{LABELS[best[1]]} {mean.max():.4f}")
            for who, label in [(w, PICKS[N][w]["universal"]) for w in PICKS[N]] + list(BASELINES.items()):
                p = pair(label)
                print(f"   {who:14s} {label:16s} {mean[p]:.4f}  rank {rank(p, mean):3d}   " +
                      "  ".join(f"{n} {by[n][k][p]:.3f}" for n in names))
            print("   per signal: " + "; ".join(
                f"{n}: best {LABELS[b[0]]}/{LABELS[b[1]]} {by[n][k].max():.3f}, " + ", ".join(
                    f"{w} {PICKS[N][w][n]} {by[n][k][pair(PICKS[N][w][n])]:.3f} (rank {rank(pair(PICKS[N][w][n]), by[n][k])})" for w in PICKS[N])
                for n in SIGNALS for b in [np.unravel_index(by[n][k].argmax(), mean.shape)]))
        same = lambda label: {n: pair(label) for n in SIGNALS}
        own = lambda who: {n: pair(PICKS[N][who][n]) for n in SIGNALS}
        mine, its = same(PICKS[N]["Claude"]["universal"]), same(PICKS[N]["Gemini"]["universal"])
        for title, x, y in (("universal, Claude - Gemini", mine, its), ("universal, Claude - original", mine, same("hamming/hamming")),
                            ("universal, Gemini - original", its, same("hamming/hamming")),
                            ("per signal, Claude - Gemini", own("Claude"), own("Gemini")),
                            ("per signal, Claude - original", own("Claude"), same("hamming/hamming")),
                            ("BPSK only, flattop/taylor - original", {"bpsk": pair("flattop/taylor")}, {"bpsk": pair("hamming/hamming")})):
            print(f"   {title}: 95% interval {np.round(bootstrap(d, x, y), 4)}")
        for method in ("noise", "hump"):
            path = Path(__file__).parent / "results" / f"window_selection_claude_{method}_{N}.npy"
            if path.exists():
                h = np.load(path)
                print(f"   Claude's height ({method}) against AUC, rank correlation over the 289 pairs: " +
                      ", ".join(f"{n} {spearmanr(h[s].ravel(), by[n][0].ravel())[0]:.2f}" for s, n in enumerate(SIGNALS)))


if __name__ == "__main__":
    random_positions() if "random" in sys.argv else fixed_positions()
