"""Ranks all 289 window pairs by feature height in the raw SCD (arguments: noise, hump or random, then N)."""
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import numpy as np
from benchmark import roc_signals
from scf_test.algorithm import ssca_flattop
from scf_test.tests import WINDOW_LIST, _window_label


def mean_features(func, signals, N, Np, windows, clean, seed, random=False):
    """Mean SCD slice of each signal for each a(n) with a boxcar g(n), the factor of each g(n), and the signals drawn."""
    rng = np.random.default_rng(seed)
    draws = [[(name, x[:N] / np.sqrt(np.mean(np.abs(x[:N])**2)), alpha) for name, x, alpha in signals(N, rng)]
             for _ in range(clean)]
    index, features = {}, {}

    def slice_at(x, target, a, g):
        S, _, alpha = func(x, Np=Np, window_1=a, window_2=g)
        if target not in index:
            index[target] = np.flatnonzero(np.abs(np.ravel(alpha) - np.rint(target*N)/N) < 0.25/N)
        return np.ravel(S)[index[target]]

    for s, (name, _, target) in enumerate(draws[0]):
        n = np.arange(N)
        shifts = (np.arange(4) - 1.5)/4/Np if random else [0.0]
        of_a = np.mean([[np.abs(np.mean([slice_at(d[s][1]*np.exp(2j*np.pi*shift*n), target, a, "boxcar") for d in draws], axis=0)).max()
                         for a in windows] for shift in shifts], axis=0)
        # A tone pair at the same alpha: the factor of g(n) without any self-noise
        low = np.rint((0.05 - target/2)*Np)/Np
        places = (np.rint(target*N) + np.arange(5)/10 + 0.05)/N if random else [target]       # offsets 0.05 ... 0.45
        of_g = np.mean([[np.abs(slice_at(np.exp(2j*np.pi*low*n) + np.exp(2j*np.pi*(low + place)*n), target, "flattop", g)).max()
                         for g in windows] for place in places], axis=0)
        features[name] = target, of_a, np.array(of_g) / of_g[0]          # windows[0] is the boxcar
    return features, draws, rng


def white(rng, N, power=1.0):
    return (rng.standard_normal(N) + 1j*rng.standard_normal(N)) * np.sqrt(power/2)


def noise_selection(func, signals, N, Np=64, windows=WINDOW_LIST, clean=48, noisy=3, width=0.05, seed=11, random=False):
    """Heights in dB, signal x a(n) x g(n), for signals of unit power. `signals(N, rng)` yields (name, x, alpha)."""
    features, _, rng = mean_features(func, signals, N, Np, windows, clean, seed, random)
    names, count = list(features), len(windows)
    maxima, cells = [[[[] for _ in windows] for _ in windows] for _ in names], None
    for _ in range(noisy):
        noise = white(rng, N)
        for i, a in enumerate(windows):
            for j, g in enumerate(windows):
                S, _, alpha = func(noise, Np=Np, window_1=a, window_2=g)
                if cells is None:
                    bins, cells = np.rint(np.ravel(alpha)*N).astype(int), []
                    for name in names:
                        where = np.flatnonzero(np.abs(bins/N - features[name][0]) < width)
                        order = where[np.argsort(bins[where], kind="stable")]
                        cells.append((order, np.unique(bins[order], return_index=True)[1]))
                S = np.abs(np.ravel(S))
                for s, (order, starts) in enumerate(cells):
                    maxima[s][i][j].append(np.maximum.reduceat(S[order], starts))
    level = np.quantile(np.array(maxima).reshape(len(names), count, count, -1), 0.9, axis=-1)

    peak = np.array([np.outer(of_a, of_g) for _, of_a, of_g in features.values()])
    return names, 20*np.log10(peak / level)


def hump_selection(func, signals, N, Np=64, windows=WINDOW_LIST, snr=-4, clean=48, noisy=2, hump=0.1, seed=11):
    """Heights in dB, signal x a(n) x g(n)."""
    features, draws, rng = mean_features(func, signals, N, Np, windows, clean, seed)
    names = list(features)
    peak = np.array([np.outer(of_a, of_g) for _, of_a, of_g in features.values()])
    region, level = None, np.zeros_like(peak)
    for d in draws[:noisy]:
        for s, (_, x, _) in enumerate(d):
            noisy_signal = x + white(rng, N, 10**(-snr/10))
            for i, a in enumerate(windows):
                for j, g in enumerate(windows):
                    S, _, alpha = func(noisy_signal, Np=Np, window_1=a, window_2=g)
                    if region is None:
                        region = np.flatnonzero((np.abs(np.ravel(alpha)) > 1/N) & (np.abs(np.ravel(alpha)) < hump - 1/N))
                    level[s, i, j] += np.abs(np.ravel(S)[region]).mean() / noisy
    return names, 20*np.log10(peak / level)


if __name__ == "__main__":
    assert WINDOW_LIST[0] == "boxcar" and WINDOW_LIST[3] == "hamming"
    labels = [_window_label(w) for w in WINDOW_LIST]
    signals = lambda N, rng: roc_signals(N, False, rng)
    method = sys.argv[1]
    for N in map(int, sys.argv[2:]):
        start = time.perf_counter()
        if method in ("noise", "random"):
            names, height = noise_selection(ssca_flattop, signals, N, random=method == "random",
                                            clean=24 if method == "random" else 48)
        else:                                    # detection at a fixed AUC needs an SNR that falls as 1/sqrt(N)
            names, height = hump_selection(ssca_flattop, signals, N, snr=-4 - 5*np.log10(N/4096))
        np.save(Path(__file__).parent / "results" / f"window_selection_claude_{method}_{N}.npy", height)
        regret = height.max(axis=(1, 2), keepdims=True) - height
        mean = regret.mean(axis=0)
        print(f"{method}, N = {N}, {time.perf_counter() - start:.0f} s")
        for name, r, title in [("UNIVERSAL", mean, "mean regret"), *((n, r, "regret") for n, r in zip(names, regret))]:
            best = np.argsort(r, axis=None)[:4]
            print(f"  {name}: " + "; ".join(f"{labels[k//17]}/{labels[k%17]} {r.flat[k]:.2f}" for k in best),
                  f"| hamming/hamming {r[3, 3]:.2f}, flattop/boxcar {r[13, 0]:.2f}  ({title}, dB)", flush=True)
