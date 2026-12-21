"""ROC of all 289 window pairs, normalized by the theoretical PSD (arguments: N trials, option: random)."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import numpy as np
from scipy.signal import get_window
from benchmark import roc_signals
from parameter_selection import auc
from scf_test.algorithm import ssca_flattop
from scf_test.psk import create_srrc_qpsk_signal
from scf_test.tests import WINDOW_LIST, add_cfo
from theoretical_psd import CFO, PSD, srrc

NP, CONTROL = 64, 0.137
HAMMING = 3
A = np.array([get_window(w, NP) for w in WINDOW_LIST])
K = np.arange(-NP//2, NP//2)
STEPS = 16                                            # carrier positions within a bin, if random
M = 8192                                              # frequency grid of the smoothing
POWER = np.abs(np.fft.fft(A, M, axis=1))**2           # |A(u)|^2, u = 0 ... (M - 1)/M
PSDS = {**PSD, "held_out": lambda f: srrc(np.asarray(f) - CFO, beta=0.35)}


def all_signals(N, rng):
    yield from roc_signals(N, False, rng)
    yield "held_out", add_cfo(create_srrc_qpsk_signal(N//8, 10, 21, 0.35, rng=rng), CFO), 0.1


def denominators(psd, alpha):
    """[smoothed, point], each a(n) x f."""
    u = np.arange(M)/M
    product = psd(u)*psd(u - alpha)
    # Correlation over u with |A|^2, at the shifts k/Np
    smooth = np.fft.ifft(np.fft.fft(product) * np.conj(np.fft.fft(POWER, axis=1)), axis=1).real
    smooth = smooth[:, (K*(M//NP)) % M] / POWER.sum(axis=1, keepdims=True)
    return np.sqrt(np.array([smooth, np.broadcast_to(psd(K/NP)*psd(K/NP - alpha), smooth.shape)]))


def statistic(x, alphas, scales, G):
    """max over f of the normalized slice: alpha, normalization, a(n), g(n). `scales` has the denominators of each alpha."""
    N = len(x)
    n = np.arange(N)
    X = np.lib.stride_tricks.sliding_window_view(np.pad(x, (NP//2, NP//2)), N)[:NP]
    result = []
    for alpha, D in zip(alphas, scales):
        R = X @ (np.conj(x)*np.exp(-2j*np.pi*alpha*n)*G).T                                   # lag, g
        S = np.abs(np.fft.fftshift(np.fft.fft(A[:, :, None]*R, axis=1), axes=1))              # a, f, g
        valid = np.abs(alpha - K/NP) < 0.5
        result.append((S / D[..., None])[:, :, valid].max(axis=2))
    return np.array(result)


def trials(N, count, snrs, seed, G, positions=None):
    """`positions`: None, or a list that receives the (alpha offset in bins, carrier step) of each trial. Returns {name: H1 (snr, trial, alpha, normalization, a, g), H0 (trial, alpha, normalization, a, g)}."""
    rng, out = np.random.default_rng(seed), {}
    scales = {}
    for _ in range(count):
        for name, x, target in all_signals(N, rng):
            x = x[:N]
            x = x / np.sqrt(np.mean(np.abs(x)**2))
            alphas, step, shift = np.rint(np.array([target, CONTROL])*N)/N, 0, 0.0
            if positions is not None:
                offset, step = rng.uniform(-0.5, 0.5), int(rng.integers(STEPS))
                positions.append((name, offset, step))
                alphas, shift = np.array([target, CONTROL]) + offset/N, ((step + 0.5)/STEPS - 0.5)/NP
                x = x * np.exp(2j*np.pi*shift*np.arange(N))
            noise = lambda: (rng.standard_normal(N) + 1j*rng.standard_normal(N)) / np.sqrt(2)
            h1, h0 = out.setdefault(name, ([[] for _ in snrs[name]], []))
            h0.append(statistic(noise(), alphas, np.ones((2, 2, len(A), NP)), G))
            for i, snr in enumerate(snrs[name]):
                power = 10**(-snr/10)
                if (name, i, step) not in scales:
                    scales[name, i, step] = [denominators(lambda f: PSDS[name](f - shift) + power, alpha) for alpha in alphas]
                h1[i].append(statistic(x + np.sqrt(power)*noise(), alphas, scales[name, i, step], G))
    return {name: (np.array(h1), np.array(h0)) for name, (h1, h0) in out.items()}


def check(N, G):
    """The slice is that of ssca_flattop."""
    rng = np.random.default_rng(0)
    for name, x, alpha in all_signals(N, rng):
        x = x[:N] + rng.standard_normal(N)
        mine = statistic(x, [np.rint(alpha*N)/N], np.ones((1, 2, len(A), NP)), G)[0, 0]
        for i, j in ((0, 0), (3, 3), (13, 0), (5, 16)):
            S, _, al = ssca_flattop(x, Np=NP, window_1=WINDOW_LIST[i], window_2=WINDOW_LIST[j])
            assert np.isclose(np.abs(S[np.abs(al - np.rint(alpha*N)/N) < 0.25/N]).max(), mine[i, j], rtol=1e-6), (name, i, j)


def main(N, count=1000, pilot=200, random=False):
    G = np.array([get_window(w, N) for w in WINDOW_LIST])
    G /= G.sum(axis=1, keepdims=True)
    check(N, G)
    grid = np.arange(-18, 19, 2)
    runs = trials(N, pilot, {name: grid for name in PSDS}, 777, G, [] if random else None)
    snrs = {}
    for name, (h1, h0) in runs.items():
        curve = np.array([auc(h[:, 0, 0, HAMMING, HAMMING], h0[:, 0, 0, HAMMING, HAMMING]) for h in h1])
        fine = np.linspace(grid[0], grid[-1], 721)
        smooth = np.interp(fine, grid, np.maximum.accumulate(curve))
        snrs[name] = [round(float(fine[np.argmin(np.abs(smooth - target))]), 1) for target in (0.65, 0.8, 0.92)]
        print(f"pilot {name}: SNRs {snrs[name]} dB; AUC by SNR {dict(zip(grid.tolist(), curve.round(2).tolist()))}", flush=True)
    scores, control = [], []
    positions = [] if random else None
    runs = trials(N, count, snrs, 20261216 if random else 20261215, G, positions)
    for name, (h1, h0) in runs.items():
        scores.append([auc(h[:, 0], h0[:, 0]) for h in h1])
        control.append([auc(h[:, 1], h0[:, 1]) for h in h1])
    control = np.array(control)                                        # signal, snr, normalization, a, g
    np.savez(Path(__file__).parent / "results" / f"window_judge_{'random_' if random else ''}{N}.npz", auc=scores, snrs=[snrs[n] for n in runs],
             names=list(runs), control=control, **({f"offset_{n}": [o for m, o, _ in positions if m == n] for n in runs} if random else {}), **{f"h1_{n}": v[0][:, :, 0, 0].astype("float32") for n, v in runs.items()},
             **{f"h0_{n}": v[1][:, 0, 0].astype("float32") for n, v in runs.items()})
    for k, label in enumerate(("smoothed", "point")):
        print(f"control AUC, {label}, min and max over the pairs:",
              {n: [f"{c[k].min():.2f} - {c[k].max():.2f}" for c in row] for n, row in zip(runs, control)})


if __name__ == "__main__":
    numbers = [int(v) for v in sys.argv[1:] if v != "random"]
    main(*numbers, random="random" in sys.argv)
