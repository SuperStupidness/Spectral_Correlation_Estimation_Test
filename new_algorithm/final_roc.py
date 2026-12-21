"""Final ROC of complete SSCA estimators, with the feature at a random position, against noise and against a random signal of equal PSD (arguments: N trials seed)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
import numpy as np
from scipy import fft, signal as sp
from scf_test.algorithm import ssca, ssca_flattop
import psd_judge
from profiles import SOURCES as SIGNALS, coherent, ssca_scd, tones


def ssca_proposed(signal, Np=128, coherence=False):
    """SSCA with Hamming a(n), boxcar g(n), and a Daniell PSD of N/Np bins read on its own grid."""
    return coherent(signal, Np, coherence, scd=ssca_scd, options={"window_1": "hamming", "window_2": "boxcar"})


ESTIMATORS = {"original SSCA, 64, hamming/hamming, Welch": lambda x: ssca(x, Np=64, coherence=True),
              "SSCA flattop, 64, flattop/boxcar, Welch": lambda x: ssca_flattop(x, Np=64, coherence=True),
              "SSCA flattop, 128, flattop/boxcar, Welch": lambda x: ssca_flattop(x, Np=128, coherence=True),
              "128, hamming/boxcar, Welch": lambda x: ssca_flattop(x, Np=128, window_1="hamming", window_2="boxcar", coherence=True),
              "proposed, 128, hamming/boxcar, Daniell": lambda x: ssca_proposed(x, coherence=True)}


def peaks(x, alphas, estimators=ESTIMATORS):
    """Estimator x alpha: max |coherence| within half a bin of each alpha, as in plot_roc_non_conjugate."""
    out = np.empty((len(estimators), len(alphas)))
    for i, estimate in enumerate(estimators.values()):
        C, _, grid = estimate(x)
        C = np.abs(C)
        for j, a in enumerate(alphas):
            distance = np.abs(grid - a)
            out[i, j] = C[distance <= max(0.5/len(x), distance.min())].max()
    return out


def moved(generate, cycle, N, rng):
    """Signal resampled so its feature lies at a uniform position between alpha bins, and the new alpha."""
    length = 8*N
    x = generate(length//10 + 60, rng)[:length]
    target = cycle + rng.uniform(-0.5, 0.5)/N
    count = int(round(length*cycle/target))
    y = sp.resample(x, count)
    return y[(count - N)//2:][:N], cycle*length/count


def trials(N, count, snrs, seed, estimators=ESTIMATORS, quiet=False, signals=SIGNALS):
    """Peaks: noise (trial, estimator, signal), random signal and real signal (signal, snr, trial, estimator)."""
    rng = np.random.default_rng(seed)
    noise = lambda n=N: (rng.standard_normal(n) + 1j*rng.standard_normal(n)) / np.sqrt(2)
    empty, random, real, where = [], np.empty((len(signals), 3, count, len(estimators))), None, []
    real = np.empty_like(random)
    for t in range(count):
        alphas = []
        for s, (name, (generate, true_psd, cycle)) in enumerate(signals.items()):
            x, alpha = moved(generate, cycle, N, rng)
            shift = rng.uniform(-1/32, 1/32)
            carrier = np.exp(2j*np.pi*shift*np.arange(N))
            x = x / np.sqrt(np.mean(np.abs(x)**2)) * carrier
            y = (fft.ifft(fft.fft(noise(2*N))*np.sqrt(true_psd(np.arange(2*N)/(2*N))))[:N] + tones(name, N, rng)) * carrier
            for i, snr in enumerate(snrs[name]):
                z = 10**(-snr/20)*noise()
                random[s, i, t], real[s, i, t] = peaks(y + z, [alpha], estimators)[:, 0], peaks(x + z, [alpha], estimators)[:, 0]
            alphas.append(alpha)
            where.append(((alpha - cycle)*N + 0.5) % 1 - 0.5)
        empty.append(peaks(noise(), alphas, estimators))
        if t % 50 == 0 and not quiet:
            print(N, "trial", t, flush=True)
    return np.array(empty), random, real, np.array(where)


def check(N):
    """ssca_proposed equals the Daniell method of psd_judge.py at 128/hamming."""
    rng = np.random.default_rng(3)
    x, alpha = rng.standard_normal(N) + 1j*rng.standard_normal(N), np.rint(0.1*N)/N
    C, _, grid = ssca_proposed(x, coherence=True)
    mine = np.abs(C[np.abs(grid - alpha) < 0.25/N]).max()
    assert np.isclose(mine, psd_judge.statistic(x, alpha, 1.0, 0)[0, 2, 4], rtol=1e-6)


def main(N, count, seed):
    check(N)
    with np.load(Path(__file__).parent / "results" / f"psd_judge_{N}.npz") as saved:
        snrs = dict(zip(saved["signals"].tolist(), saved["snrs"].tolist()))
    empty, random, real, where = trials(N, count, snrs, seed)
    np.savez(Path(__file__).parent / "results" / f"final_roc_{N}_{seed}.npz", empty=empty, random=random, real=real,
             where=where, snrs=list(snrs.values()), signals=list(SIGNALS), estimators=list(ESTIMATORS))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
