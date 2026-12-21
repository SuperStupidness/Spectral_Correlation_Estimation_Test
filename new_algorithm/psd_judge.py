"""ROC of the SSCA coherence for several PSD estimates, against noise and against a random signal of equal PSD (arguments: N trials)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
import numpy as np
from scipy import fft
from scipy.signal import get_window
from scf_test.algorithm import psd, ssca_flattop
from np_judge import M, NPS, lags
from parameter_selection import auc
from profiles import SOURCES as SIGNALS

METHODS = ("alpha = 0 slice", "Bartlett", "Welch, Hann", "Welch, a(n)", "Daniell", "theoretical",
           "Welch, Hann, interpolated", "Welch, a(n), interpolated", "Daniell, rounded")
SETUPS = ((64, "hamming"), (64, "flattop"), (128, "hamming"), (128, "flattop"))


def welch(x, window):
    """Welch PSD as in scf_test.algorithm.psd, with any window, frequency from 0 up."""
    L, hop = len(window), len(window)//2
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (0, L)), L)[:len(x)//hop*hop:hop]
    return np.mean(np.abs(fft.fft(frames*window, axis=1))**2, axis=0) / np.sum(window**2)


def interpolate(p, position):
    """Periodic linear interpolation of a PSD at a position in bins."""
    low = np.floor(position).astype(int)
    return p[low % len(p)]*(1 - position + low) + p[(low + 1) % len(p)]*(position - low)


def smoothed(true_psd, alpha):
    """Theoretical denominator of each setup at the frequencies u/M."""
    u = np.arange(M)/M
    product, result = fft.fft(true_psd(u)*true_psd(u - alpha)), []
    for Np, a in SETUPS:
        power = np.abs(fft.fft(get_window(a, Np), M))**2
        result.append(np.sqrt(fft.ifft(product*np.conj(fft.fft(power))).real / power.sum()))
    return result


def statistic(x, alpha, scale, shift):
    """Setup x method: max over f of the coherence, and the denominator at that f relative to the theoretical one."""
    N, half = len(x), NPS[-1]//2
    R, R0, out = lags(x, alpha), lags(x, 0), np.empty((2, len(SETUPS), len(METHODS)))
    for i, (Np, a) in enumerate(SETUPS):
        k, A = np.arange(-Np//2, Np//2), get_window(a, Np)
        keep = np.abs(alpha - k/Np) < 0.5
        first, second = k[keep], np.rint((k[keep]/Np - alpha)*Np).astype(int)
        S = np.abs(fft.fft(A*R[half + k]))[first % Np]
        zero = np.abs(fft.fft(fft.ifftshift(A*R0[half + k])).real)
        daniell = fft.ifftshift(psd(x, L=N//Np))
        hann, own, exact = welch(x, np.hanning(Np)), welch(x, A), k[keep] - alpha*Np
        estimates = [(p[first % Np], p[second % Np]) for p in (
            zero, fft.ifftshift(psd(x, method="bartlett", L=Np)), hann, own)]
        estimates.append((daniell[first*(N//Np) % N], daniell[np.rint((first/Np - alpha)*N).astype(int) % N]))
        theory = np.full(len(first), scale) if np.isscalar(scale) else scale[i][(first*(M//Np) - shift) % M]
        rounded = [(hann[first % Np], interpolate(hann, exact)), (own[first % Np], interpolate(own, exact)),
                   (daniell[first*(N//Np) % N], daniell[second*(N//Np) % N])]
        for j, D in enumerate([np.sqrt(p*q) for p, q in estimates] + [theory] + [np.sqrt(p*q) for p, q in rounded]):
            peak = np.argmax(S/D)
            out[:, i, j] = S[peak]/D[peak], D[peak]/theory[peak]
    return out


def trials(N, count, snrs, seed):
    """{signal: noise (trial, ...), random signal and real signal (snr, trial, ...)}, ... = value, setup, method."""
    rng, result = np.random.default_rng(seed), {}
    noise = lambda n=N: (rng.standard_normal(n) + 1j*rng.standard_normal(n)) / np.sqrt(2)
    for name, (generate, true_psd, target) in SIGNALS.items():
        scales = [smoothed(lambda f: true_psd(f) + 10**(-snr/10), target) for snr in snrs[name]]
        colour = np.sqrt(true_psd(np.arange(2*N)/(2*N)))
        empty, random, real = [], [[] for _ in snrs[name]], [[] for _ in snrs[name]]
        for _ in range(count):
            shift, alpha = int(rng.integers(-M//32, M//32)), target + rng.uniform(-0.5, 0.5)/N
            carrier = np.exp(2j*np.pi*shift/M*np.arange(N))
            x = generate(N//8, rng)[:N]
            x = x / np.sqrt(np.mean(np.abs(x)**2)) * carrier
            y = fft.ifft(fft.fft(noise(2*N))*colour)[:N] * carrier
            empty.append(statistic(noise(), alpha, 1.0, 0))
            for i, snr in enumerate(snrs[name]):
                z = 10**(-snr/20)*noise()
                random[i].append(statistic(y + z, alpha, scales[i], shift))
                real[i].append(statistic(x + z, alpha, scales[i], shift))
        result[name] = np.array(empty), np.array(random), np.array(real)
    return result


def check(N):
    """The current method equals ssca_flattop(coherence=True)."""
    rng = np.random.default_rng(3)
    x, alpha = rng.standard_normal(N) + 1j*rng.standard_normal(N), np.rint(0.1*N)/N
    mine = statistic(x, alpha, 1.0, 0)[0]
    for i, (Np, a) in enumerate(SETUPS):
        C, _, grid = ssca_flattop(x, Np=Np, window_1=a, window_2="boxcar", coherence=True)
        assert np.isclose(np.abs(C[np.abs(grid - alpha) < 0.25/N]).max(), mine[i, 2], rtol=1e-6), (Np, a)


def main(N, count):
    check(N)
    path, grid = Path(__file__).parent / "results" / f"psd_judge_{N}.npz", np.arange(-22, 13, 2)
    snrs = dict(zip(SIGNALS, np.load(path)["snrs"].tolist())) if path.exists() else {}
    for name, (empty, _, real) in ({} if snrs else trials(N, 150, {name: grid for name in SIGNALS}, 777)).items():
        curve = [auc(h[:, 0, 2, [5]], empty[:, 0, 2, [5]])[0] for h in real]
        snrs[name] = [round(float(np.interp(v, np.maximum.accumulate(curve), grid)), 1) for v in (0.65, 0.8, 0.92)]
    print(N, snrs, flush=True)
    runs = trials(N, count, snrs, 20261218)
    table = {label: np.array([[auc(*pair(v, i)) for i in range(3)] for v in runs.values()]) for label, pair in {
        "noise": lambda v, i: (v[2][i][:, 0], v[0][:, 0]), "false": lambda v, i: (v[1][i][:, 0], v[0][:, 0]),
        "real": lambda v, i: (v[2][i][:, 0], v[1][i][:, 0])}.items()}
    dips = np.array([[[np.median(20*np.log10(v[kind][i][:, 1]), axis=0) for i in range(3)] for kind in (1, 2)] for v in runs.values()])
    np.savez(path, **table, dips=dips, signals=list(runs), snrs=list(snrs.values()),
             methods=METHODS, setups=[f"{Np}/{a}" for Np, a in SETUPS])


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
