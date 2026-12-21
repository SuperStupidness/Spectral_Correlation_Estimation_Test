"""ROC against Np for wide, medium and narrow features, normalized by the theoretical PSD (arguments: N trials)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
import numpy as np
from scipy import fft
from scipy.signal import get_window
from scf_test.algorithm import ssca_flattop
from scf_test.psk import create_rect_bpsk_signal, create_srrc_qpsk_signal
from scf_test.tests import WINDOW_LIST, _window_label, add_cfo, window_enbw
from theoretical_psd import CFO, PSD, srrc
from parameter_selection import auc

NPS = (8, 16, 32, 64, 128, 256, 512)
LABELS = [_window_label(w) for w in WINDOW_LIST]
TARGET, CONTROL = 0.1, 0.137
M = 8192                                                    # grid of the PSD smoothing and of the carrier positions
WINDOWS = [np.array([get_window(w, Np) for w in WINDOW_LIST]) for Np in NPS]
SIGNALS = {"Rect BPSK": (lambda n, rng: create_rect_bpsk_signal(n, 10, rng=rng), PSD["bpsk"]),
           "SRRC QPSK, roll-off 0.35": (lambda n, rng: create_srrc_qpsk_signal(n, 10, 21, 0.35, rng=rng),
                                        lambda f: srrc(np.asarray(f) - CFO, beta=0.35)),
           "SRRC QPSK, roll-off 0.1": (lambda n, rng: create_srrc_qpsk_signal(n, 10, 21, 0.1, rng=rng), PSD["qpsk"])}


def lags(x, alpha):
    """Cyclic correlation at lags -256 ... 255, summed over the N samples."""
    size = fft.next_fast_len(len(x) + NPS[-1])
    y = x * np.exp(2j*np.pi*alpha*np.arange(len(x)))
    R = fft.ifft(fft.fft(x, size) * np.conj(fft.fft(y, size)))
    return np.r_[R[-NPS[-1]//2:], R[:NPS[-1]//2]] / len(x)


def smoothed(psd, alpha):
    """Standard deviation without a feature for each Np, a(n) and frequency u/M, up to a constant."""
    u = np.arange(M)/M
    product = fft.fft(psd(u)*psd(u - alpha))
    result = []
    for A in WINDOWS:
        power = np.abs(fft.fft(A, M, axis=1))**2
        smooth = fft.ifft(product * np.conj(fft.fft(power, axis=1)), axis=1).real
        result.append(np.sqrt(smooth / power.sum(axis=1, keepdims=True)))
    return result


def statistic(x, alpha, scale=None, shift=0):
    """max over f of |S|/scale, Np x a(n), with the signal's carrier moved by shift/M."""
    R, out = lags(x, alpha), np.empty((len(NPS), len(WINDOW_LIST)))
    for i, (Np, A) in enumerate(zip(NPS, WINDOWS)):
        k = np.arange(-Np//2, Np//2)
        S = np.abs(fft.fftshift(fft.fft(A*R[NPS[-1]//2 + k], axis=1), axes=1))
        if scale is not None:
            S = S / scale[i][:, (k*(M//Np) - shift) % M]
        out[i] = S[:, np.abs(alpha - k/Np) < 0.5].max(axis=1)
    return out


def trials(N, count, snrs, seed):
    """{signal: H1 (snr, trial, alpha, Np, a), H0 (trial, alpha, Np, a)}."""
    rng, result = np.random.default_rng(seed), {}
    for name, (generate, psd) in SIGNALS.items():
        scales = [[smoothed(lambda f: psd(f) + 10**(-snr/10), alpha) for alpha in (TARGET, CONTROL)] for snr in snrs[name]]
        h1, h0 = [[] for _ in snrs[name]], []
        for _ in range(count):
            shift = int(rng.integers(-M//32, M//32))        # one bin of Np = 16, so whole bins of any larger Np
            alphas = np.array([TARGET, CONTROL]) + rng.uniform(-0.5, 0.5)/N     # random distance between feature and bin
            x = add_cfo(generate(N//8, rng), CFO)[:N]
            x = x / np.sqrt(np.mean(np.abs(x)**2)) * np.exp(2j*np.pi*shift/M*np.arange(N))
            noise = lambda: (rng.standard_normal(N) + 1j*rng.standard_normal(N)) / np.sqrt(2)
            z = noise()
            h0.append([statistic(z, alpha) for alpha in alphas])
            for i, snr in enumerate(snrs[name]):
                y = x + 10**(-snr/20)*noise()
                h1[i].append([statistic(y, alpha, scales[i][j], shift) for j, alpha in enumerate(alphas)])
        result[name] = np.array(h1), np.array(h0)
    return result


def check(N):
    """The slice equals the SSCA's, for every Np and a few a(n)."""
    rng = np.random.default_rng(3)
    x, alpha = rng.standard_normal(N) + 1j*rng.standard_normal(N), np.rint(TARGET*N)/N
    mine = statistic(x, alpha)
    for i, Np in enumerate(NPS):
        for a in (0, 3, 13):
            S, _, grid = ssca_flattop(x, Np=Np, window_1=WINDOW_LIST[a], window_2="boxcar")
            assert np.isclose(np.abs(S[np.abs(grid - alpha) < 0.25/N]).max(), mine[i, a], rtol=1e-6), (Np, a)


def main(N, count):
    check(N)
    grid, reference = np.arange(-22, 11, 2), (NPS.index(64), LABELS.index("hamming"))
    snrs = {}
    for name, (h1, h0) in trials(N, 300, {name: grid for name in SIGNALS}, 777).items():
        curve = np.array([auc(h[:, 0][:, reference[0], [reference[1]]], h0[:, 0][:, reference[0], [reference[1]]])[0] for h in h1])
        snrs[name] = [round(float(np.interp(v, np.maximum.accumulate(curve), grid)), 1) for v in (0.65, 0.8, 0.92)]
    print(N, snrs, flush=True)
    runs = trials(N, count, snrs, 20261217)
    score = np.array([[auc(h[:, 0], h0[:, 0]) for h in h1] for h1, h0 in runs.values()])          # signal, snr, Np, a
    control = np.array([[auc(h[:, 1], h0[:, 1]) for h in h1] for h1, h0 in runs.values()])
    np.savez(Path(__file__).parent / "results" / f"np_judge_{N}.npz", auc=score, control=control, names=list(runs),
             nps=NPS, windows=LABELS, snrs=list(snrs.values()), enbw=[window_enbw(w) for w in WINDOW_LIST])
    print("control AUC", control.min().round(3), control.max().round(3), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
