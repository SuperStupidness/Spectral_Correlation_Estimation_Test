"""Theoretical unit-power PSDs of the ROC signals, compared with periodograms when run."""
import sys
from functools import lru_cache
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import numpy as np
from scipy.special import diric
from scf_test.fsk import gaussian_design

T, CFO, FSK_DF = 10, 0.05, 0.02


def rect(f):
    return T * diric(2*np.pi*f, T)**2


def srrc(f, beta=0.1):
    f = np.abs((f + 0.5) % 1 - 0.5) * T
    low, high = (1 - beta)/2, (1 + beta)/2
    return T * np.where(f <= low, 1.0, np.where(f >= high, 0.0, 0.5*(1 + np.cos(np.pi/beta*(np.clip(f, low, high) - low)))))


@lru_cache
def _msk_autocorrelation(BT=None, span=21, lags=400):
    pulse = np.ones(T) if BT is None else np.asarray(gaussian_design(BT, T, span, normalize=True)).ravel()
    q = np.cumsum(pulse / pulse.sum())
    phase = lambda n: np.where(n < 0, 0.0, np.where(n >= len(q), 1.0, q[np.clip(n, 0, len(q) - 1)]))
    k = np.arange(-(len(q) + T)//T - 1, (lags + T)//T + 2) * T
    n, m = np.arange(T)[:, None, None], np.arange(lags + 1)[None, :, None]
    return np.prod(np.cos(np.pi/2 * (phase(n + m - k) - phase(n - k))), axis=2).mean(axis=0)


def msk(f, BT=None):
    """MSK, or GMSK if BT is given."""
    r = _msk_autocorrelation(BT)
    f = np.asarray(f, dtype=float)
    return np.maximum(r[0] + 2*np.cos(2*np.pi*f[..., None]*np.arange(1, len(r))) @ r[1:], 0)


def gmsk(f):
    return msk(f, 0.3)


def fsk2(f):
    """Incoherent 2FSK without its two tones, which carry half of the power."""
    f = np.asarray(f)
    return (rect(f - FSK_DF) + rect(f + FSK_DF))/4


PSD = {"bpsk": lambda f: rect(np.asarray(f) - CFO), "qpsk": lambda f: srrc(np.asarray(f) - CFO),
       "gmsk": lambda f: gmsk(np.asarray(f) - CFO)}

if __name__ == "__main__":
    from benchmark import roc_signals
    rng, N = np.random.default_rng(0), 4096
    total = {name: 0 for name in PSD}
    for _ in range(400):
        for name, x, _ in roc_signals(N, False, rng):
            x = x[:N]
            total[name] = total[name] + np.abs(np.fft.fft(x * np.hanning(N)))**2 / np.sum(np.hanning(N)**2) / np.mean(np.abs(x)**2) / 400
    f = np.fft.fftfreq(N)
    for name, psd in PSD.items():
        p = psd(f)
        strong = p > 1e-3 * p.max()
        ratio = total[name][strong] / p[strong]
        print(f"{name}: power {p.mean():.4f}, simulated/theory {ratio.mean():.3f} +- {ratio.std():.3f},"
              f" f = 0.05 + (0, .025, .05, .1): {np.round(psd(CFO + np.array([0, .025, .05, .1])), 4)}")
