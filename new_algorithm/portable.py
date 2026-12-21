"""NumPy/SciPy-only copies of the profiled estimators, and export_code() that joins those one recommendation needs."""
import inspect

import numpy as np
from scipy import fft, signal as sp


def ssca_scd(x, Np, window_1="hamming", window_2="boxcar", conjugate=False):
    """SCD by the strip spectral correlation analyzer: (S, f, alpha), each of shape (Np, N)."""
    N, pad = len(x), Np//2
    a, g = sp.get_window(window_1, Np)[:, None], sp.get_window(window_2, N)
    k, n, q = np.arange(Np)[:, None] - Np//2, np.arange(N), np.arange(N) - N//2
    X = np.lib.stride_tricks.sliding_window_view(np.pad(x, (pad, pad)), N)[:Np] * a
    X = fft.fftshift(fft.fft(X, axis=0), axes=0)
    X *= np.exp(-2j*np.pi*((n - pad)*k % Np)/Np)                 # shift each channel to baseband
    X *= (x if conjugate else np.conj(x)) * g/np.sum(g)
    S = fft.fftshift(fft.fft(X, axis=1), axes=1)
    return S, k/(2*Np) - q/(2*N), k/Np + q/N


def fam_scd(x, Np, window_1="hamming", window_2="boxcar", hop_ratio=4, conjugate=False):
    """SCD by the FFT accumulation method, window hop L = Np/hop_ratio samples: (S, f, alpha), each of shape (Np, Np*len(q))."""
    N, L = len(x), max(1, Np//hop_ratio)
    P = N//L                                                     # number of hops
    pad = (Np - (N - P*L))//2
    a, g = sp.get_window(window_1, Np)[:, None], sp.get_window(window_2, P)
    frames = np.pad(x, (pad, pad))[np.arange(Np)[:, None] + L*np.arange(P)] * a/np.sqrt(np.sum(a**2))
    phase = np.exp(-2j*np.pi*(np.arange(Np)[:, None] - Np//2)*np.arange(P)*L/Np)
    X = fft.fftshift(fft.fft(frames, axis=0), axes=0) * phase
    Z = fft.fftshift(fft.fft(np.conj(frames), axis=0), axes=0) * phase if conjugate else X
    Z = np.conj(Z) * g/np.sum(g)
    half = P*L//(2*Np)
    k, l, q = np.arange(Np)[:, None, None], np.arange(Np)[:, None], np.arange(-half, half)
    S = np.empty((Np, Np, 2*half), dtype=complex)
    for i in range(Np):
        S[i] = fft.fft(X[i]*Z, axis=1)[:, q]
    f, alpha = np.broadcast_to((k + l - Np)/(2*Np), S.shape), (k - l)/Np + q/(P*L)
    S[np.abs(f) + np.abs(alpha/2) > 0.5] = 0                     # keep the principal diamond
    return S.reshape(Np, -1), f.reshape(Np, -1), alpha.reshape(Np, -1)


def fast_scp_scd(x, Np, conjugate=False):
    """SCD by the fast smoothed cyclic periodogram, averaged over N/Np bins: (S, f, alpha), each of shape (Np, N)."""
    N = len(x)
    Nb, first = max(1, round(N/Np)), -(N//2)
    X = fft.fft(x)
    Z = fft.fft(np.conj(x)) if conjugate else X
    start = (np.rint(np.arange(-(Np//2), Np//2)*N/Np).astype(int) - Nb//2)[:, None]
    sizes = [2**i for i in range(int(np.ceil(np.log2(Nb))), int(np.ceil(np.log2(N + Nb - 1))) + 1)]
    blocks = lambda M: np.ceil(N/(M - Nb + 1))
    M = min(sizes, key=lambda M: (2*blocks(M) + 1)*M*np.log2(max(M, 2)) + blocks(M)*M)   # cheapest overlap-save block
    step, H = M - Nb + 1, fft.fft(X[(start + np.arange(Nb)) % N], n=M, axis=1)
    S = np.empty((Np, N), dtype=complex)
    for i in range(0, N, step):
        U = np.conj(Z[(start + Nb - 1 - first - i - np.arange(M)) % N])
        S[:, i:i + step] = fft.ifft(fft.fft(U, axis=1)*H, axis=1)[:, Nb - 1:][:, :N - i]
    wrap = lambda v: v - np.floor(v + 0.5)
    nu = (start + (Nb - 1)/2)/N
    f1, f2 = wrap(np.broadcast_to(nu, S.shape)), wrap(nu - (first + np.arange(N))/N)
    return S/(N*Nb), (f1 + f2)/2, f1 - f2


def daniell_psd(x, Np):
    """Periodogram smoothed over about N/Np bins, in FFT order."""
    N = len(x)
    M = max(3, N//Np) | 1                                        # odd length
    h = M//2
    s = sp.oaconvolve(np.abs(fft.fftshift(fft.fft(x)))**2/N, np.ones(M)/M)
    P = np.empty(N)
    P[:h], P[h:-h], P[-h:] = s[M-1], s[M-1:-(M-1)], s[-(M-1)]
    return fft.ifftshift(P)


def welch_psd(x, Np):
    """Average periodogram of Hann-windowed blocks of Np samples with half overlap, in FFT order."""
    N, hop, w = len(x), Np//2, np.hanning(Np)
    K = N//hop
    blocks = np.pad(x, (0, Np - (N - K*hop)))[hop*np.arange(K)[:, None] + np.arange(Np)]
    return np.mean(np.abs(fft.fft(blocks*w, axis=1))**2, axis=0)/np.sum(w**2)


def cdp(C, alpha):
    """Cyclic domain profile: largest |C| over f for each cycle frequency."""
    a, i = np.unique(np.round(alpha.ravel(), 10), return_inverse=True)
    peak = np.zeros(len(a))
    np.maximum.at(peak, i.ravel(), np.abs(C).ravel())
    return a, peak


SCD = {"profiles:ssca_scd": ssca_scd, "profiles:fam_scd": fam_scd, "profiles:fast_scp_scd": fast_scp_scd}
PSD = {"daniell": daniell_psd, "welch": welch_psd}

WRAPPER = '''def coherence(x, {signature}):
    """Spectral coherence: (C, f, alpha), frequencies as fractions of the sampling rate."""
    x = np.asarray(x).ravel()
    if Np < 2 or Np % 2 or len(x) < 4*Np:
        raise ValueError("Np must be positive, even and at most len(x)/4")
    x = np.pad(x, (0, len(x) % 2))
    S, f, alpha = {scd}(x, {arguments})
    P = {psd}(x, Np)
    i = lambda v: np.rint(v*len(P)).astype(int) % len(P)
    return S/np.sqrt(P[i(f + alpha/2)]*P[i(alpha/2 - f if conjugate else f - alpha/2)]), f, alpha
'''


def export_code(rec):
    """Standalone NumPy/SciPy source of a Recommendation: coherence(x) with its settings as defaults, and cdp()."""
    if not isinstance(rec.scd, str) or rec.scd not in SCD or rec.normalization not in PSD:
        raise NotImplementedError(f"no portable code for {rec.estimator_name!r} with {rec.normalization!r} normalization; "
                                  "only the built-in SSCA, FAM and Fast SCP have it, so use estimator() instead")
    scd, psd = SCD[rec.scd], PSD[rec.normalization]
    option = {k: tuple(v) if isinstance(v, list) else v for k, v in rec.option.items()}
    if scd is fam_scd and option.get("hop_ratio") is None:
        from profiles import safe_hop
        option["hop_ratio"] = safe_hop(option.get("window_1", "hamming"))
    defaults = {k: p.default for k, p in inspect.signature(scd).parameters.items() if k not in ("x", "Np")}
    if unknown := set(option) - set(defaults):
        raise NotImplementedError(f"portable {scd.__name__} has no option {unknown}")
    values = {"Np": rec.Np, **defaults, **option, "conjugate": rec.conjugate}
    wrapper = WRAPPER.format(signature=", ".join(f"{k}={v!r}" for k, v in values.items()), scd=scd.__name__,
                             arguments=", ".join(["Np"] + [f"{k}={k}" for k in values if k != "Np"]), psd=psd.__name__)
    chosen = f" recommended for N = {rec.N}" if rec.N else ""
    head = (f"# {rec.estimator_name} coherence{chosen}, {rec.normalization} normalization\n"
            "import numpy as np\nfrom scipy import fft, signal as sp\n")
    parts = [head] + [inspect.getsource(g) for g in (scd, psd, cdp)] + [wrapper]
    note = "" if rec.conjugate else "   (skip a near 0 and +-1, where coherence is always about 1)"
    return "\n\n".join(parts) + f"\n\n# C, f, alpha = coherence(x); a, peak = cdp(C, alpha){note}\n"
