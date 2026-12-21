"""Four spectral correlation estimators, under review before they go into scf_test/algorithm.py.

Merged from two independent implementations.

    faster_sc   Faster Spectral Correlation          Borghesani & Antoni, MSSP 111 (2018) 113-118
    fast_scp    Fast Smoothed Cyclic Periodogram     Chen et al., MSSP 223 (2025) 111851
    zssca       Zoom SSCA                            Napolitano, EUSIPCO 2025, 2677-2681
    zfam        Zoom FAM                             Tavares, Gerald & Goes, DSP 121 (2022) 103316

Run from the project root:

    from new_algorithm.new_algorithm import faster_sc, fast_scp, zssca, zfam

    Sx, f, alpha = faster_sc(signal, Np=64, alpha_max=0.5)
    Sx, f, alpha = fast_scp(signal, Np=64, alpha_range=(-0.5, 0.5))
    Sx, f, alpha = zssca(signal, Np=64, nu_range=(0, 0.25), alpha_range=(0.05, 0.15))
    Sx, f, alpha = zfam(signal, f_range=(0, 0.25), alpha_range=(0.05, 0.15), Np=64)

Conventions, the same for all four and for ssca / fam:

- Frequencies are normalized (fs = 1). Sx, f and alpha are 2D arrays of one shape, frequency along axis 0.
- Sx is the symmetric SCD: the correlation of X(f + alpha/2) with X(f - alpha/2), or with
  conj(X(alpha/2 - f)) when conjugate=True. Three of the papers use the asymmetric definition, whose frequency is
  nu = f + alpha/2; only the label changes between the two, S_asym(nu, alpha) = S_sym(nu - alpha/2, alpha).
- The phase is referred to the first sample of the signal.
- The conjugate SCD is computed as the cross SCD of x with z = conj(x), so each estimator is written once, for x and z.
- For a sampled signal (f, alpha) and (f +- 1/2, alpha +- 1) are the same point. Every value is labelled with its
  coordinates in the principal domain |f| + |alpha|/2 <= 1/2, so near the edge of the band, alpha can differ by 1
  from the range that was asked for.
- coherence=True divides by the Welch PSD, as ssca and fam do, and not by the normalization of each paper.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import pyfftw
import scipy.signal

from scf_test.algorithm import psd, spectral_correlation_to_coherence

_fft = pyfftw.interfaces.numpy_fft


def _second_signal(x, conjugate):
    """z such that the SCD wanted is the cross SCD of x and z."""
    return np.conj(x) if conjugate else x


def _window(name, length):
    """Periodic SciPy window, as in ssca_flattop and fam_flattop: for even lengths it is even about length // 2."""
    return scipy.signal.get_window(name, length)


def _check(signal, Np):
    x = np.asarray(signal).ravel()
    if Np < 2 or Np % 2:
        raise ValueError("Np must be even.")
    if len(x) < Np:
        raise ValueError("The signal is shorter than Np.")
    return x


def _grid(limits, points):
    """Equally spaced points on [limits[0], limits[1])."""
    if points < 1 or limits[1] < limits[0]:
        raise ValueError("A range must be (low, high) with low <= high, and have at least one point.")
    return limits[0] + np.arange(points) * (limits[1] - limits[0]) / points


def _points(limits, spacing):
    """Number of points needed on [limits[0], limits[1]) for a step no larger than spacing."""
    if limits[1] < limits[0]:
        raise ValueError("A range must be (low, high) with low <= high.")
    return max(1, int(np.ceil((limits[1] - limits[0]) / spacing - 1e-9)))


def _finish(Sx, f1, f2, signal, Np, conjugate, coherence):
    """Label each value by the frequencies of the pair it correlates, and normalize it if asked.

    f1 is the frequency of x and f2 that of z; both are first brought back to [-1/2, 1/2).
    """
    f1 = f1 - np.floor(f1 + 0.5)
    f2 = f2 - np.floor(f2 + 0.5)
    f, alpha = (f1 + f2) / 2, f1 - f2

    if coherence:
        Sx = spectral_correlation_to_coherence(psd(signal, L=Np, method="welch"), Sx, f, alpha, conjugate=conjugate)

    return Sx, f, alpha


def faster_sc(signal, Np=64, alpha_max=0.5, conjugate=False, coherence=False, window="hann"):
    """Faster Spectral Correlation: two STFTs, multiplied and transformed along time.

    The second STFT has its window multiplied by a Dirichlet kernel (Eqs. 2-3), which sums the 2P + 1 neighbouring
    channels that Fast-SC scans one at a time. Returns |alpha| <= alpha_max (-1/2 <= alpha < 1/2 for alpha_max = 0.5)
    and the whole band in frequency, so it also suits complex signals. The time grows with alpha_max.

    Differences from the paper:
    - The calibration K (Eq. 5) is conjugated. The product of Eq. 4 carries exp(+j 2 pi alpha n) over the window, so
      with Eq. 5 as printed the phase is wrong by a factor that depends on alpha. Magnitudes are the same.
    - The block shift R is the largest with 1/(2R) > alpha_max, and not R = floor(1/(2 alpha_max)). When
      1/(2 alpha_max) is an integer the latter puts alpha_max on the Nyquist limit of the frames, where a feature at
      +alpha_max also appears at -alpha_max. It is then lowered to a divisor of N, if there is one above R/2, so that
      the cycle frequencies are multiples of 1/N, and it is at most Np/4.
    - P = floor(Np/(2R)), the channels within the alias-free range |alpha| <= 1/(2R). The paper has (Np - 1)/(2R),
      which rounded down is one channel short when 2R divides Np.
    - At R = 1 the sum over p is over the Np distinct channels, since p = -Np/2 and Np/2 are the same one. The kernel
      is then Np at the centre of the window and 0 elsewhere, and the estimate is that of the SSCA with a boxcar g(n).
    - The signal is zero padded, so that there is a window centred on every R-th sample, as in ssca.
    """
    x = _check(signal, Np)
    if not 0 < alpha_max <= 0.5:
        raise ValueError("alpha_max must be in (0, 0.5].")
    N = len(x)
    z = _second_signal(x, conjugate)

    R = 1
    if alpha_max < 0.5:
        R = max(1, min(int(np.ceil(1 / (2 * alpha_max) - 1e-9)) - 1, Np // 4))
        R = next((r for r in range(R, (R - 1) // 2, -1) if N % r == 0), R)
    P = Np // (2 * R)
    M = int(np.ceil(N / R))

    w = _window(window, Np)
    n = np.arange(Np)
    p = np.arange(-P, P + 1 if R > 1 else P)
    # Eq. 3. Real: the sum is symmetric in p, and at R = 1 the unpaired p = -Np/2 gives +-1
    dirichlet = np.cos(2 * np.pi * np.outer(n - Np // 2, p) / Np).sum(axis=1)

    def stft(s, taper):
        # Frame m is centred on sample m R
        padded = np.pad(s, (Np // 2, (M - 1) * R + Np // 2 - N + 1))
        frames = np.lib.stride_tricks.sliding_window_view(padded, Np)[:M * R:R]
        return _fft.fft(frames * taper, axis=1)

    product = stft(x, w) * np.conj(stft(z, w * dirichlet))                     # (M, Np)
    Sx = _fft.fft(product, axis=0).T / M                                       # Eq. 4

    a = np.rint(np.fft.fftfreq(M) * M).astype(int)
    alpha = a / (M * R)
    # Conjugate of Eq. 5. Counting n from the centre of the window removes the delay of the zero padding too
    K = np.exp(2j * np.pi * np.outer(alpha, n - Np // 2)) @ (w**2 * dirichlet)
    Sx = Sx / K

    keep = np.flatnonzero(np.abs(alpha) <= alpha_max + 1e-12)
    keep = keep[np.argsort(alpha[keep])]
    order = np.argsort(np.fft.fftfreq(Np))
    nu = np.fft.fftfreq(Np)[order][:, None]
    Sx, alpha = Sx[np.ix_(order, keep)], alpha[keep][None, :]

    return _finish(Sx, np.broadcast_to(nu, Sx.shape), nu - alpha, x, Np, conjugate, coherence)


def _ols_block_length(Na, Nb):
    """Power of two minimizing the cost of the overlap-save convolution, Eq. 23."""
    largest = int(np.ceil(np.log2(Na + Nb - 1)))
    lengths = [2**i for i in range(int(np.ceil(np.log2(Nb))), largest + 1)] or [2**largest]

    def cost(M):
        Ns = np.ceil(Na / (M - Nb + 1))
        return (2 * Ns + 1) * M * np.log2(max(M, 2)) + Ns * M

    return min(lengths, key=cost)


def fast_scp(signal, Np=64, alpha_range=(-0.5, 0.5), conjugate=False, coherence=False):
    """Fast Smoothed Cyclic Periodogram: the cyclic periodogram averaged over Nb = N/Np frequency bins.

    For one frequency the average is a convolution along alpha of two pieces of the spectrum (Eq. 21), computed by
    overlap-save (Section 3.2) for all the frequencies at once. The cycle frequencies are the multiples of 1/N in
    alpha_range, or the next one above it if there is none. The frequencies nu are the multiples of 1/Np, less half a bin of 1/N when Nb is even: each is labelled
    with the exact middle of its Nb bins.

    Differences from the paper:
    - Eq. 19 is followed. Eqs. 21-22 as printed give its complex conjugate, over the band below nu and not above it.
    - The Nb bins are centred on nu. The paper starts them at nu, which shifts the estimate by 1/(2 Np).
    - The result is divided by N Nb. The 1/(L df) = 1/Nb of Algorithm 1 leaves out the 1/L of the periodogram.
    - The negative frequencies are kept (Algorithm 1, step 2 sets them to zero, for real signals), and all the
      frequencies are returned, so that complex signals can be used.
    - The optional second running mean of Section 3.3.1 is not applied.
    """
    x = _check(signal, Np)
    N = len(x)
    first = int(np.ceil(alpha_range[0] * N - 1e-9))
    Na = max(1, int(np.ceil(alpha_range[1] * N - 1e-9)) - first)
    if alpha_range[1] < alpha_range[0] or Na > N:
        raise ValueError("alpha_range must be (low, high) with low <= high, at most 1 wide.")

    X = _fft.fft(x)
    Z = _fft.fft(_second_signal(x, conjugate)) if conjugate else X

    Nb = max(1, round(N / Np))
    centre = np.rint(np.arange(-(Np // 2), Np // 2) * N / Np).astype(int)
    start = (centre - Nb // 2)[:, None]                         # first bin averaged, for each nu

    V = X[(start + np.arange(Nb)) % N]                          # the piece that stays in place
    M = _ols_block_length(Na, Nb)
    step = M - Nb + 1
    H = _fft.fft(V, n=M, axis=1)

    Sx = np.empty((Np, Na), dtype=complex)
    for i in range(0, Na, step):
        # The piece shifted by alpha, in order of increasing alpha. The first Nb - 1 outputs are discarded
        U = np.conj(Z[(start + Nb - 1 - first - i - np.arange(M)) % N])
        Y = _fft.ifft(_fft.fft(U, axis=1) * H, axis=1)[:, Nb - 1:]
        Sx[:, i:i + step] = Y[:, :Na - i]
    Sx /= N * Nb

    nu = np.broadcast_to((start + (Nb - 1) / 2) / N, Sx.shape)
    alpha = (first + np.arange(Na)) / N
    return _finish(Sx, nu, nu - alpha, x, Np, conjugate, coherence)


def zssca(signal, Np=64, nu_range=(-0.5, 0.5), alpha_range=(-0.5, 0.5), n_nu=None, n_alpha=None, conjugate=False,
          coherence=False, window_1="hamming", window_2="hamming"):
    """Zoom SSCA: ssca with its two FFTs replaced by chirp z-transforms over the bands wanted (Eq. 3.9).

    nu_range and n_nu set the channels, at nu = f + alpha/2 and not at f, so the region computed is a rectangle in
    (nu, alpha) and is slanted in (f, alpha). By default the spacings are those of ssca: 1/Np and 1/N. A spacing in
    alpha larger than 1/N can skip cycle frequencies. window_1 is h (length Np) and window_2 is g (length N).

    At its grid points the values are those of ssca_flattop with the same windows. Compared with it, the channels are
    not shifted down to zero frequency, so the second transform gives alpha itself; only the part of the exponential
    that refers the phase of each channel to the centre of its window is left.

    The channels are computed as the filters of Eq. 3.5, a few at a time, to keep the memory of a zoom small.
    """
    x = _check(signal, Np)
    N = len(x)
    n_nu = _points(nu_range, 1 / Np) if n_nu is None else n_nu
    n_alpha = _points(alpha_range, 1 / N) if n_alpha is None else n_alpha
    nu, alpha = _grid(nu_range, n_nu)[:, None], _grid(alpha_range, n_alpha)

    h = _window(window_1, Np)
    g = _window(window_2, N)
    taper = g / g.sum() * np.conj(_second_signal(x, conjugate))
    padded = np.pad(x, (Np // 2, Np // 2 - 1))[None, :]
    m = np.arange(Np) - Np // 2

    Sx = np.empty((n_nu, n_alpha), dtype=complex)
    per_block = max(1, 2**19 // (N + n_alpha))
    for i in range(0, n_nu, per_block):
        # Eq. 3.5 in the form of Eq. 3.6: x correlated with h(m) exp(-j 2 pi nu m)
        taps = h * np.exp(-2j * np.pi * nu[i:i + per_block] * m)
        channels = scipy.signal.oaconvolve(padded, taps[:, ::-1], mode="valid", axes=1)
        Sx[i:i + per_block] = scipy.signal.zoom_fft(channels * taper, alpha_range, m=n_alpha, fs=1, axis=1)

    return _finish(Sx, np.broadcast_to(nu, Sx.shape), nu - alpha, x, Np, conjugate, coherence)


def zfam(signal, f_range, alpha_range, Np=64, L=None, n_f=None, n_alpha=None, conjugate=False, coherence=False,
         window_1="hamming", window_2="boxcar"):
    """Zoom FAM: FAM on a regular grid over a rectangle in (f, alpha), with chirp z-transforms and no second FFT.

    Np is the segment length (NpSeg in the paper) and L the hop, Np/4 by default. The grid has n_f x n_alpha points,
    by default with spacings of at most 1/Np and 1/N. As in the paper the signal is not padded: the segments that fit
    are used, and the cycle frequency resolution is the inverse of the length they cover.

    Each point needs the spectra of the segments at f + alpha/2 and f - alpha/2. With steps df and dalpha, and
    df / (dalpha/2) = a/b in lowest terms, all of these fall on two lattices of step df/a, at indices a n + b m and
    a n + b (n_alpha - 1 - m). This contains the three cases of Table 1 and allows n_f and n_alpha to differ. When
    the two lattices line up and overlap, one transform serves both (the Single CTA of Section 3.2).

    When df is much larger than dalpha most of the lattice is never used, and for some grids there is no common
    lattice. Each frequency then gets its own pair of short transforms, which is not in the paper. The values are the
    same, and any grid is allowed.

    Differences from the paper: the sum over the segments is divided by the energy of the window, as in fam, so that
    the scale is that of a PSD, and a taper over the segments (window_2) is available; boxcar is the paper's sum.
    """
    x = _check(signal, Np)
    N = len(x)
    L = max(1, Np // 4) if L is None else int(L)
    if L < 1:
        raise ValueError("L must be at least 1.")
    n_f = _points(f_range, 1 / Np) if n_f is None else n_f
    n_alpha = _points(alpha_range, 1 / N) if n_alpha is None else n_alpha
    _grid(f_range, n_f), _grid(alpha_range, n_alpha)  # refuses reversed ranges and empty grids
    df = (f_range[1] - f_range[0]) / n_f
    dalpha = (alpha_range[1] - alpha_range[0]) / n_alpha

    segments = (N - Np) // L + 1
    w1 = _window(window_1, Np)
    w2 = _window(window_2, segments)
    w2 = w2 / w2.sum()
    z = _second_signal(x, conjugate)

    def demodulates(s, block, start, step, points):
        """Spectrum of some segments at start + i step, with the phase referred to the first sample of the signal."""
        frames = np.lib.stride_tricks.sliding_window_view(s, Np)[::L][block]
        spectrum = scipy.signal.czt(frames * w1, m=points, w=np.exp(-2j * np.pi * step), a=np.exp(2j * np.pi * start), axis=1)
        return spectrum * np.exp(-2j * np.pi * block[:, None] * L * (start + np.arange(points) * step))

    if (n_f > 1 and df == 0) or (n_alpha > 1 and dalpha == 0):
        raise ValueError("A range of zero width has a single point.")

    start_1 = f_range[0] + alpha_range[0] / 2
    start_2 = f_range[0] - (alpha_range[0] + (n_alpha - 1) * dalpha) / 2

    if n_f == 1 or n_alpha == 1:
        a, b = int(n_f > 1), int(n_alpha > 1)          # a single row, column or point needs no common lattice
        step = df if a else dalpha / 2
        exact = True
    else:
        ratio = 2 * df / dalpha
        fraction = Fraction(ratio).limit_denominator(64)
        a, b = fraction.numerator, fraction.denominator
        step = df / a if a else 0
        exact = a > 0 and abs(a / b - ratio) <= 1e-9 * ratio
    size = a * (n_f - 1) + b * (n_alpha - 1) + 1
    common = exact and (size == max(n_f, n_alpha) or 2 * size <= n_f * (Np + n_alpha))

    single = False
    if common:
        offset = (start_1 - start_2) / step if step else np.inf
        shift = round(offset) if step else 0
        single = not conjugate and abs(offset - shift) < 1e-6 and abs(shift) < size
        points = size + abs(shift) if single else size
    else:
        points = n_alpha

    # A few segments at a time: all of them at once would take segments x points values, which can be gigabytes
    per_block = max(1, 2**20 // points)
    m = np.arange(n_alpha)
    Sx = np.zeros((n_f, n_alpha), dtype=complex)
    for first in range(0, segments, per_block):
        block = np.arange(first, min(first + per_block, segments))
        if single:
            both = demodulates(x, block, min(start_1, start_2), step, points)
            X1, X2 = both[:, max(shift, 0):], both[:, max(-shift, 0):]
        elif common:
            X1 = demodulates(x, block, start_1, step, points)
            X2 = demodulates(z, block, start_2, step, points)
        for n in range(n_f):
            if common:
                product = X1[:, a * n + b * m] * np.conj(X2[:, a * n + b * (n_alpha - 1 - m)])
            else:
                product = (demodulates(x, block, start_1 + n * df, dalpha / 2, n_alpha)
                           * np.conj(demodulates(z, block, start_2 + n * df, dalpha / 2, n_alpha)[:, ::-1]))
            Sx[n] += w2[block] @ product
    Sx /= np.sum(w1**2)

    f, alpha = _grid(f_range, n_f)[:, None], _grid(alpha_range, n_alpha)
    return _finish(Sx, f + alpha / 2, f - alpha / 2, x, Np, conjugate, coherence)
