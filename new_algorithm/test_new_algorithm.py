"""Tests of new_algorithm.py against the definitions and ssca_flattop."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest
from scipy.signal import get_window

import scf_test.tests as project
from new_algorithm import fast_scp, faster_sc, zfam, zssca
from scf_test.algorithm import ssca_flattop

FULL = {"faster_sc": faster_sc, "fast_scp": fast_scp, "zssca": zssca}
CONJ = pytest.mark.parametrize("conj", [False, True])


def bpsk(N, cfo=0.05, noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    return (np.repeat(rng.choice([-1.0, 1.0], N // 10 + 1), 10)[:N] * np.exp(2j * np.pi * cfo * np.arange(N))
            + noise * (rng.normal(size=N) + 1j * rng.normal(size=N)))


def sample(result, count=40):
    """Some values, with the frequencies of x and z that each one correlates."""
    S, f, alpha = result
    i = np.random.default_rng(1).integers(0, S.size, count)
    return S.ravel()[i], (f + alpha / 2).ravel()[i], (f - alpha / 2).ravel()[i]


def close(value, reference, tolerance=1e-10):
    assert np.abs(value - reference).max() <= tolerance * np.abs(reference).max()


@CONJ
@pytest.mark.parametrize("settings", [{}, dict(nu_range=(-.11, .27), alpha_range=(.03, .31), n_nu=7, n_alpha=33),
                                      dict(nu_range=(-.1, .3), alpha_range=(-.3, -.2), n_nu=2),
                                      dict(nu_range=(.1, .1), alpha_range=(.1, .1)), dict(alpha_range=(.6, .8))])
def test_zssca_direct(conj, settings):
    N, Np = 300, 16
    x = bpsk(N)
    z = x.conj() if conj else x
    h, g = get_window("hamming", Np), get_window("hamming", N)
    g, m, n, padded = g / g.sum(), np.arange(-Np // 2, Np // 2), np.arange(N), np.pad(x, Np // 2)
    S, f1, f2 = sample(zssca(x, Np=Np, conjugate=conj, **settings))
    close(S, np.array([sum(h[i] * np.exp(-2j * np.pi * a * k)
                           * np.sum(padded[n + k + Np // 2] * z.conj() * g * np.exp(-2j * np.pi * (a - b) * n))
                           for i, k in enumerate(m)) for a, b in zip(f1, f2)]))


@CONJ
@pytest.mark.parametrize("f_range, alpha_range, n_f, n_alpha", [
    ((0, .25), (0, .25), 8, 8), ((0, .125), (.05, .3), 8, 8), ((-.2, .1), (-.15, .15), 9, 9), ((0, .3), (.1, .2), 10, 10),
    ((0, .25), (.0625, .1875), None, None), ((.2, .45), (.5, .75), 8, 8), ((-.5, .5), (.1, .11), 16, 5),
    ((0, .1), (.05, .05 + .1 / np.pi), 9, 11), ((0, .2), (.1, .1), 8, 1), ((.1, .1), (0, .2), 1, 8), ((.1, .1), (.1, .1), 1, 1)])
def test_zfam_direct(conj, f_range, alpha_range, n_f, n_alpha):
    N, Np, L = 301, 16, 4
    x = bpsk(N)
    z = x.conj() if conj else x
    w, n = get_window("hamming", Np), np.arange(Np)
    starts = range(0, N - Np + 1, L)
    S, f1, f2 = sample(zfam(x, f_range, alpha_range, Np=Np, n_f=n_f, n_alpha=n_alpha, conjugate=conj))
    close(S, np.array([np.mean([np.sum(w * x[s:s + Np] * np.exp(-2j * np.pi * a * (s + n)))
                                * np.conj(np.sum(w * z[s:s + Np] * np.exp(-2j * np.pi * b * (s + n)))) for s in starts])
                       / np.sum(w**2) for a, b in zip(f1, f2)]))


@CONJ
@pytest.mark.parametrize("N, alpha_range", [(512, (-.5, .5)), (512, (.06, .19)), (500, (-.5, .5)), (513, (.1, .1)), (512, (.6, .8))])
def test_fast_scp_direct(conj, N, alpha_range):
    Np = 16
    x = bpsk(N)
    X, Z = np.fft.fft(x), np.fft.fft(x.conj() if conj else x)
    Nb = round(N / Np)
    S, f1, f2 = sample(fast_scp(x, Np=Np, alpha_range=alpha_range, conjugate=conj))
    first = np.rint(f1 * N - (Nb - 1) / 2).astype(int)
    a = np.rint((f1 - f2) * N).astype(int)
    close(S, sum(X[(first + i) % N] * Z[(first + i - a) % N].conj() for i in range(Nb)) / N / Nb)


@CONJ
@pytest.mark.parametrize("N, alpha_max, R", [(256, .25, 1), (256, .2, 2), (256, .1, 4), (250, .1, 2), (257, .09, 4), (256, .03, 4)])
def test_faster_sc_direct(conj, N, alpha_max, R):
    """Against Fast-SC's sum over the scanned channels, calibrated the same way. R = 1 is covered by the SSCA test."""
    Np = 16
    x = bpsk(N)
    m, w = np.arange(-Np // 2, Np // 2), get_window("hann", Np)
    padded, centres = np.pad(x, Np), np.arange(0, N, R)
    z = padded.conj() if conj else padded
    S, f1, f2 = sample(faster_sc(x, Np=Np, alpha_max=alpha_max, conjugate=conj), 25)
    if R == 1:
        channels = np.arange(-Np // 2, Np // 2)
    else:
        channels = np.arange(-(Np // (2 * R)), Np // (2 * R) + 1)
    segments = centres[:, None] + m + Np
    reference = []
    for a, b in zip(f1, f2):
        alpha, X = a - b, (w * padded[segments]) @ np.exp(-2j * np.pi * a * m)
        total = sum(np.sum(X * np.conj((w * z[segments]) @ np.exp(-2j * np.pi * (a - p / Np) * m))
                           * np.exp(-2j * np.pi * alpha * centres)) for p in channels) / len(centres)
        reference.append(total / sum(np.sum(w**2 * np.exp(2j * np.pi * (alpha - p / Np) * m)) for p in channels))
    close(S, np.array(reference))


@CONJ
@pytest.mark.parametrize("func, windows", [(faster_sc, ("hann", "boxcar")), (zssca, ("hamming", "hamming")), (zssca, ("flattop", "boxcar"))])
def test_same_as_ssca_flattop(conj, func, windows):
    x = bpsk(2048)
    settings = dict(window=windows[0]) if func is faster_sc else dict(window_1=windows[0], window_2=windows[1])
    for coherence in (False, True):
        tables = []
        for S, f, alpha in (func(x, conjugate=conj, coherence=coherence, **settings),
                            ssca_flattop(x, conjugate=conj, coherence=coherence, window_1=windows[0], window_2=windows[1])):
            keys = np.rint(np.stack([(f + alpha / 2).ravel(), (f - alpha / 2).ravel()]) * 2048).astype(int) % 2048
            # Welch bins are ambiguous for a frequency half way between two of them, so compare elsewhere
            sure = (keys % 32 != 16).all(axis=0)
            tables.append(dict(zip(zip(*keys[:, sure].tolist()), S.ravel()[sure])))
        assert tables[0].keys() == tables[1].keys()
        close(np.array([tables[0][k] for k in tables[1]]), np.array(list(tables[1].values())), 1e-9)


def test_no_alias_at_alpha_max():
    """Two tones 0.1 apart: the feature is at +0.1 for nu = 0.2, and must not show up at -0.1 (found by Gemini)."""
    n = np.arange(2000)
    S, f, alpha = faster_sc(np.exp(.4j * np.pi * n) + np.exp(.2j * np.pi * n), Np=64, alpha_max=.1)
    near = np.abs(f + alpha / 2 - .2) < 1 / 64
    peak = np.abs(S[near & (np.abs(alpha - .1) < 1e-9)]).max()
    assert peak > 20 and np.abs(S[near & (np.abs(alpha + .1) < 1e-9)]).max() < 0.01 * peak


@pytest.mark.parametrize("N", [1024, 1001])
@pytest.mark.parametrize("name", [*FULL, "zfam"])
def test_scale_labels_and_real_input(name, N):
    # For odd N the default grid of zssca has no alpha = 0, so both zooms are given a range that has it
    zoom = (-32 / N, 32 / N)
    func = {"zssca": lambda x, **k: zssca(x, alpha_range=zoom, **k), "zfam": lambda x, **k: zfam(x, (-.5, .5), zoom, **k)}.get(name, FULL.get(name))
    level = []
    for seed in range(20):
        S, f, alpha = func(np.random.default_rng(seed).normal(size=N), Np=32)
        assert S.shape == f.shape == alpha.shape and np.isfinite(S).all()
        assert (np.abs(f) + np.abs(alpha) / 2).max() <= 0.5 + 1e-12
        level.append(S[np.abs(alpha) < 1e-12].real.mean())
    assert abs(np.mean(level) - 1) < 0.05  # power spectral density of unit white noise


@CONJ
@pytest.mark.parametrize("name", FULL)
def test_project_phase_structure(name, conj):
    passed, _ = project.phase_structure_test(FULL[name], Np=128, conjugate=conj, rng=np.random.default_rng(2), no_of_run=3)
    assert passed


@pytest.mark.parametrize("func", [lambda **k: zssca(bpsk(256), **k), lambda **k: zfam(bpsk(256), (0, .1), **k)])
@pytest.mark.parametrize("settings", [dict(alpha_range=(.2, .1), n_alpha=8), dict(alpha_range=(.1, .2), n_alpha=0)])
def test_refuses_reversed_or_empty_grid(func, settings):
    with pytest.raises(ValueError):
        func(**settings)
