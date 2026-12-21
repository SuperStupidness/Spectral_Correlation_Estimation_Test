"""Tests for custom_profile.py signature adaptation, sanity checks, profiling, and CLI."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np
import pytest

import custom_profile as cp
import profiles as pr
from scf_test.algorithm import fam_flattop, ssca_flattop


def _noise(N: int = 512, seed: int = 0) -> np.ndarray:
    """Unit-power complex white Gaussian noise."""
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(N) + 1j * rng.standard_normal(N)) / np.sqrt(2)


def test_adapt_signatures():
    """Adapter handles fs-before-Np, hop_ratio, alias params, 1D grids, swapped outputs, and coherence defaults."""
    x = _noise(512)

    # fs is the 2nd positional parameter of ssca_flattop, not Np
    ad_ssca = cp.adapt_estimator("scf_test.algorithm:ssca_flattop")
    S1, f1, a1 = ad_ssca(x, 32, window_1="hamming", window_2="boxcar")
    S0, f0, a0 = ssca_flattop(x, Np=32, window_1="hamming", window_2="boxcar")
    assert np.allclose(S1, S0) and np.allclose(f1, f0) and np.allclose(a1, a0)

    # Pickling roundtrip preserves subprocess isolation for max_np
    restored = pickle.loads(pickle.dumps(ad_ssca))
    assert np.allclose(restored(x, 32, window_1="hamming", window_2="boxcar")[0], S0)

    # FAM hop_ratio sets L = max(1, Np // hop_ratio)
    ad_fam = cp.adapt_estimator("scf_test.algorithm:fam_flattop", hop_ratio=8)
    Sf, _, _ = ad_fam(x, 32, window_1="hamming", window_2="boxcar")
    Sf0, _, _ = fam_flattop(x, Np=32, L=4, window_1="hamming", window_2="boxcar")
    assert np.allclose(Sf, Sf0)

    # Alias parameter name, coherence=True default, swapped (S, alpha, f), and 1D axes
    def custom_1d(sig, nperseg=32, coherence=True):
        """Estimator with nperseg alias, coherence=True default, and 1D axes."""
        S, f, a = pr.faster_sc_scd(sig, nperseg, window_1="hann")
        if coherence:
            S, f, a = pr.coherent(sig, nperseg, scd=pr.faster_sc_scd, options={"window_1": "hann"})
        return S, a[0], f[:, 0]

    ad_1d = cp.adapt_estimator(custom_1d, output_order="S,alpha,f")
    S_raw, f_2d, a_2d = ad_1d(x, 32)
    S_ref, _, _ = pr.faster_sc_scd(x, 32, window_1="hann")
    assert S_raw.shape == f_2d.shape == a_2d.shape == S_ref.shape
    assert np.allclose(S_raw, S_ref)

    # Coherence-only function works with coherence=True and rejects coherence=False
    def coh_only(sig, Np=32):
        """Estimator returning coherence without a coherence keyword."""
        return pr.coherent(sig, Np, scd=pr.ssca_scd, options={"window_1": "hamming"})

    ad_coh = cp.adapt_estimator(coh_only)
    assert ad_coh(x, 32, coherence=True)[0].shape == (32, 512)
    with pytest.raises(NotImplementedError):
        ad_coh(x, 32, coherence=False)


def test_options_for_windows():
    """Window option generation matches window_1/window_2, window, and rejects windowless estimators."""
    assert cp.options_for_windows("scf_test.algorithm:ssca_flattop", ["hamming", "flattop"]) == [
        {"window_1": "hamming", "window_2": "boxcar"},
        {"window_1": "flattop", "window_2": "boxcar"},
    ]
    assert cp.options_for_windows("new_algorithm:faster_sc", ["hann", "hamming"]) == [
        {"window": "hann"},
        {"window": "hamming"},
    ]
    with pytest.raises(ValueError):
        cp.options_for_windows("scf_test.algorithm:ssca", ["hamming"])


def test_check_estimator_valid_and_warnings():
    """Sanity check passes valid estimators and warns on narrower alpha coverage."""
    res = cp.check_estimator("scf_test.algorithm:ssca_flattop", N=512, Np=32, options=[{"window_1": "hamming"}])
    assert res.shape == (32, 512)
    assert all(0.7 <= v <= 1.3 for v in res.coherence_zero.values())
    assert not res.warnings

    # Built-in coherence mode passes cleanly
    res_bi = cp.check_estimator(
        "scf_test.algorithm:ssca_flattop",
        N=512,
        Np=32,
        options=[{"window_1": "hamming"}],
        normalizations=("builtin",),
    )
    assert 0.7 <= res_bi.coherence_zero["builtin"] <= 1.3

    # alpha_max=0.4 covers RATIO=(0.75, 1.0) BPSK 0.4 band [0.3, 0.4] with no warnings
    res_04 = cp.check_estimator("new_algorithm:faster_sc", N=512, Np=32, options=[{"window": "hann", "alpha_max": 0.4}])
    assert not res_04.warnings

    # alpha_max=0.25 misses BPSK 0.4 band [0.3, 0.4] and emits a warning
    res_warn = cp.check_estimator("new_algorithm:faster_sc", N=512, Np=32, fixed_kwargs={"alpha_max": 0.25})
    assert any("BPSK 0.4" in w for w in res_warn.warnings)


def test_check_estimator_catches_bad_outputs():
    """Sanity check rejects wrong scales, Hz ranges, NaNs, zeros, flat outputs, and bad tuples."""
    def scaled(x, Np=32):
        """Estimator scaled 50x too large."""
        S, f, a = pr.ssca_scd(x, Np)
        return 50.0 * S, f, a

    def hz_freq(x, Np=32):
        """Estimator returning frequency in Hz instead of normalized units."""
        S, f, a = pr.ssca_scd(x, Np)
        return S, f * 1000.0, a

    def bad_alpha(x, Np=32):
        """Estimator returning out-of-range cycle frequencies."""
        S, f, a = pr.ssca_scd(x, Np)
        return S, f, a * 5.0

    def has_nan(x, Np=32):
        """Estimator with a NaN entry."""
        S, f, a = pr.ssca_scd(x, Np)
        S = S.copy()
        S[0, 0] = np.nan
        return S, f, a

    def all_zero(x, Np=32):
        """Estimator returning zeros."""
        S, f, a = pr.ssca_scd(x, Np)
        return np.zeros_like(S), f, a

    def flat_ones(x, Np=32):
        """Estimator returning constant ones everywhere."""
        S, f, a = pr.ssca_scd(x, Np)
        return np.ones_like(S), f, a

    def wrong_tuple(x, Np=32):
        """Estimator returning only two values."""
        S, f, _ = pr.ssca_scd(x, Np)
        return S, f

    for bad_fn, match in (
        (scaled, "alpha=0"),
        (hz_freq, "f range"),
        (bad_alpha, "alpha range"),
        (has_nan, "NaN"),
        (all_zero, "zero"),
        (flat_ones, "not well below"),
        (wrong_tuple, "3-tuple"),
    ):
        with pytest.raises(ValueError, match=match):
            cp.check_estimator(bad_fn, N=512, Np=32)


def test_profile_estimator_direct_adapted_and_local(tmp_path):
    """End-to-end tiny profiles cover cost groups, normalizations, worst_false, allowed, and adapted reload."""
    x = _noise(512)

    # Direct importable estimator with non-window options creates per-group and per-normalization resources
    p_direct = cp.profile_estimator(
        "new_algorithm:faster_sc",
        name="my_faster_sc",
        options=[{"window": "hann", "alpha_max": 0.4}, {"window": "hamming", "alpha_max": 0.5}],
        Ns=(512,),
        nps=[16],
        trials=3,
        resource_Ns=(256,),
        directory=tmp_path,
        quiet=True,
    )
    assert p_direct.scd == "new_algorithm:faster_sc"
    assert {"group", "normalization"}.issubset(p_direct.resources.columns)
    assert len(p_direct.resources.group.unique()) == 2
    assert set(p_direct.resources.normalization) == set(pr.NORMALIZATIONS)

    loaded_direct = pr.Profile.load(tmp_path / "my_faster_sc.json")
    rec_direct = pr.recommend(512, profiles={"my_faster_sc": loaded_direct}, max_false=None)
    assert {"worst_false", "within_limits", "allowed"}.issubset(rec_direct.table.columns)
    assert rec_direct.estimator()(x)[0].shape[0] == rec_direct.Np
    pred_512 = loaded_direct.predict(512, 16, 0, "daniell")
    pred_2048 = loaded_direct.predict(2048, 16, 0, "daniell")
    assert pred_2048["storage_mib"] > pred_512["storage_mib"]

    # Adapted importable estimator with parameterized window survives JSON reload
    p_adapt = cp.profile_estimator(
        "scf_test.algorithm:ssca_flattop",
        name="my_kaiser",
        windows=[("kaiser", 8)],
        Ns=(512,),
        nps=[16],
        trials=3,
        resource_Ns=(256,),
        directory=tmp_path,
        quiet=True,
    )
    assert "adapter" in p_adapt.info and "check" in p_adapt.info
    loaded_adapt = pr.Profile.load(tmp_path / "my_kaiser.json")
    rec_adapt = pr.recommend(512, profiles={"my_kaiser": loaded_adapt}, max_false=None)
    est = cp.make_estimator(rec_adapt, profile=loaded_adapt)
    assert est(x)[0].shape == (16, 512)

    # Local closure using built-in coherence
    def local_coh(sig, Np=32):
        """Local coherence-only callable."""
        return pr.coherent(sig, Np, scd=pr.ssca_scd, options={"window_1": "hamming"})

    p_local = cp.profile_estimator(
        local_coh,
        name="local_coh",
        Ns=(512,),
        nps=[16],
        trials=3,
        normalizations=("builtin",),
        resource_Ns=(256,),
        save=False,
        quiet=True,
    )
    assert p_local.normalizations == ["builtin"]
    assert set(p_local.detection.normalization) == {"builtin"}


def test_validation_errors():
    """Invalid names, mixed normalizations, conflicting window args, bad windows, and invalid nps raise ValueError."""
    with pytest.raises(ValueError):
        cp.profile_estimator("profiles:ssca_scd", name="../bad", save=False, quiet=True)
    with pytest.raises(ValueError):
        cp.profile_estimator("profiles:ssca_scd", name="ok", normalizations=("daniell", "builtin"), save=False, quiet=True)
    with pytest.raises(ValueError):
        cp.profile_estimator("profiles:ssca_scd", name="ok", options=[{}], windows=["hamming"], save=False, quiet=True)
    with pytest.raises(ValueError):
        cp.profile_estimator("profiles:ssca_scd", name="ok", options=[{"window_1": 123}], save=False, quiet=True)
    with pytest.raises(ValueError):
        cp.profile_estimator("profiles:ssca_scd", name="ok", Ns=(512,), nps=[64], save=False, quiet=True)


def test_cli_check_and_profile(tmp_path):
    """CLI supports --check-only and end-to-end profile creation with non-window options."""
    rc_check = cp.main(["scf_test.algorithm:ssca_flattop", "--N", "512", "--nps", "32", "--check-only"])
    assert rc_check == 0

    rc_build = cp.main([
        "new_algorithm:faster_sc",
        "--name", "cli_fsc",
        "--N", "512",
        "--nps", "16",
        "--trials", "3",
        "--options", '[{"window": "hann", "alpha_max": 0.4}]',
        "--resource-Ns", "256",
        "--directory", str(tmp_path),
        "--quiet",
    ])
    assert rc_build == 0
    saved = pr.Profile.load(tmp_path / "cli_fsc.json")
    assert saved.name == "cli_fsc"
    assert saved.options == [{"window": "hann", "alpha_max": 0.4}]
    assert set(saved.detection.Np) == {16}
