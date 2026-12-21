"""Tests of parameter_selection.py and profiles.py."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np
import pandas as pd
import pytest

import parameter_selection as ps
import profiles as pr
from new_algorithm import fast_scp
from scf_test.algorithm import fam_flattop, ssca_flattop


def noise(N=2048, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(N) + 1j*rng.standard_normal(N)


def test_weights():
    assert ps.signal_weights() == pytest.approx(dict.fromkeys(ps.LEVELS, 1/3))
    assert ps.signal_weights("low") == {"high": 0, "medium": 0, "low": 1}
    assert ps.signal_weights({"high": 1, "LOW": 3})["low"] == pytest.approx(0.75)
    assert ps.signal_weights("high", modulation="gmsk")["low"] == 1
    assert ps.signal_weights(modulation="srrc_qpsk", roll_off=0.35)["medium"] == pytest.approx(1)
    assert ps.signal_weights(modulation="srrc_qpsk", roll_off=0.2) == pytest.approx({"high": 0, "medium": 0.4, "low": 0.6})
    for bad in (dict(redundancy={"high": -1}), dict(redundancy={"hgh": 1}), dict(redundancy="none"), dict(modulation="ofdm"),
                dict(modulation="srrc_qpsk"), dict(modulation="srrc_qpsk", roll_off=5)):
        with pytest.raises(ValueError):
            ps.signal_weights(**bad)


def test_extra_signal_weights():
    used = lambda **k: {level: w for level, w in ps.signal_weights(**k).items() if w > 0}
    assert used(modulation="msk", extra=True) == {"msk": 1} and used(modulation="msk") == {"medium": 1}
    assert used(modulation="fsk2", extra=True) == {"2fsk": 1} and used(modulation="fsk2") == {"high": 1}
    assert used(modulation="srrc_qpsk", roll_off=0.22, extra=True) == {"srrc 0.22": 1}
    assert used(modulation="srrc_qpsk", roll_off=0.16, extra=True) == pytest.approx({"low": 0.5, "srrc 0.22": 0.5})
    assert used(modulation="srrc_8psk", roll_off=0) == {"low": 1} and used(modulation="rect_16qam") == {"high": 1}
    for name in ps.MODULATIONS:
        for extra in (False, True):
            assert sum(ps.signal_weights(modulation=name, roll_off=0.3, extra=extra).values()) == pytest.approx(1)


def test_weighted_auc_drops_missing_level():
    with pytest.warns(UserWarning):
        value = ps.weighted_auc({"bpsk": 0.9, "qpsk": 0.6, "gmsk": 0.8}, ps.signal_weights(),
                                levels={"bpsk": "high", "qpsk": "low", "gmsk": "low"})
    assert value == pytest.approx((0.9 + 0.7)/2)


def test_coherent_matches_project():
    x = noise()
    flat = {"window_1": "flattop", "window_2": "boxcar"}
    for conjugate in (False, True):
        assert np.allclose(pr.coherent(x, 64, conjugate=conjugate, scd=pr.ssca_scd, options=flat, normalization="welch")[0],
                           ssca_flattop(x, Np=64, conjugate=conjugate, coherence=True)[0])
        assert np.allclose(pr.coherent(x, 32, conjugate=conjugate, scd=pr.fam_scd, options=flat, normalization="welch")[0],
                           fam_flattop(x, Np=32, L=4, conjugate=conjugate, coherence=True)[0])
        assert np.allclose(pr.coherent(x, 32, conjugate=conjugate, scd=pr.fast_scp_scd, normalization="welch")[0],
                           fast_scp(x, Np=32, conjugate=conjugate, coherence=True)[0])
    C, _, alpha = pr.coherent(noise(8192), 64, scd="profiles:ssca_scd")
    assert np.median(np.abs(C[np.abs(alpha) < 0.5/8192])) == pytest.approx(1, abs=0.1)


def test_conjugate_trials_find_the_feature():
    sources, _ = pr._draw(4096, np.random.default_rng(2), 0, {k: [10.0]*3 for k in pr.CONJUGATE_FEATURES}, conjugate=True)
    for k, (x, y, a) in sources.items():
        signal, random = (np.abs(C[np.abs(alpha - a) <= 0.5/4096 + 1e-12]).max() for C, _, alpha in (
            pr.coherent(v, 64, conjugate=True, scd=pr.ssca_scd, options={"window_1": "hamming"}, normalization="welch") for v in (x, y)))
        assert signal > 2*random, k
    peaks = pr.detection_trials(pr.ssca_scd, [{"window_1": "hamming"}], 1024, [16], 3, seed=1, conjugate=True,
                                snrs={k: [0.0]*3 for k in pr.CONJUGATE_FEATURES})
    rows = pr.summarize(peaks, 1024, [16], [{"window_1": "hamming"}], conjugate=True)
    assert [r["feature"] for r in rows[:len(pr.CONJUGATE_FEATURES)]] == list(pr.CONJUGATE_FEATURES)


def test_extra_signals_have_the_theoretical_psd():
    rng, n, M = np.random.default_rng(0), 2**19, 256
    window = np.hanning(M)
    for name, (generate, true_psd, _) in pr.EXTRA_SOURCES.items():
        x = generate(n//10 + 60, rng)
        stretch = len(x)/(len(x) - 1)                              # the FSK generators' time axis ends at len(x)
        x = x[:n]/np.sqrt(np.mean(np.abs(x)**2))
        for f in pr.TONES.get(name, ()):
            line = np.exp(2j*np.pi*f*stretch*np.arange(n))
            assert abs(np.mean(x*line.conj())) == pytest.approx(0.5, abs=0.02)
            x = x - 0.5*line
        measured = np.mean(np.abs(np.fft.fft(x.reshape(-1, M)*window, axis=1))**2, axis=0)/np.sum(window**2)
        leakage = np.abs(np.fft.fft(window, M*16))**2
        theory = np.fft.ifft(np.fft.fft(true_psd(np.arange(M*16)/(M*16)))*np.fft.fft(leakage)).real[::16]/leakage.sum()
        strong = theory > 0.02*theory.max()
        assert np.allclose(measured[strong]/theory[strong], 1, atol=0.12), name


def test_extra_trials_find_the_feature():
    sources, _ = pr._draw(4096, np.random.default_rng(2), 0, {k: [15.0]*3 for k in pr.EXTRA_SIGNALS}, extra=True)
    for k, (x, y, a) in sources.items():
        signal, random = (np.abs(C[np.abs(alpha - a) <= 0.5/4096 + 1e-12]).max() for C, _, alpha in (
            pr.coherent(v, 64, scd=pr.ssca_scd, options={"window_1": "hamming"}) for v in (x, y)))
        assert signal > 1.8*random, k
    with pytest.raises(ValueError):
        pr.signal_group(conjugate=True, extra=True)


def test_extra_levels_are_used_once_tested():
    tested, old = fake("tested", 0.8, 0.02), fake("old", 0.7, 0.02)
    rows = tested.detection.iloc[:1]
    tested.detection = pd.concat([tested.detection, *(rows.assign(feature=f, level=level, real=0.9) for f, level in pr.EXTRA_SIGNALS.items())])
    assert pr.recommend(4096, profiles={"a": tested}).row["score"] == pytest.approx(0.8)
    r = pr.recommend(4096, profiles={"a": tested}, modulation="msk")
    assert r.row["score"] == pytest.approx(0.9) and "msk 100%" in str(r) and "used instead" not in str(r)
    r = pr.recommend(4096, profiles={"a": tested, "b": old}, modulation="msk")
    assert r.row["score"] == pytest.approx(0.8) and "used instead" in str(r)
    assert "used instead" not in str(pr.recommend(4096, profiles={"b": old}, modulation="srrc_16qam", roll_off=0.1))


def test_conjugate_modulations():
    conj = fake("conj", 0.7, 0.01)
    conj.conjugate = True
    for name, message in (("rect_8psk", "no conjugate"), ("srrc_16qam", "no conjugate"), ("msk", "do not cover"), ("ofdm", "must be one of")):
        with pytest.raises(ValueError, match=message):
            pr.recommend(4096, profiles={"c": conj}, conjugate=True, modulation=name, roll_off=0.35)
    assert pr.recommend(4096, profiles={"c": conj}, conjugate=True, modulation="rect_4ask").estimator_name == "c"


def test_conjugate_profiles(tmp_path):
    conj = fake("conj", 0.7, 0.01)
    conj.conjugate = True
    both = {"conj": conj, "plain": fake("plain", 0.9, 0.01)}
    r = pr.recommend(4096, profiles=both, conjugate=True)
    assert r.estimator_name == "conj" and r.estimator().keywords["conjugate"]
    assert r.estimator()(noise(4096))[0].shape == (64, 4096)
    assert pr.recommend(4096, profiles=both).estimator_name == "plain"
    with pytest.raises(ValueError):
        pr.recommend(4096, profiles=both, conjugate=True, modulation="srrc_qpsk", roll_off=0.35)
    with pytest.raises(FileNotFoundError):
        pr.recommend(4096, profiles={"plain": both["plain"]}, conjugate=True)
    assert pr.Profile.load(conj.save(tmp_path)).conjugate


@pytest.mark.parametrize("conjugate", [False, True])
@pytest.mark.parametrize("scd", [pr.ssca_scd, pr.fam_scd, pr.faster_sc_scd])
def test_peaks_are_the_coherence(scd, conjugate):
    x, option, a = noise(4096), {"window_1": "hamming"}, 0.0913
    output = pr._call(scd, x, 64, option, pr.NORMALIZATIONS, conjugate)
    d = np.abs(output[2] - a)
    i = np.flatnonzero(d <= max(0.5/4096, d.min()))
    mine = pr._peaks(output, pr._psds(x, 64, pr.NORMALIZATIONS), {"f": i}, conjugate)[:, 0]
    for value, normalization in zip(mine, pr.NORMALIZATIONS):
        C = pr.coherent(x, 64, conjugate=conjugate, scd=scd, options=option, normalization=normalization)[0]
        assert value == pytest.approx(np.abs(C).ravel()[i].max())
    with pytest.raises(ValueError):
        pr.coherent(x, 64, scd=scd, options={**option, "conjugate": True})


def fake(name, score, time, false=0.5, memory=10.0):
    """Profile with one Np and one option, every feature at `score`."""
    detection = pd.DataFrame([{"N": 4096, "Np": 64, "option": 0, "normalization": "daniell", "feature": f, "level": level,
                               "trials": 10, "real": score, "false": false, "noise": score}
                              for f, level in pr.FEATURES.items()])
    resources = pd.DataFrame([{"N": n, "Np": 64, "peak_mib": memory*n/4096, "storage_mib": n/512, "time_s": time*n/4096}
                              for n in (1024, 4096)])
    return pr.Profile(name, "profiles:ssca_scd", [{"window_1": "hamming"}], ["daniell"], detection, resources)


def test_profile_selection(tmp_path):
    profiles = {"good": fake("good", 0.80, 0.05), "near": fake("near", 0.798, 0.01), "bad": fake("bad", 0.6, 0.001)}
    assert pr.recommend(4096, profiles=profiles).estimator_name == "near"
    assert pr.recommend(4096, profiles=profiles, tolerance=0.001).estimator_name == "good"
    assert pr.recommend(4096, profiles=profiles, max_time=0.005).estimator_name == "bad"
    assert pr.recommend(4096, profiles={**profiles, "cheat": fake("cheat", 0.9, 0.001, false=0.7)},
                        max_false=0.55).estimator_name == "near"
    twin = {"slow": fake("slow", 0.80, 0.0105), "quick": fake("quick", 0.797, 0.01)}
    assert pr.recommend(4096, profiles=twin).estimator_name == "slow"
    assert pr.recommend(4096, profiles=twin, time_tolerance=0).estimator_name == "quick"
    with pytest.raises(ValueError):
        pr.recommend(4096, profiles=profiles, max_memory=1)
    with pytest.raises(ValueError):
        pr.recommend(512, profiles=profiles)
    p = profiles["good"]
    assert p.predict(4096, 64)["time_s"] == pytest.approx(0.05)
    assert p.predict(16384, 64)["peak_mib"] == pytest.approx(40, rel=1e-6)
    loaded = pr.Profile.load(p.save(tmp_path))
    assert loaded.detection.equals(p.detection) and loaded.options == p.options
    r = pr.recommend(4096, profiles=profiles)
    assert r.estimator()(noise(4096))[0].shape == (64, 4096)


def test_build_profile_smoke(tmp_path):
    p = pr.build_profile("tiny", pr.ssca_scd, [{"window_1": "hamming"}], Ns=(1024,), nps=[16, 32], trials=4,
                         resource_Ns=(1024,), quiet=True, directory=tmp_path)
    assert set(p.detection.Np) == {16, 32} and len(p.detection) == 2*2*len(pr.FEATURES)
    assert set(p.resources.Np) == {16, 32} and (p.resources.peak_mib > 0).all()
    assert set(p.resources.normalization) == set(pr.NORMALIZATIONS)
    assert pr.recommend(1024, profiles={"tiny": p}).Np in (16, 32)


def test_review_fixes():
    assert pr.option_label({"window_1": ("kaiser", 14), "hop_ratio": 4}) == "kaiser(14), L=Np/4"
    assert pr.restore({"window_1": ["kaiser", 14], "hop_ratio": 4}) == {"window_1": ("kaiser", 14), "hop_ratio": 4}
    with pytest.raises(ValueError):
        pr._check_normalizations(("daniell", "builtin"))
    single = fake("single", 0.8, 0.02)
    single.resources = single.resources[single.resources.N == 4096]
    assert single.predict(16384, 64)["peak_mib"] == pytest.approx(40)
    with pytest.raises(ValueError):
        pr.recommend(4096, profiles={"a": single}, tolerance=-1)
    assert pr.recommend(4096, profiles={"a": single}, estimators="a").estimator_name == "a"


def test_trials_cover_features_and_levels():
    peaks = pr.detection_trials(pr.ssca_scd, [{"window_1": "hamming"}], 1024, [16], 3, seed=1)
    assert list(peaks["level"]) == [0, 1, 2] and (peaks["real"] > 0).all() and (peaks["empty"] > 0).all()


def with_se(profile, se, trials=1200, machine=None):
    """Give a fake profile standard errors, a trial count and a machine."""
    profile.detection = profile.detection.assign(real_se=se, trials=trials)
    profile.info["machine"] = machine or pr.machine_name()
    return profile


def test_compare_matches_recommend():
    profiles = pr.load_profiles()
    for limits in ({}, {"max_memory": 50.0}, {"redundancy": "low", "max_time": 0.05}, {"modulation": "gmsk"}):
        table = pr.compare_profiles(4096, profiles, **limits).set_index("estimator")
        assert set(table.index) == set(profiles)
        for name in profiles:
            alone = pr.recommend(4096, profiles=profiles, estimators=name, **limits)
            row = table.loc[name]
            assert (row.Np, row.windows, row.normalization) == (alone.Np, alone.row["windows"], alone.normalization)
            assert row.score == pytest.approx(alone.row["score"]) and row.time_s == pytest.approx(alone.row["time_s"])


def test_compare_verdicts_and_notes():
    profiles = {"best": with_se(fake("best", 0.80, 0.05), 0.004), "close": with_se(fake("close", 0.797, 0.05), 0.004),
                "worse": with_se(fake("worse", 0.70, 0.05), 0.004), "few": with_se(fake("few", 0.76, 0.05), 0.05, trials=6),
                "other": with_se(fake("other", 0.60, 0.05), 0.004, machine="some other CPU"),
                "cheat": with_se(fake("cheat", 0.95, 0.05, false=0.9), 0.004)}
    table = pr.compare_profiles(4096, profiles).set_index("estimator")
    assert table.verdict.to_dict() == {"best": "best", "close": "too close to call", "few": "too close to call", "worse": "behind",
                                       "other": "behind", "cheat": "outside the limits"}
    assert table.index[0] == "best" and table.behind["worse"] == pytest.approx(0.10)
    assert table.note["best"] == "" and "only 6 trials" in table.note["few"] and "some other CPU" in table.note["other"]
    assert "no setting fits the limits" in table.note["cheat"]
    missing = with_se(fake("missing", 0.8, 0.05), 0.004)
    rows = missing.detection.feature == "GMSK"
    missing.detection.loc[rows, ["real", "false", "noise"]] = 0.5
    assert "does not cover GMSK" in pr.compare_profiles(4096, {"missing": missing}).note[0]


def test_compare_per_np():
    profiles = pr.load_profiles()
    table = pr.compare_profiles(4096, profiles, per_np=True)
    assert not table.duplicated(["estimator", "Np"]).any() and (table.groupby("Np").verdict.first() == "best").any()
    assert (table[table.verdict == "best"].groupby("Np").size() == 1).all()


def test_profile_without_resources():
    """Profiling off Linux can leave no resource rows; recommend() used to crash or never pick such a profile."""
    blind = with_se(fake("blind", 0.8, 0.05), 0.004)
    blind.resources = pd.DataFrame()
    r = pr.recommend(4096, profiles={"blind": blind})
    assert r.estimator_name == "blind" and any("no speed or memory" in x for x in r.reasons)
    assert pr.recommend(4096, profiles={"blind": blind, "bad": fake("bad", 0.6, 0.01)}).estimator_name == "blind"
    assert pr.recommend(4096, profiles={"blind": blind, "near": fake("near", 0.798, 0.01)}).estimator_name == "near"
    table = pr.compare_profiles(4096, {"blind": blind, "bad": fake("bad", 0.6, 0.01)}).set_index("estimator")
    assert "no speed or memory" in table.note["blind"]


def test_compare_review_fixes():
    good, plain = with_se(fake("good", 0.80, 0.05), 0.004), fake("plain", 0.7999, 0.05)
    table = pr.compare_profiles(4096, {"good": good, "plain": plain}).set_index("estimator")
    assert table.verdict["plain"] == "no standard error"
    cheat = with_se(fake("cheat", 0.95, 0.05, false=0.9), 0.004)
    assert np.isnan(pr.compare_profiles(4096, {"good": good, "cheat": cheat}).set_index("estimator").behind["cheat"])
    assert pr.compare_profiles(4096, {"cheat": cheat}).behind.isna().all()
    small = with_se(fake("small", 0.75, 0.05), 0.004)
    small.detection = small.detection.assign(N=1024)
    table = pr.compare_profiles(4096, {"good": good, "small": small}).set_index("estimator")
    assert "profiled at N = 1024" in table.note["small"] and table.note["good"] == ""
    for bad in ({"max_memory": 0}, {"safety": 0}, {"conjugate": True, "modulation": "srrc_qpsk", "roll_off": 0.35}):
        with pytest.raises(ValueError, match="positive|safety|QPSK"):
            pr.compare_profiles(4096, {"good": good}, **bad)
    with pytest.raises(FileNotFoundError):
        pr.compare_profiles(4096, {"good": good}, conjugate=True)
    assert pr.restore({"win": ["kaiser", 14]}) == {"win": ("kaiser", 14)} and pr.cost_group({"win": "hann"}) == "{}"
