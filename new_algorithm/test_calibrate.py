"""Tests of profiles.calibrate(): speed and memory re-measured on this computer, detection untouched."""
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import numpy as np
import pytest
import profiles as pr


@pytest.fixture
def slow_computer(tmp_path, monkeypatch):
    """A computer twice as slow that needs 10% more memory; nothing is really measured."""
    monkeypatch.setattr(pr, "CALIBRATION", tmp_path / "local" / "calibration.json")
    stored = {(p.scd, p.conjugate): p for d in (pr.PROFILE_DIR, pr.CONJUGATE_DIR) for p in pr.load_profiles(d, calibrated=False).values()}

    def rows(scd, options, Ns, normalizations, nps, conjugate=False, **measure):
        p = stored[scd, conjugate]
        groups = {pr.cost_group(o): i for i, o in enumerate(options)}
        out = []
        for group, i in groups.items():
            for normalization in normalizations:
                for N in Ns:
                    for Np in nps:
                        r = p.predict(N, Np, i, normalization)
                        out.append({"group": group, "normalization": normalization, "N": N, "Np": Np, "peak_mib": 1.1*r["peak_mib"],
                                    "storage_mib": r["storage_mib"], "time_s": 2*r["time_s"]})
        return out
    monkeypatch.setattr(pr, "resource_rows", rows)
    return rows


def test_calibration_changes_only_resources(slow_computer):
    files = {f: f.read_bytes() for f in pr.PROFILE_DIR.rglob("*.json") if "local" not in f.parts}
    before = pr.load_profiles(calibrated=False)
    table = pr.calibrate(4096, quiet=True)
    assert set(table.estimator) == set(before) and np.allclose(table.time_s, 2*table.stored_time_s)
    after = pr.load_profiles()
    for name, p in before.items():
        q = after[name]
        assert q.detection.equals(p.detection) and q.options == p.options
        for N in (1024, 4096, 16384):
            assert q.predict(N, 64, 0, "welch")["time_s"] == pytest.approx(2*p.predict(N, 64, 0, "welch")["time_s"])
        assert q.predict(4096, 64)["peak_mib"] == pytest.approx(1.1*p.predict(4096, 64)["peak_mib"])
        assert q.predict(1024, 64)["peak_mib"] == pytest.approx(p.predict(1024, 64)["peak_mib"])
        assert q.info["calibrated_N"] == [4096] and q.info["machine"] == pr.machine_name()
    assert all(f.read_bytes() == data for f, data in files.items())      # the shared profiles stay as they are
    assert pr.load_profiles(calibrated=False)["ssca"].resources.equals(before["ssca"].resources)


def test_time_limit_uses_the_calibration(slow_computer):
    stored = pr.recommend(4096, max_time=0.02, profiles=pr.load_profiles(calibrated=False))
    pr.calibrate(4096, quiet=True)
    here = pr.recommend(4096, max_time=0.02)
    assert 2*stored.row["time_s"] > 0.02 and here.row["time_s"]*1.15 <= 0.02
    assert any("re-measured on this computer" in x for x in here.reasons)


def test_second_length_and_second_run(slow_computer):
    pr.calibrate(4096, quiet=True)
    pr.calibrate(1024, quiet=True)
    pr.calibrate(4096, quiet=True)
    p = pr.load_profiles()["fam"]
    assert p.info["calibrated_N"] == [1024, 4096]
    assert not p.resources.duplicated(["group", "normalization", "N", "Np"]).any()


def test_conjugate_is_separate(slow_computer):
    pr.calibrate(4096, conjugate=True, quiet=True)
    assert "calibrated" in pr.load_profiles(pr.CONJUGATE_DIR)["ssca"].info and "calibrated" not in pr.load_profiles()["ssca"].info


def test_other_computer_or_rebuilt_profile_is_ignored(slow_computer, monkeypatch):
    pr.calibrate(4096, quiet=True)
    saved = json.loads(pr.CALIBRATION.read_text())
    saved["profiles"]["plain/ssca"]["identity"][-1] = "1999-01-01"
    pr.CALIBRATION.write_text(json.dumps(saved))
    loaded = pr.load_profiles()
    assert "calibrated" not in loaded["ssca"].info and "calibrated" in loaded["fam"].info
    monkeypatch.setattr(pr, "machine_name", lambda: "another computer")
    with pytest.warns(UserWarning, match="another computer"):
        loaded = pr.load_profiles()
    assert "calibrated" not in loaded["fam"].info
    r = pr.recommend(4096, max_time=0.05, profiles=loaded)
    assert any("run calibrate(4096)" in x for x in r.reasons)
    assert not any("calibrate" in x for x in pr.recommend(4096, profiles=loaded).reasons)


def test_missing_memory_keeps_the_stored_value(slow_computer, monkeypatch):
    monkeypatch.setattr(pr, "resource_rows", lambda *a, **k: [{**r, "peak_mib": np.nan} for r in slow_computer(*a, **k)])
    before = pr.load_profiles(calibrated=False)["ssca"].predict(4096, 64)
    pr.calibrate(4096, quiet=True)
    assert "NaN" not in pr.CALIBRATION.read_text()
    after = pr.load_profiles()["ssca"].predict(4096, 64)
    assert after["peak_mib"] == pytest.approx(before["peak_mib"]) and after["time_s"] == pytest.approx(2*before["time_s"])


def test_nothing_to_measure(slow_computer):
    p = pr.load_profiles(calibrated=False)["ssca"]
    p.scd = None
    with pytest.warns(UserWarning, match="cannot be imported"), pytest.raises(ValueError, match="nothing was measured"):
        pr.calibrate(4096, {"mine": p}, quiet=True)
    with pytest.warns(UserWarning, match="N/Np >= 16"), pytest.raises(ValueError):
        pr.calibrate(128, quiet=True)


def test_real_measurement(tmp_path, monkeypatch):
    """One small profile through the real measuring code, including a custom estimator with an adapter."""
    from custom_profile import profile_estimator
    monkeypatch.setattr(pr, "CALIBRATION", tmp_path / "calibration.json")
    common = dict(Ns=(1024,), nps=[16, 32], trials=3, normalizations=("daniell",), resource_Ns=(1024,), save=False, quiet=True)
    mine = profile_estimator("scf_test.algorithm:fam_flattop", name="mine", hop_ratio=4, windows=["hamming"], **common)
    assert mine.scd is None and "adapter" in mine.info
    table = pr.calibrate(1024, {"mine": mine}, quiet=True, min_time=0.05)
    assert list(table.Np) == [16, 32] and (table[["time_s", "peak_mib", "storage_mib"]] > 0).all(axis=None)


@pytest.mark.parametrize("text", ["{broken", "{}", "[]", '{"machine": "x"}', '{"profiles": {"plain/ssca": {}}}'])
def test_damaged_file_is_ignored_and_can_be_replaced(slow_computer, text):
    pr.CALIBRATION.parent.mkdir(parents=True)
    pr.CALIBRATION.write_text(text)
    with pytest.warns(UserWarning, match="calibration"):
        assert "calibrated" not in pr.load_profiles()["ssca"].info
    pr.calibrate(4096, quiet=True)
    assert "calibrated" in pr.load_profiles()["ssca"].info


def test_relative_folder_is_calibrated_too(slow_computer, monkeypatch):
    pr.calibrate(4096, quiet=True)
    monkeypatch.chdir(pr.ROOT)
    assert "calibrated" in pr.load_profiles("new_algorithm/profiles")["ssca"].info


def test_one_missing_memory_value_does_not_spread():
    p = pr.load_profiles(calibrated=False)["ssca"]
    full = p.predict(8192, 512)["peak_mib"]
    p.resources.loc[p.resources.index[0], "peak_mib"] = np.nan
    assert p.predict(8192, 512)["peak_mib"] == pytest.approx(full, rel=0.1)
    p.resources["peak_mib"] = np.nan
    assert np.isnan(p.predict(8192, 512)["peak_mib"]) and p.predict(8192, 512)["time_s"] > 0
