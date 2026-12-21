"""The exported code must run alone, import only numpy and scipy, and match the recommended estimator."""
import ast
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np
import pytest

import portable
import profiles as pr

CASES = [(name, option) for name, (_, options) in pr.BUILTIN.items() for option in options]
CASES += [("ssca", {"window_1": ("kaiser", 14.0), "window_2": "boxcar"}), ("ssca", {"window_1": ["kaiser", 14.0]}),
          ("fam", {"window_1": ("kaiser", 14.0), "window_2": "boxcar", "hop_ratio": 8}), ("fam", {"window_1": "flattop", "hop_ratio": None}),
          ("fam", {"window_1": "flattop"}), ("fam", {"window_1": ["kaiser", 14.0], "hop_ratio": None}), ("fam", {})]


def recommendation(name="ssca", option=None, Np=32, normalization="daniell", conjugate=False, scd=None, N=1024):
    option = pr.BUILTIN[name][1][0] if option is None else option
    return pr.Recommendation(name, Np, option, normalization, {}, {}, None, [], scd or pr.BUILTIN[name][0], conjugate, N)


def run(code):
    space = {}
    exec(code, space)
    return space


def noise(N, seed=0, real=False):
    rng = np.random.default_rng(seed)
    return rng.normal(size=N) + (0 if real else 1j*rng.normal(size=N))


@pytest.mark.parametrize("conjugate", [False, True])
@pytest.mark.parametrize("normalization", pr.NORMALIZATIONS)
@pytest.mark.parametrize("name,option", CASES, ids=lambda v: v if isinstance(v, str) else pr.option_label(v))
def test_code_matches_estimator(name, option, normalization, conjugate):
    for N, Np, real in ((1024, 16, False), (1023, 64, False), (1000, 32, True), (4096, 128, False)):
        rec, x = recommendation(name, option, Np, normalization, conjugate), noise(N, N, real)
        for mine, theirs in zip(run(rec.code())["coherence"](x), rec.estimator()(x)):
            assert mine.shape == theirs.shape
            np.testing.assert_allclose(mine, theirs, rtol=0, atol=1e-10)


@pytest.mark.parametrize("name", pr.BUILTIN)
def test_code_imports_only_numpy_and_scipy(name):
    modules = set()
    for node in ast.walk(ast.parse(recommendation(name).code())):
        if isinstance(node, ast.Import):
            modules |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            modules.add(node.module.split(".")[0])
    assert modules == {"numpy", "scipy"}


def test_every_builtin_is_portable():
    assert {path for path, _ in pr.BUILTIN.values()} == set(portable.SCD)
    assert set(pr.NORMALIZATIONS) == set(portable.PSD)


def test_saved_file_runs_alone(tmp_path):
    path = recommendation("fam", {"window_1": "hamming", "window_2": "boxcar", "hop_ratio": 4}).save_code(tmp_path / "my_scd.py")
    with pytest.raises(FileExistsError):
        recommendation().save_code(path)
    check = ("import sys; sys.path.insert(0, '.'); import numpy as np, my_scd; x = np.random.default_rng(0).normal(size=1024);"
             "C, f, alpha = my_scd.coherence(x); a, peak = my_scd.cdp(C, alpha); assert len(a) == len(peak) and a[peak.argmax()] == 0;"
             "assert not {'pyfftw', 'matplotlib', 'pandas', 'profiles', 'scf_test'} & set(sys.modules)")
    subprocess.run([sys.executable, "-c", check], cwd=tmp_path, check=True)


def test_hop_follows_an_edited_Np():
    option = {"window_1": "hamming", "window_2": "boxcar", "hop_ratio": 4}
    edited = run(recommendation("fam", option, 64).code())["coherence"](noise(1024), Np=32)
    np.testing.assert_allclose(edited[0], recommendation("fam", option, 32).estimator()(noise(1024))[0], atol=1e-10)


def test_clear_errors():
    for kw in (dict(scd="somewhere:mine"), dict(normalization="builtin"), dict(option={"window": "hann"})):
        with pytest.raises(NotImplementedError):
            recommendation(**kw).code()
    for name in pr.BUILTIN:
        coherence = run(recommendation(name).code())["coherence"]
        with pytest.raises(ValueError):
            coherence(noise(100), Np=32)
        for Np in (33, 0, -4):
            with pytest.raises(ValueError, match="Np must be"):
                coherence(noise(1024), Np=Np)


@pytest.mark.parametrize("conjugate", [False, True])
def test_recommend_to_code(conjugate, capsys):
    rec = pr.recommend(4096, conjugate=conjugate)
    assert rec.N == 4096 and "N = 4096" in rec.code()
    rec.show_code()
    assert "def coherence(x, Np=" in capsys.readouterr().out
    x = noise(4096)
    np.testing.assert_allclose(run(rec.code())["coherence"](x)[0], rec.estimator()(x)[0], atol=1e-10)
