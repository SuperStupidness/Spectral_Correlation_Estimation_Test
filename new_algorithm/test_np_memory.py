"""Tests for min_time and cross-platform OS peak memory in np_memory_gemini.py."""
from __future__ import annotations

import builtins
import json
import subprocess
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np
import pytest

import np_memory_gemini as nm
from scf_test.algorithm import ssca


def _dummy_estimator(x, Np=16):
    """Small picklable estimator returning a deterministic array."""
    return np.zeros((Np, len(x)), dtype=np.complex128)


def test_unix_ru_maxrss_clean_and_large_parent():
    """Unix branch matches Linux from a clean parent and never reports a masked peak as valid."""
    root = str(HERE.parent)
    # Case (a): started from a clean minimal parent process
    code = f"""
import json, sys
sys.path[:0] = [{root!r}, {str(HERE)!r}]
import np_memory_gemini as nm
from scf_test.algorithm import ssca
fb = nm._try_pickle_func(ssca)
kw = {{"Np": 32, "coherence": False, "conjugate": False}}
rl = nm._measure_in_subprocess(fb, kw, 4096, runs=2, system="linux")
ru = nm._measure_in_subprocess(fb, kw, 4096, runs=2, system="unix")
print(json.dumps({{"l": rl, "u": ru}}))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    _, rss_l, st_l, _, ok_l = res["l"]
    _, rss_u, st_u, _, ok_u = res["u"]
    assert ok_l and ok_u and st_l == st_u
    assert abs(rss_l - rss_u) <= 2 * 2**20

    # Case (b): started from a parent that has allocated and freed 400 MiB
    big = bytearray(400 * 2**20)
    big[::4096] = b"\x01" * (len(big) // 4096)
    del big
    fb = nm._try_pickle_func(ssca)
    kw = {"Np": 32, "coherence": False, "conjugate": False}
    _, rss_l2, _, _, ok_l2 = nm._measure_in_subprocess(fb, kw, 4096, runs=2, system="linux")
    _, rss_u2, _, _, ok_u2 = nm._measure_in_subprocess(fb, kw, 4096, runs=2, system="unix")
    assert ok_l2
    if ok_u2:
        assert abs(rss_l2 - rss_u2) <= 2 * 2**20
    else:
        assert rss_u2 == 0


def test_macos_darwin_bytes_branch(monkeypatch):
    """macOS branch reads ru_maxrss in bytes and subtracts psutil current RSS."""
    peaks = iter([45 * 2**20, 65 * 2**20])
    fake_res = types.SimpleNamespace(
        RUSAGE_SELF=0,
        getrusage=lambda _: types.SimpleNamespace(ru_maxrss=next(peaks)),
    )

    class _FakeProc:
        def memory_info(self):
            return types.SimpleNamespace(rss=40 * 2**20)

    monkeypatch.setitem(sys.modules, "resource", fake_res)
    monkeypatch.setitem(sys.modules, "psutil", types.SimpleNamespace(Process=_FakeProc))
    sig = np.zeros(1024, dtype=np.complex128)
    _, rss_p, _, _, os_mem = nm._measure_once(
        _dummy_estimator, sig, {"Np": 16}, runs=2, fresh_process=True, system="darwin"
    )
    assert os_mem is True and rss_p == 25 * 2**20


def test_windows_psutil_branch(monkeypatch):
    """Windows branch uses peak_wset - rss when peak rises, and os_memory=False when masked."""
    # Peak rises: peak_after (62) - rss_before (40) = 22 MiB
    readings = iter([(40 * 2**20, 45 * 2**20), (42 * 2**20, 62 * 2**20)])

    class _FakeProc:
        def memory_info(self):
            r, p = next(readings)
            return types.SimpleNamespace(rss=r, peak_wset=p)

    monkeypatch.setitem(sys.modules, "psutil", types.SimpleNamespace(Process=_FakeProc))
    sig = np.zeros(1024, dtype=np.complex128)
    trace_p, rss_p, stor_p, min_t, os_mem = nm._measure_once(
        _dummy_estimator, sig, {"Np": 16}, runs=2, fresh_process=True, system="windows"
    )
    assert os_mem is True and rss_p == 22 * 2**20
    assert trace_p > 0 and stor_p == 16 * 1024 * 16 and min_t >= 0

    # Peak does not rise (masked by older peak): os_memory=False and rss=0
    readings = iter([(40 * 2**20, 90 * 2**20), (50 * 2**20, 90 * 2**20)])
    _, rss_m, _, _, os_mem_m = nm._measure_once(
        _dummy_estimator, sig, {"Np": 16}, runs=2, fresh_process=True, system="windows"
    )
    assert os_mem_m is False and rss_m == 0


def test_no_reading_branch_and_in_process_off_linux(monkeypatch):
    """Unavailable OS counter and in-process off-Linux runs return os_memory=False without crashing."""
    sig = np.zeros(1024, dtype=np.complex128)

    trace_p, rss_p, stor_p, _, os_mem = nm._measure_once(
        _dummy_estimator, sig, {"Np": 16}, runs=2, fresh_process=True, system="unknown"
    )
    assert os_mem is False and rss_p == 0 and trace_p > 0 and stor_p > 0

    _, rss_ip, _, _, os_mem_ip = nm._measure_once(
        _dummy_estimator, sig, {"Np": 16}, runs=2, fresh_process=False, system="darwin"
    )
    assert os_mem_ip is False and rss_ip == 0

    real_import = builtins.__import__

    def _no_psutil(name, *args, **kwargs):
        if name == "psutil":
            raise ImportError("no psutil")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "psutil", raising=False)
    monkeypatch.setattr(builtins, "__import__", _no_psutil)
    for sys_name in ("windows", "darwin", "unix"):
        curr, peak, ok = nm._os_memory_reading(sys_name, fresh_process=True, baseline=True)
        assert ok is False and curr == 0 and peak == 0


def test_min_time_is_respected_and_zero_matches_fixed_runs():
    """min_time extends the timed loop while min_time=0 executes exactly runs timed calls."""
    calls = 0

    def _counted(x, Np=16):
        nonlocal calls
        calls += 1
        return np.zeros((Np, len(x)), dtype=np.complex128)

    sig = np.zeros(512, dtype=np.complex128)

    calls = 0
    nm._measure_once(_counted, sig, {"Np": 16}, runs=3, min_time=0.0, fresh_process=False)
    assert calls == 5

    calls = 0
    t0 = time.perf_counter()
    nm._measure_once(_counted, sig, {"Np": 16}, runs=2, min_time=0.12, fresh_process=False)
    elapsed = time.perf_counter() - t0
    assert elapsed >= 0.12 and calls > 5


def test_max_np_min_time_and_os_memory_field():
    """max_np forwards min_time, populates os_memory, and rejects negative min_time."""
    with pytest.raises(ValueError):
        nm.max_np(_dummy_estimator, 512, min_time=-0.1)

    t0 = time.perf_counter()
    res = nm.max_np(_dummy_estimator, 512, max_cap=16, min_np=16, runs=2, min_time=0.12)
    elapsed = time.perf_counter() - t0
    assert elapsed >= 0.12
    assert len(res.table) == 1 and res.table[0].measured and res.table[0].os_memory is True
    assert "threads=1" in res.machine_note


def test_main_defined_function_falls_back_in_process():
    """Functions defined in __main__ skip subprocess pickling and measure in-process."""
    import functools

    def _main_est(x, Np=16):
        return np.zeros((Np, len(x)), dtype=np.complex128)

    _main_est.__module__ = "__main__"
    assert nm._try_pickle_func(_main_est) is None
    assert nm._try_pickle_func(functools.partial(_main_est)) is None
    res = nm.max_np(_main_est, 512, max_cap=16, min_np=16, runs=2)
    assert res.Np == 16 and res.table[0].measured and res.storage_bytes == 16 * 512 * 16
