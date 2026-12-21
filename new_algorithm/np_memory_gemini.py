"""Measurement-based max_np under memory, storage, runtime, and N/Np limits."""
from __future__ import annotations

import base64
import ctypes
import functools
import gc
import inspect
import json
import math
import os
import pickle
import platform
import subprocess
import sys
import time
import timeit
import tracemalloc
from pathlib import Path
from typing import Any, Callable, NamedTuple

import numpy as np

UNITS = {
    "B": 1,
    "KB": 10**3,
    "MB": 10**6,
    "GB": 10**9,
    "KiB": 2**10,
    "MiB": 2**20,
    "GiB": 2**30,
}


class StepMeasurement(NamedTuple):
    """Measured or predicted resource usage at one candidate Np."""

    Np: int
    L: int | None
    peak_bytes: int
    trace_bytes: int
    rss_bytes: int
    storage_bytes: int
    time_s: float
    measured: bool
    note: str
    os_memory: bool = True


class MaxNpResult(NamedTuple):
    """Largest feasible Np with its deciding limit, measurements, and environment note."""

    Np: int
    decided_by: str
    peak_bytes: int
    storage_bytes: int
    time_s: float
    L: int | None
    probe_N: int
    table: tuple[StepMeasurement, ...]
    machine_note: str


def _unwrap_name(func: Callable[..., Any]) -> str:
    """Return the lowercase function name after unwrapping functools.partial."""
    while isinstance(func, functools.partial):
        func = func.func
    return getattr(func, "__name__", "").lower()


def _proc_status_bytes(key: str) -> int:
    """Read a Linux /proc/self/status memory field in bytes."""
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return 0
    return 0


def _clear_fft_cache() -> None:
    """Release cached pyFFTW plans immediately if pyfftw is loaded."""
    mod = sys.modules.get("pyfftw")
    cache = getattr(getattr(mod, "interfaces", None), "cache", None)
    if cache is None:
        return
    inner = getattr(cache, "_fftw_cache", None)
    if inner is not None:
        getattr(inner, "_cache_dict", {}).clear()
        getattr(inner, "_keepalive_set", set()).clear()
    if cache.is_enabled():
        cache.disable()


def _reset_linux_hwm(trim: bool = False) -> int:
    """Reset Linux VmHWM to current VmRSS, optionally trimming freed heap first."""
    if trim:
        _clear_fft_cache()
    gc.collect()
    if trim:
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass
    try:
        Path("/proc/self/clear_refs").write_text("5\n", encoding="utf-8")
    except OSError:
        pass
    return _proc_status_bytes("VmRSS")


def _build_kwargs(
    func: Callable[..., Any],
    Np: int,
    L: int | None,
    fam: bool,
    coherence: bool,
    conjugate: bool,
    extra_kwargs: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assemble keyword arguments accepted by the black-box estimator."""
    kw: dict[str, Any] = {"Np": Np}
    if fam and L is not None:
        kw["L"] = L
    try:
        sig = inspect.signature(func)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params, has_var_kw = {}, True

    if has_var_kw or "coherence" in params:
        kw["coherence"] = coherence
    elif coherence:
        raise ValueError("Estimator does not accept coherence=True")

    if has_var_kw or "conjugate" in params:
        kw["conjugate"] = conjugate
    elif conjugate:
        raise ValueError("Estimator does not accept conjugate=True")

    if extra_kwargs:
        kw.update(extra_kwargs)
    return kw


def _predict_next(values: list[float]) -> float:
    """Predict the next doubled-Np value via max of affine and power-law extrapolation."""
    if len(values) == 1:
        return 2.0 * values[0]
    y1, y2 = values[-2], values[-1]
    if y2 <= 0.0:
        return 0.0
    affine = 3.0 * y2 - 2.0 * y1
    power = y2 * (y2 / y1) if y1 > 0.0 else 2.0 * y2
    return max(y2, affine, power)


def _scale_factors(probe_N: int, target_N: int) -> tuple[float, float]:
    """Return memory and time scale factors from probe_N to target_N."""
    if probe_N == target_N:
        return 1.0, 1.0
    mem_scale = target_N / probe_N
    time_scale = (target_N * math.log2(target_N)) / (probe_N * math.log2(probe_N))
    return mem_scale, time_scale


def _array_storage_bytes(output: Any) -> int:
    """Sum nbytes across returned numpy arrays."""
    if isinstance(output, np.ndarray):
        return int(output.nbytes)
    if isinstance(output, (tuple, list)):
        return int(sum(a.nbytes for a in output if isinstance(a, np.ndarray)))
    return 0


def _os_memory_reading(
    system: str | None = None,
    *,
    fresh_process: bool = True,
    baseline: bool = False,
) -> tuple[int, int, bool]:
    """Read OS (current_rss, peak_rss, available) in bytes for the given platform."""
    sys_name = (platform.system() if system is None else system).lower()
    if sys_name == "linux":
        val = _reset_linux_hwm(trim=not fresh_process) if baseline else _proc_status_bytes("VmHWM")
        return val, val, val > 0
    if not fresh_process or sys_name in ("none", "unknown", ""):
        return 0, 0, False
    try:
        import psutil

        info = psutil.Process().memory_info()
        curr = int(info.rss)
        if sys_name == "windows":
            peak = int(info.peak_wset)
        else:
            import resource

            peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (1 if sys_name == "darwin" else 1024)
        return curr, peak, curr > 0 and peak > 0
    except (ImportError, OSError, AttributeError):
        return 0, 0, False


def _measure_once(
    func: Callable[..., Any],
    signal: np.ndarray,
    kw: dict[str, Any],
    runs: int,
    min_time: float = 0.0,
    *,
    fresh_process: bool = True,
    system: str | None = None,
) -> tuple[int, int, int, float, bool]:
    """Measure OS peak RSS delta, tracemalloc peak, output storage, and min runtime."""
    sys_name = (platform.system() if system is None else system).lower()
    rss_base, peak_base, ok_base = _os_memory_reading(system, fresh_process=fresh_process, baseline=True)

    # Warm-up call populates FFT caches and measures returned array storage
    out = func(signal, **kw)
    storage_bytes = _array_storage_bytes(out)
    del out

    n_runs = max(1, int(runs))
    mem_at = min(2, n_runs)
    rss_delta, os_mem = 0, False
    times: list[float] = []
    timer = timeit.Timer(lambda: func(signal, **kw))
    t_start = timeit.default_timer()
    while len(times) < n_runs or (min_time > 0.0 and timeit.default_timer() - t_start < min_time):
        times.append(timer.timeit(1))
        # Read OS peak after warm-up plus first two timed calls to match stored profiles
        if len(times) == mem_at:
            _, peak_after, ok_after = _os_memory_reading(system, fresh_process=fresh_process, baseline=False)
            os_mem = ok_base and ok_after and (sys_name == "linux" or peak_after > peak_base)
            rss_delta = max(0, peak_after - rss_base) if os_mem else 0

    # Single traced run matches memory_test
    _clear_fft_cache()
    gc.collect()
    tracemalloc.start()
    out = func(signal, **kw)
    _, trace_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del out
    _clear_fft_cache()
    gc.collect()

    return int(trace_peak), int(rss_delta), int(storage_bytes), float(min(times)), os_mem


_SUBPROCESS_WORKER = r"""
import base64, json, pickle, sys, types
from pathlib import Path
import numpy as np

payload = json.loads(sys.stdin.read())
for p in payload["sys_path"]:
    if p and p not in sys.path:
        sys.path.insert(0, p)

raw_func = base64.b64decode(payload["func_b64"])
try:
    func = pickle.loads(raw_func)
except ModuleNotFoundError:
    pkg = types.ModuleType("scf_test")
    pkg.__path__ = [str(Path(payload["root"]) / "scf_test")]
    sys.modules["scf_test"] = pkg
    func = pickle.loads(raw_func)

kw = pickle.loads(base64.b64decode(payload["kw_b64"]))
import np_memory_gemini as nm

rng = np.random.default_rng(0)
signal = rng.uniform(-1.0, 1.0, payload["N"]) + 1j * rng.uniform(-1.0, 1.0, payload["N"])
res = nm._measure_once(
    func, signal, kw, payload["runs"], min_time=payload["min_time"], fresh_process=True, system=payload["system"]
)
print(json.dumps(dict(zip(("trace", "rss", "storage", "time", "os_memory"), res))))
"""


def _uses_main(obj: Any) -> bool:
    """Return True if obj or a wrapped callable is defined in __main__."""
    if getattr(obj, "__module__", None) == "__main__":
        return True
    if isinstance(obj, functools.partial):
        vals = (obj.func, *obj.args, *(obj.keywords or {}).values())
        return any(_uses_main(v) for v in vals)
    return hasattr(obj, "target") and _uses_main(obj.target)


def _try_pickle_func(func: Callable[..., Any]) -> bytes | None:
    """Return pickled bytes for callables importable in a child process, or None."""
    if _uses_main(func):
        return None
    try:
        return pickle.dumps(func)
    except Exception:
        return None


def _measure_in_subprocess(
    func_bytes: bytes,
    kw: dict[str, Any],
    N: int,
    runs: int,
    min_time: float = 0.0,
    system: str | None = None,
) -> tuple[int, int, int, float, bool]:
    """Run one Np measurement step in a fresh single-threaded process for session-independent RSS."""
    root = str(Path(__file__).resolve().parents[1])
    payload = {
        "root": root,
        "sys_path": [root, str(Path(__file__).resolve().parent), *sys.path[:4]],
        "func_b64": base64.b64encode(func_bytes).decode("ascii"),
        "kw_b64": base64.b64encode(pickle.dumps(kw)).decode("ascii"),
        "N": N,
        "runs": runs,
        "min_time": float(min_time),
        "system": system,
    }
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    proc = subprocess.run(
        [sys.executable, "-c", _SUBPROCESS_WORKER],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    for line in reversed(proc.stdout.strip().splitlines()):
        if line.startswith("{"):
            data = json.loads(line)
            return data["trace"], data["rss"], data["storage"], data["time"], bool(data["os_memory"])
    raise RuntimeError(f"Worker produced no JSON: {proc.stderr}")


def _machine_note() -> str:
    """Format a one-sentence environment note for measured runtimes."""
    return f"Timings hold only for {platform.machine()} ({platform.system()}) with threads=1."


def max_np(
    func: Callable[..., Any],
    N: int,
    max_memory: float | None = None,
    max_time: float | None = None,
    max_storage: float | None = None,
    *,
    fam: bool = False,
    L_ratio: int | None = None,
    coherence: bool = False,
    conjugate: bool = False,
    min_ratio: int | None = 16,
    min_np: int = 8,
    max_cap: int | None = None,
    probe_N: int | None = None,
    runs: int = 3,
    min_time: float = 0.0,
    safety: float = 1.0,
    unit: str = "MiB",
    isolate: bool = True,
    extra_kwargs: dict[str, Any] | None = None,
) -> MaxNpResult:
    """Measure a black-box estimator while doubling Np to find the largest feasible power of two."""
    if N < 2:
        raise ValueError(f"N must be >= 2 (got {N})")
    if unit not in UNITS:
        raise ValueError(f"Unknown unit {unit!r}; choose from {tuple(UNITS)}")
    if min_np < 2 or (min_np & (min_np - 1)) != 0:
        raise ValueError(f"min_np must be a power of 2 >= 2 (got {min_np})")
    if max_memory is not None and max_memory <= 0:
        raise ValueError("max_memory must be positive")
    if max_time is not None and max_time <= 0:
        raise ValueError("max_time must be positive")
    if max_storage is not None and max_storage <= 0:
        raise ValueError("max_storage must be positive")
    if min_ratio is not None and min_ratio <= 0:
        raise ValueError("min_ratio must be positive or None")
    if min_time < 0:
        raise ValueError("min_time must be >= 0")
    if safety <= 0:
        raise ValueError("safety must be positive")
    if max_memory is None and max_time is None and max_storage is None and min_ratio is None and max_cap is None:
        raise ValueError("Set at least one of max_memory, max_time, max_storage, min_ratio, or max_cap")

    if fam and L_ratio is None:
        L_ratio = 8 if "flattop" in _unwrap_name(func) else 4

    eff_probe_N = N if (probe_N is None or probe_N >= N) else int(probe_N)
    if eff_probe_N < 2 * min_np:
        raise ValueError(f"probe_N ({eff_probe_N}) must be at least 2 * min_np ({2 * min_np})")

    mem_scale, time_scale = _scale_factors(eff_probe_N, N)
    scale = UNITS[unit]
    mem_limit = None if max_memory is None else int(max_memory * scale)
    stor_limit = None if max_storage is None else int(max_storage * scale)

    func_bytes = _try_pickle_func(func) if isolate else None
    signal: np.ndarray | None = None

    history: list[StepMeasurement] = []
    best: StepMeasurement | None = None
    blocked_by: list[str] = []

    def _exceeded(peak: float, stor: float, elapsed: float) -> list[str]:
        """Return limit names exceeded by the given resource values."""
        checks = ((mem_limit, peak, "memory"), (stor_limit, stor, "storage"), (max_time, elapsed, "time"))
        return [name for lim, val, name in checks if lim is not None and val > lim]

    np_val = min_np
    while np_val <= N:
        static_reasons: list[str] = []
        if min_ratio is not None and N < min_ratio * np_val:
            static_reasons.append("ratio")
        if max_cap is not None and np_val > max_cap:
            static_reasons.append("max_cap")
        hop = max(1, np_val // L_ratio) if fam else None
        if fam and eff_probe_N < 2 * np_val:
            static_reasons.append("fam_grid")

        if static_reasons:
            blocked_by = static_reasons
            break

        # Guard against OOM or timeout by predicting the next step before running it
        if history:
            pred_peak = int(math.ceil(_predict_next([float(r.peak_bytes) for r in history]) * safety))
            pred_stor = int(math.ceil(_predict_next([float(r.storage_bytes) for r in history]) * safety))
            pred_time = _predict_next([float(r.time_s) for r in history]) * safety
            pred_reasons = _exceeded(pred_peak, pred_stor, pred_time)
            if pred_reasons:
                history.append(
                    StepMeasurement(
                        np_val,
                        hop,
                        pred_peak,
                        0,
                        0,
                        pred_stor,
                        pred_time,
                        False,
                        f"skipped (predicted {'+'.join(pred_reasons)})",
                    )
                )
                blocked_by = pred_reasons
                break

        kw = _build_kwargs(func, np_val, hop, fam, coherence, conjugate, extra_kwargs)
        if func_bytes is not None:
            trace_p, rss_p, stor_p, min_t, os_mem = _measure_in_subprocess(
                func_bytes, kw, eff_probe_N, runs, min_time=min_time
            )
        else:
            if signal is None:
                rng = np.random.default_rng(0)
                signal = rng.uniform(-1.0, 1.0, eff_probe_N) + 1j * rng.uniform(-1.0, 1.0, eff_probe_N)
            trace_p, rss_p, stor_p, min_t, os_mem = _measure_once(
                func, signal, kw, runs, min_time=min_time, fresh_process=False
            )

        raw_peak = max(trace_p, rss_p)
        scaled_trace = int(math.ceil(trace_p * mem_scale))
        scaled_rss = int(math.ceil(rss_p * mem_scale))
        scaled_peak = int(math.ceil(raw_peak * mem_scale))
        scaled_stor = int(math.ceil(stor_p * mem_scale))
        scaled_time = min_t * time_scale

        actual_reasons = _exceeded(scaled_peak, scaled_stor, scaled_time)
        note = f"exceeded {'+'.join(actual_reasons)}" if actual_reasons else "ok"
        row = StepMeasurement(
            np_val, hop, scaled_peak, scaled_trace, scaled_rss, scaled_stor, scaled_time, True, note, os_mem
        )
        history.append(row)

        if actual_reasons:
            blocked_by = actual_reasons
            break

        best = row
        np_val *= 2

    if best is None:
        if "memory" in blocked_by or "storage" in blocked_by:
            last = history[-1]
            raise MemoryError(
                f"Even Np={min_np} does not fit for N={N}: "
                f"needs {last.peak_bytes / scale:.2f} {unit} peak and {last.storage_bytes / scale:.2f} {unit} storage "
                f"(blocked by {'+'.join(blocked_by)})"
            )
        if "time" in blocked_by:
            last = history[-1]
            raise TimeoutError(
                f"Even Np={min_np} exceeds max_time={max_time}s for N={N} (measured {last.time_s:.4f}s)"
            )
        raise ValueError(f"Even Np={min_np} violates constraints for N={N}: {'+'.join(blocked_by)}")

    decided = "+".join(blocked_by) if blocked_by else "N"
    return MaxNpResult(
        best.Np,
        decided,
        best.peak_bytes,
        best.storage_bytes,
        best.time_s,
        best.L,
        eff_probe_N,
        tuple(history),
        _machine_note(),
    )


def format_table(result: MaxNpResult, unit: str = "MiB") -> str:
    """Format a MaxNpResult measurement table as plain text."""
    scale = UNITS[unit]
    lines = [
        f"max_np={result.Np} (decided_by={result.decided_by}, probe_N={result.probe_N}) | {result.machine_note}",
        f"{'Np':>5} {'L':>4} {'peak(' + unit + ')':>10} {'trc':>8} {'rss':>8} {'stor':>8} {'time(ms)':>10} {'meas':>5}  status",
    ]
    for r in result.table:
        L_str = "-" if r.L is None else str(r.L)
        lines.append(
            f"{r.Np:5d} {L_str:>4} {r.peak_bytes/scale:10.2f} {r.trace_bytes/scale:8.2f} "
            f"{r.rss_bytes/scale:8.2f} {r.storage_bytes/scale:8.2f} {r.time_s*1e3:10.2f} "
            f"{str(r.measured):>5}  {r.note}"
        )
    return "\n".join(lines)


def verify_all() -> None:
    """Verify session independence, partial unwrapping, scaling, and estimator checks."""
    import types

    root = Path(__file__).resolve().parents[1]
    if "scf_test" not in sys.modules:
        pkg = types.ModuleType("scf_test")
        pkg.__path__ = [str(root / "scf_test")]
        sys.modules["scf_test"] = pkg
    from scf_test.algorithm import fam, fam_flattop, ssca, ssca_flattop

    MiB = 2**20
    t0 = time.perf_counter()

    # Verify fresh session matches dirty session after allocating and freeing 1.2 GiB
    print("=== 1. Regression: fresh session vs used session (1.2 GiB allocated and freed) ===")
    fresh_100 = max_np(ssca, 16384, max_memory=100.0, runs=3)
    fresh_300 = max_np(ssca, 16384, max_memory=300.0, runs=3)

    big = np.ones(150_000_000, dtype=np.float64)
    _ = float(big[0] + big[-1])
    del big
    gc.collect()

    used_100 = max_np(ssca, 16384, max_memory=100.0, runs=3)
    used_300 = max_np(ssca, 16384, max_memory=300.0, runs=3)

    print("\n[ssca N=16384 max_memory=100 MiB (used session)]")
    print(format_table(used_100))
    print("\n[ssca N=16384 max_memory=300 MiB (used session)]")
    print(format_table(used_300))

    assert fresh_100.Np == used_100.Np, f"Session mismatch at 100 MiB: {fresh_100.Np} != {used_100.Np}"
    assert fresh_300.Np == used_300.Np, f"Session mismatch at 300 MiB: {fresh_300.Np} != {used_300.Np}"
    assert used_100.peak_bytes <= 100 * MiB
    assert used_300.peak_bytes <= 300 * MiB
    print(f"Fresh vs used match: 100 MiB -> Np={used_100.Np} ({used_100.peak_bytes/MiB:.1f} MiB), 300 MiB -> Np={used_300.Np} ({used_300.peak_bytes/MiB:.1f} MiB)")

    # Verify in-process fallback with unpicklable lambda after dirty session
    lam_100 = max_np(lambda x, Np=64: ssca(x, Np=Np), 16384, max_memory=100.0, runs=3)
    assert lam_100.Np == fresh_100.Np, f"Lambda fallback mismatch: {lam_100.Np} != {fresh_100.Np}"
    print(f"Unpicklable lambda fallback after dirty session: Np={lam_100.Np} ({lam_100.peak_bytes/MiB:.1f} MiB, decided_by={lam_100.decided_by})")

    # Verify functools.partial(fam_flattop, ...) uses L = Np // 8
    print("\n=== 2. Regression: functools.partial(fam_flattop, ...) hop size L ===")
    pfam = functools.partial(fam_flattop, window_1="hamming", window_2="taylor")
    res_pfam = max_np(pfam, 16384, max_memory=150.0, fam=True, runs=3)
    print(format_table(res_pfam))
    assert res_pfam.L == max(1, res_pfam.Np // 8), f"Expected L=Np//8, got {res_pfam.L} for Np={res_pfam.Np}"
    print(f"partial(fam_flattop) verified: Np={res_pfam.Np}, L={res_pfam.L} (== Np // 8)")

    # Verify time, storage, coherence, and FasterSC limits
    print("\n=== 3. Time, storage, coherence, and black-box FasterSC checks (N=16384) ===")
    sys.path.insert(0, str(root / "new_algorithm"))
    from new_algorithm import faster_sc

    for label, res in [
        ("ssca time<=50ms", max_np(ssca, 16384, max_time=0.05, runs=3)),
        ("ssca storage<=40MiB", max_np(ssca, 16384, max_memory=500.0, max_storage=40.0, runs=3)),
        ("ssca coherence mem<=250MiB", max_np(ssca, 16384, max_memory=250.0, coherence=True, runs=3)),
        ("fam mem<=150MiB", max_np(fam, 16384, max_memory=150.0, fam=True, runs=3)),
        ("faster_sc time<=50ms", max_np(faster_sc, 16384, max_memory=200.0, max_time=0.05, runs=3)),
    ]:
        print(f"  {label:<28} -> Np={res.Np:3d} (L={str(res.L):>3}, decided={res.decided_by}, peak={res.peak_bytes/MiB:6.1f} MiB, stor={res.storage_bytes/MiB:5.1f} MiB, time={res.time_s*1e3:6.2f} ms)")

    # Verify probe_N=16384 -> N=65536 scaling accuracy on idle CPU
    print("\n=== 4. Scaling accuracy: probe_N=16384 -> N=65536 vs direct N=65536 ===")
    print(f"{'est':<13} {'Np':>4} | {'sPeak':>8} {'dPeak':>8} {'pRat':>6} | {'sTime':>8} {'dTime':>8} {'tRat':>6} | {'sStor':>7} {'dStor':>7}")
    for est_name, fn, is_fam in [
        ("ssca", ssca, False),
        ("ssca_flattop", ssca_flattop, False),
        ("fam", fam, True),
        ("fam_flattop", fam_flattop, True),
    ]:
        scaled = max_np(fn, 65536, max_memory=800.0, fam=is_fam, probe_N=16384, max_cap=64, runs=3)
        direct = max_np(fn, 65536, max_memory=800.0, fam=is_fam, max_cap=64, runs=3)
        s_map = {r.Np: r for r in scaled.table if r.measured}
        d_map = {r.Np: r for r in direct.table if r.measured}
        for np_v in sorted(set(s_map) & set(d_map)):
            sr, dr = s_map[np_v], d_map[np_v]
            print(
                f"{est_name:<13} {np_v:4d} | "
                f"{sr.peak_bytes/MiB:8.1f} {dr.peak_bytes/MiB:8.1f} {sr.peak_bytes/dr.peak_bytes:6.2f} | "
                f"{sr.time_s*1e3:8.1f} {dr.time_s*1e3:8.1f} {sr.time_s/dr.time_s:6.2f} | "
                f"{sr.storage_bytes/MiB:7.1f} {dr.storage_bytes/MiB:7.1f}"
            )

    # Verify strict errors when even min_np fails
    for exc_type, kw in [(MemoryError, {"max_memory": 1.0}), (TimeoutError, {"max_time": 1e-6})]:
        try:
            max_np(ssca, 16384, runs=1, **kw)
        except exc_type as exc:
            print(f"\nExpected {exc_type.__name__}: {exc}")
        else:
            raise AssertionError(f"Expected {exc_type.__name__}")

    print(f"\nAll regression checks passed in {time.perf_counter() - t0:.1f} s.")


if __name__ == "__main__":
    verify_all()
