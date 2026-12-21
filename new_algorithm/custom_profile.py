"""Build and validate benchmark profiles for user-supplied SCD estimators."""
from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np
from profiles import (
    NORMALIZATIONS,
    PROFILE_DIR,
    RATIO,
    Profile,
    Recommendation,
    _check_normalizations,
    build_profile,
    coherent,
    load_profiles,
    recommend,
    resolve,
    restore,
)

NP_ALIASES = ("Np", "n_p", "np_len", "Nw", "nperseg", "nfft", "max_lag", "window_length")
HOP_ALIASES = ("L", "hop", "step", "R")
WINDOW_PARAMS = ("window_1", "window", "WindowType", "win")
DEFAULT_WINDOWS = ("boxcar", "hamming", "blackmanharris", "flattop")
COHERENCE_BOUNDS = (0.7, 1.3)
_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass
class CheckResult:
    """Summary returned by check_estimator on white noise."""

    shape: tuple[int, ...]
    f_range: tuple[float, float]
    alpha_range: tuple[float, float]
    coherence_zero: dict[str, float]
    coherence_off: dict[str, float]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Convert the check summary into JSON-safe values."""
        d = asdict(self)
        d["shape"] = list(self.shape)
        d["f_range"] = [float(v) for v in self.f_range]
        d["alpha_range"] = [float(v) for v in self.alpha_range]
        return d

    def __str__(self) -> str:
        """Format the check result as readable lines."""
        coh = ", ".join(f"{k}={v:.3f}" for k, v in self.coherence_zero.items())
        off = ", ".join(f"{k}={v:.3f}" for k, v in self.coherence_off.items())
        lines = [
            f"Check passed: shape={self.shape}, f=[{self.f_range[0]:.3f}, {self.f_range[1]:.3f}], "
            f"alpha=[{self.alpha_range[0]:.3f}, {self.alpha_range[1]:.3f}]",
            f"White-noise median |C|: alpha=0 ({coh}); alpha~0.1 ({off})",
        ]
        for msg in self.warnings:
            lines.append(f"Warning: {msg}")
        return "\n".join(lines)


def _normalize_output(raw: Any, output_order: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract and broadcast (S, f, alpha) arrays from an estimator's return value."""
    if not isinstance(raw, (tuple, list)) or len(raw) != 3:
        raise ValueError("Estimator must return a 3-tuple (S, f, alpha)")
    if output_order == "S,f,alpha":
        S, f, alpha = raw
    elif output_order == "S,alpha,f":
        S, alpha, f = raw
    else:
        raise ValueError("output_order must be 'S,f,alpha' or 'S,alpha,f'")

    S = np.asarray(S)
    f = np.asarray(f)
    alpha = np.asarray(alpha)

    if S.ndim == 2 and f.ndim == 1 and alpha.ndim == 1:
        if len(f) == S.shape[0] and len(alpha) == S.shape[1]:
            f, alpha = f[:, None], alpha[None, :]
        elif len(alpha) == S.shape[0] and len(f) == S.shape[1]:
            S = S.T
            f, alpha = f[:, None], alpha[None, :]

    S, f, alpha = np.broadcast_arrays(S, f, alpha)
    return S, f, alpha


@dataclass(eq=False)
class AdaptedEstimator:
    """Picklable wrapper adapting common SCD signatures to profiles.build_profile."""

    target: str | Callable[..., Any]
    np_param: str = "Np"
    np_positional: bool = False
    hop_param: str | None = None
    hop_ratio: int | None = None
    coherence_param: str | None = "coherence"
    coherence_default_true: bool = False
    fixed_kwargs: dict[str, Any] = field(default_factory=dict)
    output_order: str = "S,f,alpha"

    def __post_init__(self) -> None:
        """Copy fixed_kwargs so callers cannot mutate the adapter in place."""
        self.fixed_kwargs = dict(self.fixed_kwargs or {})

    def _func(self) -> Callable[..., Any]:
        """Resolve string target paths lazily so instances stay picklable."""
        return resolve(self.target) if isinstance(self.target, str) else self.target

    def __call__(self, x: np.ndarray, Np: int, coherence: bool | None = None, **option: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Invoke the wrapped estimator and return broadcast (S, f, alpha) arrays."""
        func = self._func()
        kwargs: dict[str, Any] = {**restore(self.fixed_kwargs), **restore(option)}

        if self.hop_ratio is not None and self.hop_param is not None and self.hop_param not in kwargs:
            kwargs[self.hop_param] = max(1, int(Np) // self.hop_ratio)

        if coherence is not None:
            if self.coherence_param is not None:
                kwargs[self.coherence_param] = coherence
            elif not coherence:
                raise NotImplementedError("this estimator always returns coherence and cannot disable it")
        elif self.coherence_default_true and self.coherence_param is not None and self.coherence_param not in kwargs:
            kwargs[self.coherence_param] = False

        if self.np_positional:
            raw = func(x, Np, **kwargs)
        else:
            kwargs[self.np_param] = Np
            raw = func(x, **kwargs)

        return _normalize_output(raw, self.output_order)

    def to_dict(self) -> dict[str, Any] | None:
        """Serialize adapter metadata when target is an importable 'module:name' path."""
        return asdict(self) if isinstance(self.target, str) else None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AdaptedEstimator:
        """Reconstruct an AdaptedEstimator from serialized profile metadata."""
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})


def _import_spec(estimator: str | Callable[..., Any]) -> str | None:
    """Return 'module:name' when the estimator can be imported cleanly in another session."""
    if isinstance(estimator, str):
        if ":" not in estimator:
            raise ValueError("Estimator path must have the form 'module:function'")
        resolve(estimator)
        return estimator
    mod = getattr(estimator, "__module__", None)
    qual = getattr(estimator, "__qualname__", None)
    if not mod or not qual or mod == "__main__" or "<" in qual or "." in qual:
        return None
    spec = f"{mod}:{qual}"
    try:
        return spec if resolve(spec) is estimator else None
    except Exception:
        return None


def _inspect_params(func: Callable[..., Any]) -> tuple[list[inspect.Parameter], dict[str, inspect.Parameter], bool]:
    """Return positional-capable parameters, parameter mapping, and **kwargs presence."""
    sig = inspect.signature(func)
    params = sig.parameters
    positional = [
        p for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    return positional, dict(params), has_var_kw


def adapt_estimator(
    estimator: str | Callable[..., Any],
    *,
    np_param: str | None = None,
    hop_ratio: int | None = None,
    output_order: str = "S,f,alpha",
    fixed_kwargs: dict[str, Any] | None = None,
) -> AdaptedEstimator:
    """Wrap an import path or callable so it matches profiles.build_profile's contract."""
    if output_order not in ("S,f,alpha", "S,alpha,f"):
        raise ValueError("output_order must be 'S,f,alpha' or 'S,alpha,f'")
    if hop_ratio is not None and hop_ratio < 1:
        raise ValueError("hop_ratio must be a positive integer")

    spec = _import_spec(estimator)
    func = resolve(spec) if isinstance(estimator, str) else estimator
    if not callable(func):
        raise TypeError("estimator must be a callable or 'module:function' string")

    positional, params, has_var_kw = _inspect_params(func)

    # Detect the parameter receiving Np
    chosen_np: str | None = np_param
    np_positional = False
    if chosen_np is not None:
        if chosen_np not in params and not has_var_kw:
            raise ValueError(f"Parameter {chosen_np!r} not found in signature {inspect.signature(func)}")
        if chosen_np in params and params[chosen_np].kind == inspect.Parameter.POSITIONAL_ONLY:
            np_positional = True
    else:
        for alias in NP_ALIASES:
            if alias in params:
                chosen_np = alias
                np_positional = params[alias].kind == inspect.Parameter.POSITIONAL_ONLY
                break
        if chosen_np is None:
            if len(positional) >= 2:
                chosen_np = positional[1].name
                np_positional = positional[1].kind == inspect.Parameter.POSITIONAL_ONLY
            elif has_var_kw:
                chosen_np = "Np"
            else:
                raise ValueError(f"Could not find an Np parameter in {inspect.signature(func)}; pass np_param=")

    # Detect optional hop parameter when hop_ratio is requested
    hop_param: str | None = None
    if hop_ratio is not None:
        for alias in HOP_ALIASES:
            if alias in params:
                hop_param = alias
                break
        if hop_param is None:
            if has_var_kw:
                hop_param = "L"
            else:
                raise ValueError(f"hop_ratio={hop_ratio} requested, but no hop parameter ({HOP_ALIASES}) found")

    # Detect coherence support and whether coherence defaults to True
    coherence_param: str | None = "coherence" if ("coherence" in params or has_var_kw) else None
    coherence_default_true = (
        "coherence" in params and params["coherence"].default is True
    )

    target: str | Callable[..., Any] = spec if spec is not None else func
    return AdaptedEstimator(
        target,
        np_param=chosen_np,
        np_positional=np_positional,
        hop_param=hop_param,
        hop_ratio=hop_ratio,
        coherence_param=coherence_param,
        coherence_default_true=coherence_default_true,
        fixed_kwargs=fixed_kwargs,
        output_order=output_order,
    )


def _is_direct_compatible(
    estimator: str | Callable[..., Any],
    adapter: AdaptedEstimator,
    options: list[dict[str, Any]],
    normalizations: tuple[str, ...],
) -> bool:
    """Return True when profiles.py can call the importable estimator without wrapping."""
    if not isinstance(adapter.target, str):
        return False
    if adapter.hop_ratio is not None or adapter.fixed_kwargs or adapter.output_order != "S,f,alpha":
        return False
    if adapter.coherence_default_true:
        return False
    if normalizations == ("builtin",) and adapter.coherence_param is None:
        return False

    func = resolve(adapter.target)
    positional, _, _ = _inspect_params(func)
    if len(positional) < 2 or positional[1].name != adapter.np_param:
        return False

    # Confirm direct output is already 2D-broadcastable without 1D expansion
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(64) + 1j * rng.standard_normal(64)) / np.sqrt(2)
    try:
        opt = restore(options[0]) if options else {}
        if normalizations == ("builtin",):
            raw = func(x, 8, coherence=True, **opt)
        else:
            raw = func(x, 8, **opt)
        if not isinstance(raw, (tuple, list)) or len(raw) != 3:
            return False
        S, f, a = np.broadcast_arrays(*raw)
        return S.ndim == 2 and f.shape == S.shape and a.shape == S.shape
    except Exception:
        return False


def options_for_windows(
    estimator: str | Callable[..., Any],
    windows: list[Any] | tuple[Any, ...] = DEFAULT_WINDOWS,
    window_2: Any = "boxcar",
) -> list[dict[str, Any]]:
    """Build profile option dicts matching the estimator's window keyword argument."""
    func = resolve(estimator) if isinstance(estimator, str) else estimator
    _, params, has_var_kw = _inspect_params(func)
    for key in WINDOW_PARAMS:
        if key in params:
            if key == "window_1" and "window_2" in params:
                return [{"window_1": w, "window_2": window_2} for w in windows]
            return [{key: w} for w in windows]
    if has_var_kw:
        return [{"window": w} for w in windows]
    raise ValueError(f"No recognized window parameter ({WINDOW_PARAMS}) in {inspect.signature(func)}; pass options=")


def _validate_options(options: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate that option dicts are JSON-serializable and restore list windows to tuples."""
    if not options or not all(isinstance(opt, dict) for opt in options):
        raise ValueError("options must be a non-empty list of dicts")
    out: list[dict[str, Any]] = []
    for opt in options:
        restored = restore(opt)
        for k, v in restored.items():
            if "window" in k.lower():
                ok_pair = isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], str)
                if not isinstance(v, str) and not ok_pair:
                    raise ValueError(f"Window option {k}={v!r} must be a window name or (name, param) tuple")
        try:
            json.dumps(restored)
        except TypeError as exc:
            raise ValueError(f"Option dict {opt!r} is not JSON-serializable") from exc
        out.append(restored)
    return out


def _validate_name(name: str) -> str:
    """Ensure the profile name is safe as a JSON filename stem."""
    if not name or name in (".", "..") or not _NAME_RE.match(name):
        raise ValueError(f"Invalid profile name {name!r}; use letters, digits, '.', '_', or '-'")
    return name


def check_estimator(
    estimator: str | Callable[..., Any],
    *,
    N: int = 1024,
    Np: int = 32,
    options: list[dict[str, Any]] | None = None,
    normalizations: tuple[str, ...] | list[str] = NORMALIZATIONS,
    seed: int = 0,
    np_param: str | None = None,
    hop_ratio: int | None = None,
    output_order: str = "S,f,alpha",
    fixed_kwargs: dict[str, Any] | None = None,
) -> CheckResult:
    """Run a white-noise sanity check on output shapes, frequency ranges, and coherence scale."""
    norms = _check_normalizations(normalizations)
    opts = _validate_options(options) if options is not None else [{}]
    adapter = (
        estimator
        if isinstance(estimator, AdaptedEstimator)
        else adapt_estimator(
            estimator,
            np_param=np_param,
            hop_ratio=hop_ratio,
            output_order=output_order,
            fixed_kwargs=fixed_kwargs,
        )
    )

    rng = np.random.default_rng(seed)
    x = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) / np.sqrt(2)
    errors: list[str] = []
    warnings: list[str] = []

    opt0 = opts[0]
    S, f, alpha = adapter(x, Np, coherence=(True if norms == ("builtin",) else None), **opt0)

    if S.ndim != 2 or S.size == 0:
        errors.append(f"Expected non-empty 2D output after broadcasting, got shape {S.shape}")
    if np.iscomplexobj(f) or np.iscomplexobj(alpha):
        errors.append("f and alpha must be real-valued arrays")
    if not (np.all(np.isfinite(S)) and np.all(np.isfinite(f)) and np.all(np.isfinite(alpha))):
        errors.append("Output contains NaN or Inf values")
    if S.size > 0 and float(np.max(np.abs(S))) == 0.0:
        errors.append("Output S is identically zero on white noise")

    if errors:
        raise ValueError("Estimator sanity check failed:\n  - " + "\n  - ".join(errors))

    f_min, f_max = float(np.min(f)), float(np.max(f))
    a_min, a_max = float(np.min(alpha)), float(np.max(alpha))
    if f_min < -0.5 - 1e-6 or f_max > 0.5 + 1e-6:
        errors.append(f"f range [{f_min:.4g}, {f_max:.4g}] exceeds normalized [-0.5, 0.5] (use fs=1)")
    if a_min < -1.0 - 1e-6 or a_max > 1.0 + 1e-6:
        errors.append(f"alpha range [{a_min:.4g}, {a_max:.4g}] exceeds normalized [-1, 1] (use fs=1)")

    if f_min >= -1e-6:
        warnings.append(f"f starts at {f_min:.3f} (no negative frequencies; complex signals may miss features)")
    tol_band = max(2.0 / N, 0.01)
    r_lo, r_hi = RATIO
    r_mid = 0.5 * (r_lo + r_hi)
    if max(float(np.abs(alpha - 0.1 * r).min()) for r in (r_lo, r_mid, r_hi)) > tol_band:
        errors.append(f"alpha grid does not cover the benchmark band [{0.1 * r_lo:.3g}, {0.1 * r_hi:.3g}]")
    elif max(float(np.abs(alpha - 0.4 * r).min()) for r in (r_lo, r_mid, r_hi)) > tol_band:
        warnings.append(
            f"alpha grid does not cover BPSK 0.4 band [{0.4 * r_lo:.3g}, {0.4 * r_hi:.3g}]; "
            "uncovered features score AUC 0.5"
        )

    d_probe = np.abs(alpha - (0.1 * r_mid + 0.0003))
    if float(d_probe.min()) > 2.0 / N:
        warnings.append(f"Coarse alpha spacing near {0.1 * r_mid:.3g} (nearest bin {float(d_probe.min()):.4g} > 2/N)")

    coh_zero: dict[str, float] = {}
    coh_off: dict[str, float] = {}
    d0 = np.abs(alpha)
    m0 = d0 <= max(0.5 / N, float(d0.min())) + 1e-12
    d1 = np.abs(alpha - 0.1)
    m1 = d1 <= max(0.5 / N, float(d1.min())) + 1e-12

    if float(d0.min()) > 2.0 / N:
        errors.append(f"alpha grid does not include alpha=0 (nearest={float(d0.min()):.4g})")
    else:
        for norm in norms:
            C, _, _ = coherent(x, Np, scd=adapter, options=opt0, normalization=norm)
            if not np.all(np.isfinite(C)):
                errors.append(f"Coherence ({norm}) contains NaN or Inf values")
                continue
            med0 = float(np.median(np.abs(C[m0])))
            med1 = float(np.median(np.abs(C[m1])))
            coh_zero[norm] = med0
            coh_off[norm] = med1
            low, high = COHERENCE_BOUNDS
            if not (low <= med0 <= high):
                errors.append(
                    f"White-noise median |C(alpha=0)| for {norm} is {med0:.4g} "
                    f"(expected {low}..{high}; check SCD scale)"
                )
            if med1 >= 0.7 * med0:
                errors.append(
                    f"White-noise |C(alpha=0.1)|={med1:.4g} is not well below |C(alpha=0)|={med0:.4g} ({norm})"
                )

    # Confirm remaining options run without raising
    if len(opts) > 1:
        x_small = x[: max(256, 8 * Np)]
        for extra_opt in opts[1:]:
            S_e, _, _ = adapter(x_small, Np, coherence=(True if norms == ("builtin",) else None), **extra_opt)
            if not np.all(np.isfinite(S_e)):
                errors.append(f"Option {extra_opt} produced non-finite output")

    if errors:
        raise ValueError("Estimator sanity check failed:\n  - " + "\n  - ".join(errors))

    return CheckResult(
        shape=tuple(int(d) for d in S.shape),
        f_range=(f_min, f_max),
        alpha_range=(a_min, a_max),
        coherence_zero=coh_zero,
        coherence_off=coh_off,
        warnings=warnings,
    )


def _resolve_options(
    estimator: str | Callable[..., Any],
    options: list[dict[str, Any]] | None,
    windows: list[Any] | tuple[Any, ...] | None,
    window_2: Any = "boxcar",
) -> list[dict[str, Any]]:
    """Resolve and validate options or window names for an estimator."""
    if options is not None and windows is not None:
        raise ValueError("Pass either options= or windows=, not both")
    if options is not None:
        return _validate_options(options)
    if windows is not None:
        return _validate_options(options_for_windows(estimator, windows, window_2=window_2))
    return [{}]


def _check_grid(Ns: tuple[int, ...] | list[int], nps: list[int] | None) -> tuple[int, int]:
    """Choose a small (N, Np) pair for check_estimator matching the requested grid."""
    check_N = min(1024, min(Ns))
    check_Np = min(32, max(8, check_N // 32))
    if nps:
        feasible = [v for v in nps if v <= check_N // 16]
        if feasible:
            check_Np = min(feasible, key=lambda v: abs(v - 32))
    return check_N, check_Np


def _default_resource_Ns(Ns: tuple[int, ...]) -> tuple[int, ...]:
    """Ensure at least two distinct signal lengths so Profile.predict fits N scaling."""
    unique = sorted(set(int(n) for n in Ns))
    if len(unique) >= 2:
        return tuple(unique)
    n0 = unique[0]
    other = n0 // 4 if n0 >= 1024 else n0 * 2
    return tuple(sorted({other, n0}))


def profile_estimator(
    estimator: str | Callable[..., Any],
    name: str | None = None,
    *,
    options: list[dict[str, Any]] | None = None,
    windows: list[Any] | tuple[Any, ...] | None = None,
    window_2: Any = "boxcar",
    Ns: tuple[int, ...] | list[int] = (4096,),
    nps: list[int] | tuple[int, ...] | None = None,
    trials: int = 90,
    seed: int = 0,
    normalizations: tuple[str, ...] | list[str] = NORMALIZATIONS,
    resource_Ns: tuple[int, ...] | list[int] | None = None,
    np_param: str | None = None,
    hop_ratio: int | None = None,
    output_order: str = "S,f,alpha",
    fixed_kwargs: dict[str, Any] | None = None,
    check: bool = True,
    save: bool = True,
    directory: str | Path = PROFILE_DIR,
    quiet: bool = False,
) -> Profile:
    """Validate, benchmark, and optionally save a profile for a user-supplied estimator."""
    if trials < 1:
        raise ValueError("trials must be at least 1")

    Ns_tuple = tuple(int(n) for n in Ns)
    if not Ns_tuple or any(n < 256 for n in Ns_tuple):
        raise ValueError("Each N in Ns must be at least 256")
    norms = _check_normalizations(normalizations)

    if name is None:
        if isinstance(estimator, str):
            name = estimator.split(":")[-1]
        else:
            name = getattr(estimator, "__name__", "custom")
    name = _validate_name(name)
    opts = _resolve_options(estimator, options, windows, window_2=window_2)

    if nps is not None:
        nps_list = [int(v) for v in nps]
        if not nps_list or any(v < 2 or v % 2 for v in nps_list):
            raise ValueError("nps must contain positive even integers")
        for n in Ns_tuple:
            if not any(v <= n // 16 for v in nps_list):
                raise ValueError(f"No Np in {nps_list} satisfies N/Np >= 16 for N={n}")
    else:
        nps_list = None

    adapter = adapt_estimator(
        estimator,
        np_param=np_param,
        hop_ratio=hop_ratio,
        output_order=output_order,
        fixed_kwargs=fixed_kwargs,
    )

    check_result: CheckResult | None = None
    if check:
        check_N, check_Np = _check_grid(Ns_tuple, nps_list)
        check_result = check_estimator(
            adapter,
            N=check_N,
            Np=check_Np,
            options=opts,
            normalizations=norms,
            seed=seed,
        )
        if not quiet:
            print(check_result, flush=True)

    direct = _is_direct_compatible(estimator, adapter, opts, norms)
    scd_arg: str | AdaptedEstimator = adapter.target if direct else adapter
    res_Ns = tuple(int(n) for n in resource_Ns) if resource_Ns is not None else _default_resource_Ns(Ns_tuple)

    profile = build_profile(
        name,
        scd_arg,
        options=opts,
        Ns=Ns_tuple,
        nps=nps_list,
        trials=trials,
        seed=seed,
        normalizations=norms,
        resource_Ns=res_Ns,
        quiet=quiet,
        save=False,
        directory=directory,
    )

    if check_result is not None:
        profile.info["check"] = check_result.to_dict()
    if not direct and (adapter_meta := adapter.to_dict()) is not None:
        profile.info["adapter"] = adapter_meta

    if save:
        profile.save(directory)
    return profile


def make_estimator(
    rec: Recommendation,
    profile: Profile | None = None,
    scd: str | Callable[..., Any] | None = None,
) -> Callable[..., Any]:
    """Return a callable x -> (coherence, f, alpha), rebuilding any saved adapter metadata."""
    source = scd if scd is not None else (profile.source if profile is not None else None)
    if source is None and rec.scd is None:
        raise ValueError("Pass profile= (with saved adapter metadata) or scd= for a non-importable estimator")
    return rec.estimator(source)


def _parse_windows(raw: list[str] | None) -> list[str] | None:
    """Split comma- or space-separated window names from CLI arguments."""
    if not raw:
        return None
    out: list[str] = []
    for item in raw:
        out.extend(part.strip() for part in item.split(",") if part.strip())
    return out or None


def _build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for profiling custom estimators."""
    parser = argparse.ArgumentParser(description="Build a benchmark profile for a custom SCD estimator.")
    parser.add_argument("estimator", help="Import path 'module:function' of the estimator.")
    parser.add_argument("--name", default=None, help="Profile name (defaults to function name).")
    parser.add_argument("--N", type=int, nargs="+", default=[4096], help="Signal length(s) to profile.")
    parser.add_argument("--nps", type=int, nargs="+", default=None, help="Explicit Np grid.")
    parser.add_argument("--trials", type=int, default=90, help="Detection trials per signal.")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed.")
    parser.add_argument("--windows", nargs="+", default=None, help="Window names to sweep (comma or space separated).")
    parser.add_argument("--window-2", default="boxcar", help="Second window when estimator uses window_1/window_2.")
    parser.add_argument("--options", default=None, help="JSON list of option dicts.")
    parser.add_argument("--kwargs", default=None, help="JSON dict of fixed extra keyword arguments.")
    parser.add_argument(
        "--normalizations",
        nargs="+",
        choices=("daniell", "welch", "builtin"),
        default=list(NORMALIZATIONS),
        help="Coherence normalizations to profile.",
    )
    parser.add_argument("--builtin-coherence", action="store_true", help="Shorthand for --normalizations builtin.")
    parser.add_argument("--np-param", default=None, help="Parameter name for Np (auto-detected if omitted).")
    parser.add_argument("--hop-ratio", type=int, default=None, help="Set hop L = max(1, Np // hop_ratio).")
    parser.add_argument(
        "--output-order",
        choices=("S,f,alpha", "S,alpha,f"),
        default="S,f,alpha",
        help="Return tuple order of the estimator.",
    )
    parser.add_argument("--resource-Ns", type=int, nargs="+", default=None, help="Signal lengths for resource measurements.")
    parser.add_argument("--directory", default=str(PROFILE_DIR), help="Directory to save the profile JSON.")
    parser.add_argument("--no-save", action="store_true", help="Build the profile without writing JSON.")
    parser.add_argument("--check-only", action="store_true", help="Run the white-noise sanity check and exit.")
    parser.add_argument("--skip-check", action="store_true", help="Skip the white-noise sanity check.")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for validating and profiling a user-supplied estimator."""
    args = _build_parser().parse_args(argv)
    norms = ("builtin",) if args.builtin_coherence else tuple(args.normalizations)
    opts = json.loads(args.options) if args.options else None
    fixed = json.loads(args.kwargs) if args.kwargs else None
    windows = _parse_windows(args.windows)

    if args.check_only:
        check_opts = _resolve_options(args.estimator, opts, windows, window_2=args.window_2)
        check_N, check_Np = _check_grid(args.N, args.nps)
        res = check_estimator(
            args.estimator,
            N=check_N,
            Np=check_Np,
            options=check_opts,
            normalizations=norms,
            seed=args.seed,
            np_param=args.np_param,
            hop_ratio=args.hop_ratio,
            output_order=args.output_order,
            fixed_kwargs=fixed,
        )
        print(res)
        return 0

    profile = profile_estimator(
        args.estimator,
        name=args.name,
        options=opts,
        windows=windows,
        window_2=args.window_2,
        Ns=args.N,
        nps=args.nps,
        trials=args.trials,
        seed=args.seed,
        normalizations=norms,
        resource_Ns=args.resource_Ns,
        np_param=args.np_param,
        hop_ratio=args.hop_ratio,
        output_order=args.output_order,
        fixed_kwargs=fixed,
        check=not args.skip_check,
        save=not args.no_save,
        directory=args.directory,
        quiet=args.quiet,
    )

    if not args.quiet:
        if not args.no_save:
            print(f"\nSaved profile to {Path(args.directory) / f'{profile.name}.json'}")
        all_profiles = {**load_profiles(args.directory), profile.name: profile}
        try:
            rec = recommend(args.N[0], profiles=all_profiles)
        except ValueError:
            rec = recommend(args.N[0], profiles=all_profiles, max_false=None)
        print("\nBest setting across available profiles:")
        print(rec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
