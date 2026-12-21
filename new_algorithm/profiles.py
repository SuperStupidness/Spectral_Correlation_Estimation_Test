"""Benchmark profiles of SCD estimators (detection by spectral redundancy, memory, storage, time) and recommendations from them."""
import datetime
import functools
import importlib
import json
import platform
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
import numpy as np
import pandas as pd
from scipy import fft, signal as sp
from scf_test.algorithm import fam_flattop, psd, ssca_flattop
from scf_test.fsk import create_gmsk_signal
from scf_test.psk import create_rect_bpsk_signal, create_srrc_bpsk_signal, create_srrc_qpsk_signal
from scf_test.signals import SIGNALS
from scf_test.tests import add_cfo
from parameter_selection import EXTRA_SIGNALS, FINAL_ROC_SIGNALS, LEVELS, MODULATIONS, RESULTS, auc, detection_snrs, signal_weights
from theoretical_psd import CFO, FSK_DF, PSD, fsk2, msk, srrc

PROFILE_DIR = Path(__file__).parent / "profiles"
CONJUGATE_DIR = PROFILE_DIR / "conjugate"
CALIBRATION = PROFILE_DIR / "local" / "calibration.json"   # speed and memory on this computer, written by calibrate()
MIN_RATIO = 16                                # smallest N/Np: fewer averages give no reliable coherence
RESOURCES = ("peak_mib", "storage_mib", "time_s")
RATIO = (0.75, 1.0)                           # symbol rate relative to 1/10: features at 0.075 ... 0.1 (BPSK 0.4: 0.3 ... 0.4)
NORMALIZATIONS = ("daniell", "welch")
FEATURES = FINAL_ROC_SIGNALS
_bpsk = lambda n, rng: add_cfo(create_rect_bpsk_signal(n, 10, rng=rng), CFO)
_qpsk = lambda beta: lambda n, rng: add_cfo(create_srrc_qpsk_signal(n, 10, 21, beta, rng=rng), CFO)
SOURCES = {"BPSK, 0.1": (_bpsk, PSD["bpsk"], 0.1), "BPSK, 0.4": (_bpsk, PSD["bpsk"], 0.4),
           "SRRC 0.35": (_qpsk(0.35), lambda f: srrc(np.asarray(f) - CFO, beta=0.35), 0.1),
           "SRRC 0.1": (_qpsk(0.1), PSD["qpsk"], 0.1),
           "GMSK": (lambda n, rng: create_gmsk_signal(n, 10, f_carrier=CFO, BT=0.3, gauss_filter_span=21, rng=rng)[0],
                    PSD["gmsk"], 0.1)}
EXTRA_SOURCES = {"SRRC 0.22": (_qpsk(0.22), lambda f: srrc(np.asarray(f) - CFO, beta=0.22), 0.1),
                 "MSK": (SIGNALS["msk"].generate, lambda f: msk(np.asarray(f) - CFO), 0.1),
                 "2FSK": (SIGNALS["fsk2"].generate, lambda f: fsk2(np.asarray(f) - CFO), 0.1)}
TONES = {"2FSK": (CFO - FSK_DF, CFO + FSK_DF)}                    # spectral lines, a quarter of the power each; they add a feature at alpha = 2 FSK_DF
_srrc_bpsk = lambda beta: lambda n, rng: add_cfo(create_srrc_bpsk_signal(n, 10, 21, beta, rng=rng), CFO)
CONJUGATE_SOURCES = {"BPSK, 2fc": (_bpsk, PSD["bpsk"], 0.0),       # strongest conjugate feature: 2fc + offset (QPSK has none)
                     "SRRC 0.35, 2fc": (_srrc_bpsk(0.35), SOURCES["SRRC 0.35"][1], 0.0),
                     "SRRC 0.1, 2fc": (_srrc_bpsk(0.1), PSD["qpsk"], 0.0),
                     "GMSK, 2fc+Rs/2": (SOURCES["GMSK"][0], PSD["gmsk"], 0.05)}
CONJUGATE_FEATURES = {"BPSK, 2fc": "high", "SRRC 0.35, 2fc": "medium", "SRRC 0.1, 2fc": "low", "GMSK, 2fc+Rs/2": "low"}


def ssca_scd(x, Np, window_1="hamming", window_2="boxcar", conjugate=False):
    return ssca_flattop(x, Np=Np, window_1=window_1, window_2=window_2, conjugate=conjugate)


def fam_scd(x, Np, window_1="hamming", window_2="boxcar", hop_ratio=None, conjugate=False):
    """FAM with hop L = Np/hop_ratio; None takes the safe value for a(n) from hop_judge.py."""
    return fam_flattop(x, Np=Np, L=max(1, Np//(hop_ratio or safe_hop(window_1))), window_1=window_1, window_2=window_2,
                       conjugate=conjugate)


@functools.lru_cache(maxsize=None)
def safe_hop(window, Np=64, margin=1.05, pad=64):
    """Np/L without false peaks for this a(n): the power of two above its -25 dB width in bins, with margin (hop_judge.py)."""
    spectrum = np.abs(fft.fft(sp.get_window(window, Np), Np*pad))[:Np*pad//2]
    width = 2*(np.flatnonzero(spectrum > 10**(-25/20)*spectrum[0])[-1] + 1)/pad
    return 2**max(0, int(np.ceil(np.log2(margin*width))))


def fast_scp_scd(x, Np, conjugate=False):
    from new_algorithm import fast_scp
    return fast_scp(x, Np=Np, conjugate=conjugate)


def faster_sc_scd(x, Np, window_1="hann", alpha_max=0.5, conjugate=False):
    from new_algorithm import faster_sc
    return faster_sc(x, Np=Np, window=window_1, alpha_max=alpha_max, conjugate=conjugate)


_A = ("boxcar", "hamming", "blackmanharris", "flattop")
BUILTIN = {"ssca": ("profiles:ssca_scd", [{"window_1": a, "window_2": "boxcar"} for a in _A] + [{"window_1": "hamming", "window_2": "hamming"}]),
           "fam": ("profiles:fam_scd", [{"window_1": a, "window_2": "boxcar", "hop_ratio": h} for a, h in zip(_A, (16, 4, 8, 8))]),  # safe_hop
           "fast_scp": ("profiles:fast_scp_scd", [{}])}


def np_grid(N):
    """Np profiled by default at N."""
    return [2**k for k in range(4, 10) if 2**k <= N//MIN_RATIO]


def resolve(path):
    """Function from 'module:name'."""
    module, name = path.split(":")
    return getattr(importlib.import_module(module), name)


def _is_window(key):
    return "window" in key.lower() or key.lower() == "win"


def restore(option):
    """Values that JSON turned into lists back to tuples, as scipy.signal.get_window needs."""
    return {k: tuple(v) if isinstance(v, list) else v for k, v in (option or {}).items()}


def option_label(option):
    def one(k, v):
        if _is_window(k):
            return v if isinstance(v, str) else f"{v[0]}({v[1]})"
        return f"L=Np/{v}" if k == "hop_ratio" and v else f"{k}={v}"
    windows = "/".join(one(k, v) for k, v in option.items() if _is_window(k))
    return ", ".join(([windows] if windows else []) + [one(k, v) for k, v in option.items() if not _is_window(k)]) or "default"


def _psd(x, Np, normalization):
    N = len(x)
    if normalization == "daniell":
        return fft.ifftshift(psd(x, L=max(3, N//Np))), N
    if normalization == "welch":
        return fft.ifftshift(psd(x, L=Np, method="welch")), Np
    raise ValueError(f"normalization must be one of {NORMALIZATIONS}")


def _denominator(P, size, f, alpha, conjugate):
    """Coherence denominator at (f, alpha) from a PSD of `size` bins starting at frequency 0."""
    index = lambda v: np.rint(v*size).astype(int) % size
    return np.sqrt(P[index(f + alpha/2)] * P[index(alpha/2 - f if conjugate else f - alpha/2)])


def _check_normalizations(normalizations):
    normalizations = tuple(normalizations)
    if normalizations != ("builtin",) and (not normalizations or set(normalizations) - set(NORMALIZATIONS)):
        raise ValueError(f"normalizations must be ('builtin',) or taken from {NORMALIZATIONS}")
    return normalizations


def coherent(signal, Np=64, coherence=True, conjugate=False, *, scd, options=None, normalization="daniell"):
    """x -> (coherence or SCD, f, alpha) for an SCD function `scd(x, Np, **options) -> (S, f, alpha)`, normalized frequencies."""
    scd = resolve(scd) if isinstance(scd, str) else scd
    if "conjugate" in (options or {}):
        raise ValueError("pass conjugate as an argument of coherent(), not in options")
    options = {**restore(options), **({"conjugate": True} if conjugate else {})}
    signal = np.pad(signal, (0, 1)) if len(signal) % 2 else signal
    if normalization == "builtin":
        return scd(signal, Np, coherence=coherence, **options)
    S, f, alpha = scd(signal, Np, **options)
    if not coherence:
        return S, f, alpha
    return S / _denominator(*_psd(signal, Np, normalization), f, alpha, conjugate), f, alpha


def signal_group(conjugate=False, extra=False):
    """(sources, feature levels) of one group of test signals."""
    if conjugate and extra:
        raise ValueError("the extra signals have no conjugate profile")
    return (CONJUGATE_SOURCES, CONJUGATE_FEATURES) if conjugate else (EXTRA_SOURCES, EXTRA_SIGNALS) if extra else (SOURCES, FEATURES)


def snr_levels(N, conjugate=False, extra=False):
    """Three SNRs (dB) per feature, where the reference detector reaches AUC 0.65, 0.8 and 0.92 (psd_judge.py, calibrate_snrs)."""
    if not conjugate:
        return detection_snrs(N, "extra_snr" if extra else "psd_judge")
    path = RESULTS / f"conjugate_snr_{N}.npz"
    if not path.exists():
        raise FileNotFoundError(f"no conjugate SNRs for N = {N}; run: python profiles.py snr {N} --conjugate")
    with np.load(path) as d:
        return {k: [float(s) for s in v] for k, v in zip(d["signals"].tolist(), d["snrs"])}


def calibrate_snrs(N, conjugate=False, extra=False, trials=150, grid=tuple(range(-36, 9, 2)), seed=777):
    """SNRs where SSCA (hamming/boxcar, Daniell) detects each conjugate (Np 64) or extra (Np 128) feature against noise with AUC 0.65, 0.8 and 0.92."""
    if conjugate == extra:
        raise ValueError("choose conjugate or extra; the SNRs of the other signals come from psd_judge.py")
    option, features = [{"window_1": "hamming", "window_2": "boxcar"}], signal_group(conjugate, extra)[1]
    curves = np.array([auc(*(p[k][:, 0, 0, 0] for k in ("real", "empty"))) for p in (
        detection_trials("profiles:ssca_scd", option, N, [64 if conjugate else 128], trials, seed, ("daniell",), conjugate=conjugate,
                         snrs={k: [s]*3 for k in features}, extra=extra) for s in grid)])
    snrs = {k: [round(float(np.interp(v, np.maximum.accumulate(curves[:, c]), grid)), 1) for v in (0.65, 0.8, 0.92)]
            for c, k in enumerate(features)}
    np.savez(RESULTS / f"{'conjugate' if conjugate else 'extra'}_snr_{N}.npz", signals=list(snrs), snrs=list(snrs.values()), grid=grid, auc=curves)
    return snrs, curves


def tones(name, n, rng):
    """Spectral lines of a test signal with random phases, or 0 if it has none."""
    return sum(0.5*np.exp(2j*np.pi*(f*np.arange(n) + rng.random())) for f in TONES.get(name, ()))


@functools.lru_cache(maxsize=None)
def _shape(true_psd, length):
    """Amplitude spectrum of the random signal; the GMSK one is slow to compute."""
    return np.sqrt(true_psd(np.arange(length)/length))


def _draw(N, rng, level, snrs, conjugate=False, extra=False):
    """One trial: per feature, (signal + noise, random signal of equal PSD + the same noise, alpha), and noise alone."""
    noise = lambda n: (rng.standard_normal(n) + 1j*rng.standard_normal(n)) / np.sqrt(2)
    ratio, length, out = rng.uniform(*RATIO), 8*N, {}
    count = int(round(length/ratio))
    for name, (generate, true_psd, cycle) in signal_group(conjugate, extra)[0].items():
        x = generate(length//10 + 60, rng)[:length]
        y = fft.ifft(fft.fft(noise(length)) * _shape(true_psd, length)) + tones(name, length, rng)
        shift = rng.uniform(-1/32, 1/32)
        carrier = np.exp(2j*np.pi*shift*np.arange(N))
        x, y = (sp.resample(v, count)[(count - N)//2:][:N] for v in (x, y))
        x, y = (v / np.sqrt(np.mean(np.abs(v)**2)) * carrier for v in (x, y))
        z = 10**(-snrs[name][level]/20) * noise(N)
        out[name] = x + z, y + z, (2*CFO + cycle)*length/count + 2*shift if conjugate else cycle*length/count
    return out, noise(N)


def _call(scd, x, Np, option, normalizations, conjugate=False):
    extra = {"coherence": True} if normalizations == ("builtin",) else {}
    extra |= {"conjugate": True} if conjugate else {}
    return [np.ravel(v) for v in np.broadcast_arrays(*scd(x, Np, **extra, **option))]


def _psds(x, Np, normalizations):
    """PSD of x for each normalization; None if the estimator normalizes by itself."""
    return None if normalizations == ("builtin",) else [_psd(x, Np, n) for n in normalizations]


def _peaks(output, psds, where, conjugate=False):
    """max |coherence| near each alpha, normalization x feature; `where` holds the grid indices (empty: not covered)."""
    S, f, alpha = output
    out = np.zeros((len(psds or [None]), len(where)))
    for j, i in enumerate(where.values()):
        if len(i):
            size = np.abs(S[i])
            out[:, j] = [np.max(size / _denominator(*p, f[i], alpha[i], conjugate)) for p in psds] if psds else size.max()
    return out


def detection_trials(scd, options, N, nps, trials, seed=0, normalizations=NORMALIZATIONS, quiet=True, conjugate=False, snrs=None, extra=False):
    """Peaks (trial, Np, option, normalization, feature) of the signal, the random signal and noise; trial t uses SNR level t % 3."""
    scd = resolve(scd) if isinstance(scd, str) else scd
    options, normalizations = [restore(o) for o in options], _check_normalizations(normalizations)
    snrs, names = snrs or snr_levels(N, conjugate, extra), list(signal_group(conjugate, extra)[1])
    rng, shape = np.random.default_rng(seed), (trials, len(nps), len(options), len(normalizations), len(names))
    real, random, empty = np.empty(shape), np.empty(shape), np.empty(shape)
    call = lambda x, Np, option: _call(scd, x, Np, option, normalizations, conjugate)
    for t in range(trials):
        sources, z = _draw(N, rng, t % 3, snrs, conjugate, extra)
        for i, Np in enumerate(nps):
            noise_psds = _psds(z, Np, normalizations)
            psds = {k: [_psds(v, Np, normalizations) for v in sources[k][:2]] for k in names}
            for j, option in enumerate(options):
                output = call(z, Np, option)
                where = {}
                for k in names:
                    d = np.abs(output[2] - sources[k][2])
                    where[k] = np.flatnonzero(d <= max(0.5/N, d.min()) + 1e-12) if d.min() <= 2/N else d[:0].astype(int)
                empty[t, i, j] = _peaks(output, noise_psds, where, conjugate)
                for c, k in enumerate(names):
                    for out, v, p in zip((real, random), sources[k], psds[k]):
                        out[t, i, j][:, c] = _peaks(call(v, Np, option), p, {k: where[k]}, conjugate)[:, 0]
        if not quiet and t % 25 == 0:
            print(f"{N} trial {t}", flush=True)
    return {"real": real, "random": random, "empty": empty, "level": np.arange(trials) % 3}


def _auc(present, absent):
    """AUC along the first axis, and its Hanley-McNeil standard error."""
    A = auc(present, absent)
    n1, n0 = len(present), len(absent)
    q1, q2 = A/(2 - A), 2*A**2/(1 + A)
    return A, np.sqrt(np.maximum(A*(1 - A) + (n1 - 1)*(q1 - A**2) + (n0 - 1)*(q2 - A**2), 0) / (n1*n0))


def summarize(peaks, N, nps, options, normalizations=NORMALIZATIONS, conjugate=False, extra=False):
    """Detection rows: AUC (mean over the three SNR levels) and standard error of real detection, false advantage, and against noise."""
    real, random, empty, level = peaks["real"], peaks["random"], peaks["empty"], peaks["level"]
    features = signal_group(conjugate, extra)[1]
    values = {}
    for test in ("real", "false", "noise"):
        parts = []
        for s in np.unique(level):
            m = level == s
            parts.append(_auc(*{"real": (real[m], random[m]), "false": (random[m], empty), "noise": (real[m], empty)}[test]))
        values[test] = np.mean([p[0] for p in parts], axis=0), np.sqrt(np.sum([p[1]**2 for p in parts], axis=0))/len(parts)
    rows = []
    for i, Np in enumerate(nps):
        for j in range(len(options)):
            for n, normalization in enumerate(normalizations):
                for k, feature in enumerate(features):
                    row = {"N": N, "Np": int(Np), "option": j, "normalization": normalization, "feature": feature,
                           "level": features[feature], "trials": len(real)}
                    for test, (A, se) in values.items():
                        row[test], row[f"{test}_se"] = float(A[i, j, n, k]), float(se[i, j, n, k])
                    rows.append(row)
    return rows


def cost_group(option):
    """Options that differ only in their windows share time and memory."""
    return json.dumps({k: v for k, v in sorted(option.items()) if not _is_window(k)})


def resource_rows(scd, options, Ns=(1024, 4096, 16384), normalizations=NORMALIZATIONS, nps=None, max_memory=1500, runs=10,
                  min_time=0.5, conjugate=False):
    """Peak memory, storage and time per call for each cost group, normalization, N and Np (N/Np >= 16), by np_memory_gemini.max_np.

    Np doubles over the range of `nps`, or from 8 up. Each setting runs in its own process, so the order does not matter;
    the time is the fastest of `runs` calls or `min_time` seconds."""
    from np_memory_gemini import max_np
    normalizations, rows = _check_normalizations(normalizations), []
    groups = {cost_group(o): restore(o) for o in options}
    low, high = (2**int(np.floor(np.log2(min(nps)))), 2**int(np.ceil(np.log2(max(nps))))) if nps else (8, None)
    Ns = [N for N in Ns if N//MIN_RATIO >= low]
    for group, option in groups.items():
        for normalization in normalizations:
            func = functools.partial(coherent, scd=scd, options=option, normalization=normalization)
            for N in Ns:
                try:
                    r = max_np(func, N, max_memory=max_memory, coherence=True, conjugate=conjugate, runs=runs,
                               min_time=min_time, min_ratio=MIN_RATIO, min_np=low, max_cap=high)
                except Exception as error:
                    warnings.warn(f"resources at N = {N} ({group}, {normalization}) not measured: {error}")
                    continue
                rows += [{"group": group, "normalization": normalization, "N": N, "Np": s.Np,
                          "peak_mib": s.peak_bytes/2**20 if s.os_memory else np.nan,
                          "storage_mib": s.storage_bytes/2**20, "time_s": s.time_s} for s in r.table if s.measured]
    return rows


def _records(table):
    """Rows for JSON, which has no NaN."""
    return table.astype(object).where(table.notna(), None).to_dict("records")


def _resources(records):
    return pd.DataFrame(records).astype({m: float for m in RESOURCES if records})


def _estimate(table, N, Np):
    """Resources at (N, Np) from measured rows: the measured value, else log-log in N for the same Np, else a fit."""
    out = {}
    for metric in RESOURCES:
        known = table[metric].notna().values
        n, p, y = (table[c].values[known] for c in ("N", "Np", metric))
        out[metric] = _interpolate(n, p, y, N, Np) if known.any() else np.nan
    return out


def _interpolate(n, p, y, N, Np):
    same = p == Np
    if (exact := same & (n == N)).any():
        return float(y[exact][0])
    y = np.log(np.maximum(y, 1e-9))
    if same.sum() >= 2:
        lnN, y = np.log(n[same]), y[same]
        i, j = np.argsort(np.abs(lnN - np.log(N)))[:2]
        return float(np.exp(y[i] + (y[j] - y[i]) / (lnN[j] - lnN[i]) * (np.log(N) - lnN[i])))
    X = np.c_[np.ones(len(y)), np.log(n), np.log(p)]
    if len(np.unique(n)) < 2 or len(np.unique(p)) < 2:
        b = np.array([np.mean(y - X[:, 1:].sum(axis=1)), 1.0, 1.0])   # too few points for a fit: proportional to N and Np
    else:
        b = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(np.exp(b[0] + b[1]*np.log(N) + b[2]*np.log(Np)))


@dataclass
class Profile:
    name: str
    scd: str | None
    options: list
    normalizations: list
    detection: pd.DataFrame
    resources: pd.DataFrame
    info: dict = field(default_factory=dict)
    conjugate: bool = False

    def save(self, directory=None):
        directory = Path(directory or (CONJUGATE_DIR if self.conjugate else PROFILE_DIR))
        directory.mkdir(parents=True, exist_ok=True)
        data = {"name": self.name, "scd": self.scd, "options": self.options, "normalizations": self.normalizations,
                "conjugate": self.conjugate, "info": self.info, "detection": _records(self.detection),
                "resources": _records(self.resources)}
        path = directory / f"{self.name}.json"
        path.write_text(json.dumps(data, indent=1))
        return path

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        return cls(d["name"], d["scd"], [restore(o) for o in d["options"]], d["normalizations"],
                   pd.DataFrame(d["detection"]), _resources(d["resources"]), d.get("info", {}), d.get("conjugate", False))

    @property
    def source(self):
        """The SCD function: 'module:name' or the saved adapter of a custom estimator; None if it cannot be imported."""
        if self.scd is None and "adapter" in self.info:
            from custom_profile import AdaptedEstimator
            return AdaptedEstimator.from_dict(self.info["adapter"])
        return self.scd

    def _measured(self, group, normalization):
        """Measured resources of a cost group and normalization, or of all rows if it has none of its own."""
        r = self.resources
        for column, value in (("group", group), ("normalization", normalization)):
            if column in r and (r[column] == value).any():
                r = r[r[column] == value]
        return r.groupby(["N", "Np"], as_index=False)[list(RESOURCES)].mean()

    def predict(self, N, Np, option=0, normalization=None):
        """Peak memory (MiB), storage (MiB) and time (s) per call, from the measurements."""
        if self.resources.empty:
            return dict.fromkeys(RESOURCES, np.nan)
        return _estimate(self._measured(cost_group(self.options[option]), normalization or self.normalizations[0]), N, Np)

    def predict_rows(self, N, rows):
        """predict() for a table with columns Np, group and normalization, in its order."""
        if self.resources.empty:
            return pd.DataFrame(np.nan, index=rows.index, columns=list(RESOURCES))
        measured = {key: self._measured(*key) for key in set(zip(rows.group, rows.normalization))}
        return pd.DataFrame([_estimate(measured[r.group, r.normalization], N, r.Np) for r in rows.itertuples()], index=rows.index)


def build_profile(name, scd, options=None, Ns=(4096,), nps=None, trials=300, seed=0, normalizations=NORMALIZATIONS,
                  resource_Ns=(1024, 4096, 16384), quiet=False, save=True, directory=None, conjugate=False):
    """Profile of an SCD function `scd(x, Np, **option) -> (S, f, alpha)` (or 'module:name'); ('builtin',) uses its own coherence."""
    options, normalizations = [restore(o) for o in (options or [{}])], _check_normalizations(normalizations)
    rows, measured = [], set()
    for N in Ns:
        grid = nps or np_grid(N)
        measured.update(grid)
        peaks = detection_trials(scd, options, N, grid, trials, seed, normalizations, quiet, conjugate)
        rows += summarize(peaks, N, grid, options, normalizations, conjugate)
    profile = Profile(name, scd if isinstance(scd, str) else None, options, list(normalizations), pd.DataFrame(rows),
                      _resources(resource_rows(scd, options, resource_Ns, normalizations, nps=measured, conjugate=conjugate)),
                      _info(trials, seed, conjugate), conjugate)
    if save:
        profile.save(directory)
    return profile


def machine_name():
    """CPU model, architecture and OS; times of two profiles compare only if this is the same."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as file:
            cpu = next(line.split(":", 1)[1].strip() for line in file if line.startswith("model name"))
    except (OSError, StopIteration):
        cpu = platform.processor() or "unknown CPU"
    return f"{cpu}, {platform.machine()} {platform.system()}"


def _info(trials, seed, conjugate=False):
    if conjugate:
        alpha = {k: [(2*CFO + c)*RATIO[0] - 1/16, (2*CFO + c)*RATIO[1] + 1/16] for k, (_, _, c) in CONJUGATE_SOURCES.items()}
        snr = "three levels per feature, AUC averaged over them (calibrate_snrs)"
    else:
        alpha = {k: [c*RATIO[0], c*RATIO[1]] for k, (_, _, c) in SOURCES.items()}
        snr = "three levels per feature, AUC averaged over them (psd_judge.py)"
    return {"created": datetime.date.today().isoformat(), "machine": machine_name(),
            "trials": trials, "seed": seed, "conjugate": conjugate, "alpha": alpha,
            "signals": CONJUGATE_FEATURES if conjugate else FEATURES, "snr": snr,
            "note": "time and memory are for the machine that built the profile"}


def load_profiles(directory=PROFILE_DIR, calibrated=True):
    """Every profile in the folder; those measured by calibrate() on this computer get its speed and memory."""
    profiles = {p.stem: Profile.load(p) for p in sorted(Path(directory).glob("*.json"))}
    saved = _read_calibration() if calibrated else {}
    for p in profiles.values():
        entry = saved.get(_calibration_key(p))
        if entry and entry["identity"] == _identity(p):
            _apply_calibration(p, entry)
    return profiles


def _read_calibration():
    """Calibrated profiles of this computer; empty if there are none or the file is damaged or from another computer."""
    try:
        saved = json.loads(CALIBRATION.read_text())
        for entry in saved["profiles"].values():
            entry["identity"], entry["created"], _resources(entry["rows"])[["group", "normalization", "N", "Np"]]
        machine, profiles = saved["machine"], saved["profiles"]
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        warnings.warn(f"ignoring a damaged calibration file ({CALIBRATION}); run calibrate() to replace it")
        return {}
    if machine != machine_name():
        warnings.warn(f"ignoring the calibration of another computer ({machine}); run calibrate() to make one here")
        return {}
    return profiles


def _calibration_key(profile):
    return f"{'conjugate' if profile.conjugate else 'plain'}/{profile.name}"


def _identity(profile):
    """What was measured; a profile rebuilt since then no longer matches its old calibration."""
    return json.loads(json.dumps([profile.scd, profile.info.get("adapter"), profile.options, list(profile.normalizations),
                                  profile.info.get("created")]))


def _stored(profile, rows):
    """The profile's own predictions for the settings in `rows`."""
    return pd.concat([profile.predict_rows(N, r) for N, r in rows.groupby("N")]).loc[rows.index]


def _apply_calibration(profile, entry):
    """Measured rows replace the stored ones; stored times at other N are scaled by the median speed ratio."""
    rows = _resources(entry["rows"])
    before = _stored(profile, rows)
    rows["peak_mib"] = rows.peak_mib.fillna(before.peak_mib)                 # no reading on this OS: keep the stored memory
    others = profile.resources
    if not others.empty:
        others = others[~others.N.isin(rows.N)]
        others = others.assign(time_s=others.time_s * (rows.time_s / before.time_s).median())
    profile.resources = pd.concat([others, rows], ignore_index=True)
    profile.info = {**profile.info, "machine": machine_name(), "calibrated": entry["created"], "calibrated_N": sorted(set(rows.N.tolist()))}


def calibrate(N=4096, profiles=None, conjugate=False, save=True, quiet=False, **measure):
    """Re-measure speed and memory of every profiled setting at N on this computer; the detection scores do not change.

    load_profiles() uses the result from then on, on this computer only; delete profiles/local/ to go back.
    Returns the new values beside the ones the profiles had. `measure` goes to resource_rows (runs, min_time, max_memory)."""
    if profiles is None:
        profiles = load_profiles(CONJUGATE_DIR if conjugate else PROFILE_DIR, calibrated=False)
    saved, out = _read_calibration(), []
    for name, p in profiles.items():
        scd, nps = p.source, [int(v) for v in p.detection.Np.unique() if v <= N//MIN_RATIO]
        if scd is None or not nps:
            warnings.warn(f"{name} not calibrated: " + ("its function cannot be imported" if scd is None else f"no Np with N/Np >= {MIN_RATIO} at N = {N}"))
            continue
        rows = _resources(resource_rows(scd, p.options, (N,), p.normalizations, nps=nps, conjugate=p.conjugate, **measure))
        if rows.empty:
            continue
        before = _stored(p, rows)
        out.append(rows.assign(estimator=name, stored_time_s=before.time_s, stored_peak_mib=before.peak_mib))
        key, identity = _calibration_key(p), _identity(p)
        old = saved.get(key, {})
        kept = [r for r in old.get("rows", []) if r["N"] != N] if old.get("identity") == identity else []
        saved[key] = {"created": datetime.date.today().isoformat(), "identity": identity, "rows": kept + _records(rows)}
        if not quiet:
            ratio = (rows.time_s / before.time_s).median()
            print(f"{name}: {len(rows)} settings measured" + ("" if np.isnan(ratio) else f", {ratio:.2f}x the stored time"), flush=True)
    if not out:
        raise ValueError("nothing was measured")
    if save:
        CALIBRATION.parent.mkdir(parents=True, exist_ok=True)
        CALIBRATION.write_text(json.dumps({"machine": machine_name(), "profiles": saved}, indent=1))
    return pd.concat(out, ignore_index=True)[["estimator", "group", "normalization", "N", "Np", "time_s", "stored_time_s", "peak_mib",
                                              "stored_peak_mib", "storage_mib"]]


def candidates(N, weights, profiles, max_memory=None, max_storage=None, max_time=None, safety=1.15, max_false=None):
    """Every profiled setting with N/Np >= 16: weighted AUCs at the nearest profiled N, predicted resources at N, and if it is allowed."""
    limits = {"max_memory": max_memory, "max_storage": max_storage, "max_time": max_time}
    if bad := [k for k, v in limits.items() if v is not None and v <= 0]:
        raise ValueError(f"{bad[0]} must be positive or None")
    if N < 1 or safety <= 0:
        raise ValueError("N and safety must be positive")
    tables = [t for name, p in profiles.items() if (t := _scores(name, p, N, weights)) is not None]
    if not tables:
        raise ValueError(f"no profiled setting has N/Np >= {MIN_RATIO} for N = {N}")
    table = pd.concat(tables, ignore_index=True)
    ok = pd.Series(True, index=table.index)
    for limit, column, factor in ((max_memory, "peak_mib", safety), (max_storage, "storage_mib", 1), (max_time, "time_s", safety)):
        if limit is not None:
            ok &= table[column]*factor <= limit
    table["within_limits"] = ok
    table["allowed"] = ok & ((table.worst_false <= max_false) if max_false is not None else True)
    return table.sort_values("score", ascending=False, ignore_index=True)


def _tested_N(p, N):
    """The profiled N closest to N."""
    return min(p.detection.N.unique(), key=lambda n: abs(np.log2(n/N)))


def _untested(N, profiles, weights):
    """Weighted levels of the extra signals that some profile did not test at its N."""
    needed = {k for k, w in weights.items() if w > 0} - set(LEVELS)
    return {k for p in profiles.values() if not p.detection.empty
            for k in needed - set(p.detection.level[p.detection.N == _tested_N(p, N)])}


def _scores(name, p, N, weights):
    """Rows of candidates() for one profile, or None if it has no setting for N or no weighted level."""
    if p.detection.empty:
        return None
    tested = _tested_N(p, N)
    d = p.detection[(p.detection.N == tested) & (p.detection.Np <= N//MIN_RATIO)]
    used = {k: w for k, w in weights.items() if w > 0 and (d.level == k).any()}
    if not used:
        return None
    keys, total = ["Np", "option", "normalization"], sum(used.values())
    settings, levels = d.groupby(keys), d.assign(square=d.get("real_se", np.nan)**2).groupby([*keys, "level"])
    mean = levels[["real", "false", "noise"]].mean().unstack("level")
    se = (np.sqrt(levels.square.sum(min_count=1)) / levels.size()).unstack("level")
    score = {t: sum(w*mean[t][k] for k, w in used.items()) / total for t in ("real", "false", "noise")}
    table = pd.DataFrame({
        "score": score["real"], "score_se": np.sqrt(sum((w*se[k])**2 for k, w in used.items())) / total, "false": score["false"],
        "worst_false": d[d.level.isin(list(used))].groupby(keys).false.max(), "noise": score["noise"],
        **{k: mean["real"].get(k, np.nan) for k in LEVELS}, "tested_N": int(tested),
        "trials": settings.trials.max() if "trials" in d else 0}).reset_index()
    table.insert(0, "estimator", name)
    table.insert(2, "windows", [option_label(p.options[i]) for i in table.option])
    group = table.option.map(lambda i: cost_group(p.options[i]))
    return table.join(p.predict_rows(N, table.assign(group=group)))


def _table(N, profiles, conjugate, redundancy, modulation, roll_off, estimators=None, **rule):
    """The profiles that were asked for, the level weights and the candidates, for recommend() and compare_profiles()."""
    kind, directory = ("conjugate ", CONJUGATE_DIR) if conjugate else ("", PROFILE_DIR)
    if conjugate and modulation is not None and modulation.lower() in MODULATIONS:
        if not SIGNALS[modulation.lower()].conjugate:
            raise ValueError(f"{modulation.upper()} has no conjugate cycle frequencies; use conjugate=False")
        if modulation.lower() in ("msk", "fsk2"):
            raise ValueError(f"the conjugate profiles do not cover {modulation.upper()}")
    profiles = {k: p for k, p in (profiles if profiles is not None else load_profiles(directory)).items() if p.conjugate == conjugate}
    if estimators is not None:
        estimators = [estimators] if isinstance(estimators, str) else list(estimators)
        if missing := set(estimators) - set(profiles):
            raise ValueError(f"no {kind}profile for {missing}; have {list(profiles)}")
        profiles = {k: profiles[k] for k in estimators}
    if not profiles:
        raise FileNotFoundError(f"no {kind}profiles in {directory}; build them with build_profile()")
    weights = signal_weights(redundancy, modulation, roll_off, extra=True)
    if _untested(N, profiles, weights):
        weights = signal_weights(redundancy, modulation, roll_off)
    return profiles, weights, candidates(N, weights, profiles, **rule)


def _near_best(table, tolerance):
    return table.score >= table.score.max() - tolerance


def _choose(table, tolerance=0.005, time_tolerance=0.2):
    """Highest score among the settings within `tolerance` of the best that are near the fastest of them."""
    near = table[_near_best(table, tolerance)]
    time = near.time_s.fillna(np.inf)         # a setting without timings never wins on speed
    fast = near[time <= (1 + time_tolerance)*time.min()]
    return fast.sort_values(["score", "time_s"], ascending=[False, True], kind="stable").iloc[0]


@dataclass
class Recommendation:
    estimator_name: str
    Np: int
    option: dict
    normalization: str
    row: dict
    weights: dict
    table: pd.DataFrame
    reasons: list
    scd: object
    conjugate: bool = False
    N: int | None = None
    limits: dict = field(default_factory=dict)

    def estimator(self, scd=None):
        """Callable x -> (coherence, f, alpha) with the recommended settings; pass `scd` if its function cannot be imported."""
        scd = scd or self.scd
        if scd is None:
            raise ValueError("this profile's SCD function is not importable; pass it as scd=")
        return functools.partial(coherent, Np=self.Np, conjugate=self.conjugate, scd=scd, options=self.option,
                                 normalization=self.normalization)

    def code(self):
        """Standalone code of this setting that imports only numpy and scipy (portable.py)."""
        from portable import export_code
        return export_code(self)

    def show_code(self):
        """Print code(), ready to paste into a notebook."""
        print(self.code())

    def save_code(self, path, overwrite=False):
        """Write code() to a .py file; an existing file is kept unless overwrite=True."""
        path, code = Path(path), self.code()
        with open(path, "w" if overwrite else "x", encoding="utf-8") as file:
            file.write(code)
        return path

    def __str__(self):
        r, ratio = self.row, self.option.get("hop_ratio")
        lines = [f"Estimator: {self.estimator_name}" + (" (conjugate SCD)" if self.conjugate else ""), f"Np: {self.Np}",
                 f"Windows and options: {r['windows']}" + (f" ({max(1, self.Np//ratio)} samples)" if ratio else ""), f"Coherence: {self.normalization}",
                 f"Weighted AUC, real detection: {r['score']:.3f} (false advantage {r['false']:.3f}, worst feature {r['worst_false']:.3f}; 0.5 is ideal)",
                 f"Predicted per call at N: {r['peak_mib']:.0f} MiB memory, {r['storage_mib']:.0f} MiB output, {r['time_s']*1000:.0f} ms",
                 "Weights: " + ", ".join(f"{k} {v:.0%}" for k, v in self.weights.items() if v > 0), "Why:"]
        return "\n".join(lines + [f"  - {x}" for x in self.reasons])


def recommend(N, max_memory=None, max_storage=None, max_time=None, redundancy=None, modulation=None, roll_off=None,
              estimators=None, profiles=None, tolerance=0.005, time_tolerance=0.2, max_false=0.6, safety=1.15, conjugate=False):
    """Best profiled setting for N; memory and storage in MiB, time in s per call, max_false on the worst feature; None means no limit.

    Settings within `tolerance` of the best score tie; of those within `time_tolerance` of the fastest, the highest score wins.
    conjugate=True uses the conjugate-SCD profiles (real constellations and GMSK; QPSK has no conjugate features); there the levels group
    signal families (rect, SRRC 0.35, SRRC 0.1 and GMSK), since every BPSK 2fc feature has coherence 1."""
    if tolerance < 0 or time_tolerance < 0:
        raise ValueError("tolerance and time_tolerance must be >= 0")
    limits = {"max_memory": max_memory, "max_storage": max_storage, "max_time": max_time, "max_false": max_false}
    profiles, weights, table = _table(N, profiles, conjugate, redundancy, modulation, roll_off, estimators, safety=safety, **limits)
    allowed = table[table.allowed]
    if allowed.empty:
        raise ValueError("no profiled setting fits the limits" + (f" and max_false = {max_false}" if max_false is not None else "")
                         + "; see candidates() for the predictions")
    table["tied"] = table.index.isin(allowed.index[_near_best(allowed, tolerance)])
    row = _choose(allowed, tolerance, time_tolerance).to_dict()
    profile = profiles[row["estimator"]]
    reasons = [f"highest weighted real-detection AUC within the limits is {allowed.score.max():.3f}; {table.tied.sum()} setting(s) within "
               f"{tolerance} of it; of those within {time_tolerance:.0%} of the fastest, this scores highest",
               f"detection from the profile at N = {row['tested_N']}" + ("" if row["tested_N"] == N else
               f" (nearest profiled N to {N}; build a profile at N = {N} for an exact answer)"),
               f"{(~table.allowed).sum()} of {len(table)} profiled settings were removed by the limits"
               + (" or max_false" if max_false is not None else "")]
    if missing := _untested(N, profiles, signal_weights(redundancy, modulation, roll_off, extra=True)):
        reasons.append(f"{', '.join(sorted(missing))} was not tested in every profile at this N, so the closest tested feature width is used instead")
    if row["score_se"] > 0.01:
        reasons.append(f"its score has standard error {row['score_se']:.3f} ({row['trials']} trials), so scores "
                       f"closer than about {2*row['score_se']:.2f} are not reliably different; build the profile with more trials")
    if np.isnan(row["time_s"]):
        reasons.append("its profile has no speed or memory measurements")
    if "calibrated" in profile.info:
        reasons.append(f"speed and memory re-measured on this computer ({profile.info['calibrated']}, N = {profile.info['calibrated_N']})")
    elif max_time is not None and profile.info.get("machine", machine_name()) != machine_name():
        reasons.append(f"times are from another computer ({profile.info['machine']}); run calibrate({N}) to measure them here")
    if table.tested_N.nunique() > 1:
        reasons.append(f"profiles were measured at different N ({sorted(table.tested_N.unique())}), so their AUCs are less comparable")
    return Recommendation(row["estimator"], int(row["Np"]), profile.options[int(row["option"])], row["normalization"],
                          row, weights, table, reasons, profile.source, conjugate, N, limits)


def _notes(profile, row, N):
    """What makes one compared row less comparable with the others."""
    d = profile.detection[(profile.detection.N == row.tested_N) & (profile.detection.Np == row.Np) & (profile.detection.option == row.option)
                          & (profile.detection.normalization == row.normalization)]
    missed = d.feature[(d[["real", "false", "noise"]] == 0.5).all(axis=1)].tolist()
    machine = profile.info.get("machine", "unknown")
    return "; ".join(note for note, applies in (
        ("no setting fits the limits", not row.allowed),
        (f"profiled at N = {row.tested_N}", row.tested_N != N),
        (f"only {row.trials} trials", row.trials < 300),
        (f"does not cover {', '.join(missed)}", missed),
        ("no speed or memory measurements", np.isnan(row.time_s)),
        (f"timed on another machine ({machine})", not np.isnan(row.time_s) and machine != machine_name())) if applies)


def compare_profiles(N, profiles=None, redundancy=None, modulation=None, roll_off=None, max_memory=None, max_storage=None,
                     max_time=None, max_false=0.6, safety=1.15, per_np=False, conjugate=False):
    """One row per profile, best score first: the setting recommend() would pick from it alone; per_np=True gives one row per Np.

    `behind` is the score gap to the best row (of the same Np if per_np), and `verdict` is "too close to call" when that gap is
    under two standard errors. `note` says what makes a row less comparable."""
    profiles, _, table = _table(N, profiles, conjugate, redundancy, modulation, roll_off, max_memory=max_memory,
                                max_storage=max_storage, max_time=max_time, safety=safety, max_false=max_false)
    rows = pd.DataFrame([_choose(g[g.allowed] if g.allowed.any() else g)
                         for _, g in table.groupby(["estimator", "Np"] if per_np else ["estimator"])])
    out = []
    for _, g in rows.groupby("Np") if per_np else [(None, rows)]:
        g = g.sort_values(["allowed", "score"], ascending=False)
        best = g.iloc[0]
        gap, se = (best.score - g.score).where(g.allowed), np.hypot(g.score_se, best.score_se)
        verdict = np.select([~g.allowed, se.isna(), gap <= 2*se], ["outside the limits", "no standard error", "too close to call"], "behind")
        verdict[0] = "best" if best.allowed else verdict[0]
        out.append(g.assign(behind=gap, verdict=verdict, note=[_notes(profiles[r.estimator], r, N) for r in g.itertuples()]))
    return pd.concat(out, ignore_index=True)[["estimator", "Np", "windows", "normalization", "score", "score_se", "behind", "verdict", *LEVELS,
                                              "worst_false", "peak_mib", "storage_mib", "time_s", "tested_N", "trials", "note"]]


def _merge(name, N, raw):
    """Peaks of every saved chunk of one estimator at one N."""
    data = [np.load(f) for f in sorted(raw.glob(f"{name}_{N}_*.npz"))]
    return {k: np.concatenate([d[k] for d in data]) for k in ("real", "random", "empty", "level")}, list(data[0]["nps"])


def main(args):
    """calibrate [N] | snr N | detect name N trials seed | summarize name [--remeasure]; all take --conjugate, snr and detect also --extra."""
    conjugate, extra, remeasure = "--conjugate" in args, "--extra" in args, "--remeasure" in args
    command, *args = [a for a in args if not a.startswith("--")]
    if command == "calibrate":
        calibrate(*map(int, args[:1]), conjugate=conjugate)
    elif command == "snr":
        print(calibrate_snrs(int(args[0]), conjugate, extra)[0])
    elif command == "detect":
        name, (N, trials, seed) = args[0], map(int, args[1:4])
        raw = (CONJUGATE_DIR if conjugate else PROFILE_DIR) / "raw" / ("extra" if extra else "")
        peaks = detection_trials(*BUILTIN[name], N, np_grid(N), trials, seed, quiet=False, conjugate=conjugate, extra=extra)
        raw.mkdir(parents=True, exist_ok=True)
        np.savez(raw / f"{name}_{N}_{seed}.npz", nps=np_grid(N), **peaks)
    elif command == "summarize":
        name, directory, rows, trials = args[0], CONJUGATE_DIR if conjugate else PROFILE_DIR, [], 0
        path, options = BUILTIN[name]
        for raw, extra in ((directory / "raw", False), (directory / "raw/extra", True)):
            for N in sorted({int(p.stem.split("_")[-2]) for p in raw.glob(f"{name}_*.npz")}):
                peaks, nps = _merge(name, N, raw)
                rows, trials = rows + summarize(peaks, N, nps, options, conjugate=conjugate, extra=extra), max(trials, len(peaks["real"]))
        detection, old = pd.DataFrame(rows), directory / f"{name}.json"
        resources = Profile.load(old).resources if old.exists() and not remeasure else \
            _resources(resource_rows(path, options, nps=detection.Np.unique().tolist(), conjugate=conjugate))
        Profile(name, path, options, list(NORMALIZATIONS), detection, resources, _info(trials, "chunks", conjugate), conjugate).save()


if __name__ == "__main__":
    import profiles                           # the measuring subprocess cannot import functions of __main__
    profiles.main(sys.argv[1:])
