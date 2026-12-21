"""Spectral redundancy weights, weighted AUC and the confirmation ROC used by profiles.py."""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scf_test.signals import SIGNALS

RESULTS = Path(__file__).parent / "results"
LEVELS = ("high", "medium", "low")
FINAL_ROC_SIGNALS = {"BPSK, 0.1": "high", "BPSK, 0.4": "high", "SRRC 0.35": "medium", "SRRC 0.1": "low", "GMSK": "low"}
EXTRA_SIGNALS = {"SRRC 0.22": "srrc 0.22", "MSK": "msk", "2FSK": "2fsk"}      # each its own level, used only for its modulation
MODULATIONS = tuple(SIGNALS)
ROLL_OFFS = {0.1: "low", 0.22: "srrc 0.22", 0.35: "medium", 1.0: "high"}     # tested roll-offs; rect pulses stand for 1


def signal_weights(redundancy=None, modulation=None, roll_off=None, extra=False):
    """Weight of each spectral redundancy level; the modulation, if given, overrides `redundancy`.

    extra=True uses the levels of EXTRA_SIGNALS; otherwise the modulation gets the level of the closest feature width."""
    if modulation is not None:
        modulation = modulation.lower()
        if modulation not in MODULATIONS:
            raise ValueError(f"modulation must be one of {MODULATIONS}, or None and use redundancy")
        if modulation.startswith("rect"):
            return {"high": 1.0, "medium": 0.0, "low": 0.0}
        if not modulation.startswith("srrc"):
            level = {"gmsk": "low", "msk": "msk" if extra else "medium", "fsk2": "2fsk" if extra else "high"}[modulation]
            return {**dict.fromkeys(LEVELS, 0.0), level: 1.0}
        if roll_off is None:
            raise ValueError("SRRC needs roll_off")
        if not 0 <= roll_off <= 1:
            raise ValueError("roll_off must be between 0 and 1")
        tested = {b: level for b, level in ROLL_OFFS.items() if extra or level in LEVELS}
        share = {level: float(np.interp(roll_off, list(tested), row)) for level, row in zip(tested.values(), np.eye(len(tested)))}
        return {**dict.fromkeys(LEVELS, 0.0), **share}
    if redundancy is None:
        weights = dict.fromkeys(LEVELS, 1.0)
    elif isinstance(redundancy, str):
        if redundancy.lower() not in LEVELS:
            raise ValueError(f"redundancy must be None, one of {LEVELS}, or a dict of non-negative weights")
        weights = {level: float(level == redundancy.lower()) for level in LEVELS}
    else:
        given = {str(k).lower(): v for k, v in redundancy.items()}
        if unknown := set(given) - set(LEVELS):
            raise ValueError(f"unknown redundancy levels {unknown}; use {LEVELS}")
        weights = {level: float(given.get(level, 0.0)) for level in LEVELS}
    total = sum(weights.values())
    if total <= 0 or any(w < 0 for w in weights.values()):
        raise ValueError(f"redundancy must be None, one of {LEVELS}, or a dict of non-negative weights")
    return {level: w/total for level, w in weights.items()}


def auc(present, absent):
    """Area under the ROC, along the first axis."""
    n = len(present)
    ranks = rankdata(np.concatenate([present, absent]), axis=0)
    return (ranks[:n].sum(axis=0) - n*(n + 1)/2) / (n*len(absent))


def weighted_auc(auc_by_signal, weights, levels=None):
    """Weighted mean of AUCs: signals of one level are averaged, then the levels are weighted."""
    levels = levels or {**FINAL_ROC_SIGNALS, **EXTRA_SIGNALS}
    groups = {}
    for name, value in auc_by_signal.items():
        groups.setdefault(levels[name], []).append(np.asarray(value, dtype=float))
    used = {level: w for level, w in weights.items() if w > 0 and level in groups}
    if missing := [level for level, w in weights.items() if w > 0 and level not in groups]:
        warnings.warn(f"no signal for level {missing}; the other levels are reweighted")
    if not used:
        raise ValueError("no signal for any weighted level")
    return sum(w*np.mean(groups[level], axis=0) for level, w in used.items()) / sum(used.values())


def detection_snrs(N, kind="psd_judge"):
    """Saved SNRs (psd_judge.py; kind "extra_snr": profiles.calibrate_snrs) for N, extrapolated in log2(N) from the tested N if needed."""
    tables = {}
    for p in RESULTS.glob(f"{kind}_*.npz"):
        with np.load(p) as d:
            tables[int(p.stem.split("_")[-1])] = dict(zip(d["signals"].tolist(), np.array(d["snrs"])))
    if N in tables:
        return {k: [float(s) for s in v] for k, v in tables[N].items()}
    if len(tables) < 2:
        raise FileNotFoundError(f"no {kind} SNRs for N = {N}, and fewer than two other N to extrapolate from")
    (n0, t0), (n1, t1) = sorted(tables.items())[:2]
    step = np.log2(N/n0)/np.log2(n1/n0)
    return {k: [round(float(a + step*(b - a)), 1) for a, b in zip(t0[k], t1[k])] for k in t0}


def confirm(N, estimators, weights=None, trials=100, seed=0):
    """final_roc.py ROC of the estimators (name -> x -> (coherence, f, alpha)); AUC per signal and weighted."""
    import final_roc
    from profiles import EXTRA_SOURCES
    weights, signals, snrs = weights or signal_weights(), final_roc.SIGNALS, detection_snrs(N)
    if extra := {k: v for k, v in EXTRA_SOURCES.items() if weights.get(EXTRA_SIGNALS[k], 0) > 0}:
        signals, snrs = {**signals, **extra}, {**snrs, **detection_snrs(N, "extra_snr")}
    empty, random, real, _ = final_roc.trials(N, trials, snrs, seed, estimators, quiet=True, signals=signals)
    rows = []
    for s, name in enumerate(signals):
        for test, (h1, h0) in {"against noise": (real[s], [empty[:, :, s]]*3), "false advantage": (random[s], [empty[:, :, s]]*3),
                               "real detection": (real[s], random[s])}.items():
            value = np.mean([auc(h1[i], h0[i]) for i in range(3)], axis=0)
            rows += [{"test": test, "signal": name, "estimator": e, "auc": v} for e, v in zip(estimators, value)]
    table = pd.DataFrame(rows).pivot_table(index=["test", "estimator"], columns="signal", values="auc", sort=False)
    table["weighted"] = [weighted_auc(row.to_dict(), weights) for _, row in table.iterrows()]
    return table
