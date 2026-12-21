"""psd_judge.py with the symbol-rate feature at several alpha, to vary the rounding of Np*alpha (arguments: N trials samples_per_symbol...)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
import numpy as np
from scf_test.fsk import create_gmsk_signal
from scf_test.psk import create_rect_bpsk_signal, create_srrc_qpsk_signal
from scf_test.tests import add_cfo
import psd_judge
import theoretical_psd
from theoretical_psd import CFO, PSD, srrc
from parameter_selection import auc


def signals(N, T):
    """Signals and PSDs of psd_judge.py with T samples per symbol, at alpha = 1/T."""
    theoretical_psd.T = T
    theoretical_psd._msk_autocorrelation.cache_clear()
    count = N//T + 60
    qpsk = lambda beta: lambda _, rng: add_cfo(create_srrc_qpsk_signal(count, T, 21, beta, rng=rng), CFO)
    return {"BPSK, 0.1": (lambda _, rng: add_cfo(create_rect_bpsk_signal(count, T, rng=rng), CFO), PSD["bpsk"], 1/T),
            "SRRC 0.35": (qpsk(0.35), lambda f: srrc(np.asarray(f) - CFO, beta=0.35), 1/T),
            "SRRC 0.1": (qpsk(0.1), PSD["qpsk"], 1/T),
            "GMSK": (lambda _, rng: create_gmsk_signal(count, T, f_carrier=CFO, BT=0.3, gauss_filter_span=21, rng=rng)[0], PSD["gmsk"], 1/T)}


def main(N, count, lengths):
    results = Path(__file__).parent / "results"
    with np.load(results / f"psd_judge_{N}.npz") as saved:
        snrs = dict(zip(saved["signals"].tolist(), saved["snrs"].tolist()))
    for T in lengths:
        psd_judge.SIGNALS = signals(N, T)
        runs = psd_judge.trials(N, count, snrs, 20261219 + T)
        table = {label: np.array([[auc(*pair(v, i)) for i in range(3)] for v in runs.values()]) for label, pair in {
            "noise": lambda v, i: (v[2][i][:, 0], v[0][:, 0]), "false": lambda v, i: (v[1][i][:, 0], v[0][:, 0]),
            "real": lambda v, i: (v[2][i][:, 0], v[1][i][:, 0])}.items()}
        np.savez(results / f"psd_alpha_judge_{N}_T{T}.npz", **table, signals=list(runs), methods=psd_judge.METHODS,
                 setups=[f"{Np}/{a}" for Np, a in psd_judge.SETUPS])
        print(N, T, "done", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), [int(T) for T in sys.argv[3:]])
