"""Radar templates from the two-dimensional volume-integral solver, in which the reflection of the sheath itself is included.

In the one-dimensional transfer-matrix template, only the path through the sheath to the body and back is retained. Here the
stepped-frequency backscatter of the sheathed cylinder (vie_lib, TM, 20 cells per wavelength at 12 GHz) is used instead.

  python vie_templates_2d.py nominal     -> results/vie/templates_2d.npz      (N = 8, 16, 32; used by hw_campaign --template 2d)
  python vie_templates_2d.py ensemble    -> results/vie/ensemble_2d_N*.npz     (random sheaths; resumable; about 1 h on 2 cores)
  python vie_templates_2d.py analyze     -> results/vie/sheath_uncertainty_2d.csv, summary_2d.json, figures/vie/ensemble_2d.png

A GMRES tolerance of 1e-4 changes the backscatter by about 0.1%, far below the detection effects studied.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json, pathlib, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from vie_lib import grid, sheathed_body, VIE2D, plane_wave, far_field

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results" / "vie", ROOT / "figures" / "vie"
C0 = 299792458.0
BAND = (8e9, 12e9)
NOMINAL = dict(fp_peak=10e9, nu=5e9, peak_frac=0.3, width_frac=0.24)      # nominal sheath
BARE = dict(fp_peak=1.0)                                                  # no plasma: "ignore the sheath" template
TOL = 1e-4


def backscatter(args):
    f, kw = args
    Rt = 0.10                                         # body 5 cm + sheath 5 cm
    h = C0 / BAND[1] / 20
    m = int(np.ceil(2 * Rt * 1.02 / h))
    X, Y, h = grid(m, m * h)
    chi = sheathed_body(X, Y, f, **kw)
    k0 = 2 * np.pi * f / C0
    E, it, info = VIE2D(k0, h, m, chi).solve(plane_wave(X, Y, k0), tol=TOL)
    return complex(far_field(E, chi, X, Y, h, k0, [np.pi])[0])


def spectrum(pool, N, kw):
    return np.array(pool.map(backscatter, [(f, kw) for f in np.linspace(*BAND, N)]))


def draw_sheath(rng):
    """A random sheath is drawn over the ranges of the one-dimensional ensemble: peak plasma frequency, log-uniform
    collision frequency, profile centre and width."""
    return dict(fp_peak=rng.uniform(8e9, 12e9), nu=10 ** rng.uniform(9, np.log10(2e10)),
                peak_frac=rng.uniform(0.2, 0.4), width_frac=rng.uniform(0.16, 0.32))


def nominal():
    out = {}
    with Pool(os.cpu_count()) as pool:
        for N in (8, 16, 32):
            t = time.time()
            out[f"s{N}"] = spectrum(pool, N, NOMINAL)
            out[f"bare{N}"] = spectrum(pool, N, BARE)
            print(f"N={N}: {time.time() - t:.0f}s", flush=True)
    np.savez(RES / "templates_2d.npz", **out)
    print("saved", RES / "templates_2d.npz")


def ensemble(N, n_total, seed):
    path = RES / f"ensemble_2d_N{N}.npz"
    if path.exists():
        d = np.load(path, allow_pickle=True); S, P = list(d["S"]), list(d["P"])
    else:
        S, P = [], []
    rng = np.random.default_rng(seed)
    draws = [draw_sheath(rng) for _ in range(n_total)]                    # fixed sequence, so that an interrupted run is resumed
    with Pool(os.cpu_count()) as pool:
        for i in range(len(S), n_total):
            t = time.time()
            S.append(spectrum(pool, N, draws[i])); P.append(draws[i])
            np.savez(path, S=np.array(S), P=np.array(P, dtype=object))
            print(f"N={N}: sheath {i + 1}/{n_total} ({time.time() - t:.0f}s)", flush=True)


def analyze(n_train_frac=0.4, snrs=(4.0, 8.0), pfa=0.1, seed=7):
    from qmf_lib import nmf, msd, draw_returns, cfar_threshold, pd_curve, snr_equivalent, truncated_vector
    rng = np.random.default_rng(seed)
    grid_db = np.linspace(-6, 16, 45)
    T = np.load(RES / "templates_2d.npz")
    rows, summ = [], {}
    for N in (8, 16):
        d = np.load(RES / f"ensemble_2d_N{N}.npz", allow_pickle=True)
        S = d["S"] / np.linalg.norm(d["S"], axis=1, keepdims=True)
        n_tr = int(n_train_frac * len(S)); tr, te = S[:n_tr], S[n_tr:]
        U, sv, _ = np.linalg.svd(tr.T, full_matrices=True)
        energy = np.cumsum(sv ** 2) / np.sum(sv ** 2)
        nom, bare = T[f"s{N}"], T[f"bare{N}"]
        e1 = cfar_threshold(N, pfa)
        curve = pd_curve(nom, grid_db, lambda R: nmf(R, nom), e1, rng)
        mism = lambda a, b: 10 * np.log10(abs(np.vdot(a, b)) ** 2 / (np.vdot(a, a).real * np.vdot(b, b).real))
        summ[f"N{N}"] = dict(n_train=n_tr, n_test=len(te), energy_rank1=float(energy[0]), energy_rank2=float(energy[1]),
                             mismatch_nominal_vs_test_db_median=float(np.median([mism(nom, s) for s in te])),
                             mismatch_nominal_vs_test_db_worst=float(np.min([mism(nom, s) for s in te])),
                             mismatch_bare_vs_nominal_db=float(mism(bare, nom)))
        for snr in snrs:
            res = {}
            for st in te:
                R1 = draw_returns(st, 200, snr, True, rng)
                for name, val in [("oracle", nmf(R1, st) > e1), ("nominal", nmf(R1, nom) > e1),
                                  ("bare body (sheath ignored)", nmf(R1, bare) > e1)] + \
                                 [(f"MSD k={k}", msd(R1, U[:, :k]) > cfar_threshold(N, pfa, k)) for k in (1, 2, 3, 4)]:
                    res.setdefault(name, []).append(val.mean())
            for name, v in res.items():
                v = np.array(v)
                rows.append(dict(N=N, snr_db=snr, detector=name, pd_mean=v.mean(), pd_worst5=np.percentile(v, 5),
                                 loss_mean_db=snr - float(snr_equivalent(v.mean(), curve, grid_db))))
    for N in (8, 16, 32):                       # loss of rank-1 template loading for the two-dimensional template
        s = T[f"s{N}"]; s1 = truncated_vector(s, 1)
        summ[f"rank1_truncation_db_N{N}"] = float(10 * np.log10(abs(np.vdot(s, s1)) ** 2 /
                                                              (np.vdot(s, s).real * np.vdot(s1, s1).real)))
    df = pd.DataFrame(rows); df.to_csv(RES / "sheath_uncertainty_2d.csv", index=False)
    json.dump(summ, open(RES / "summary_2d.json", "w"), indent=2)
    print(df.pivot_table(index=["N", "snr_db"], columns="detector", values="loss_mean_db").round(2).to_string())
    print(json.dumps(summ, indent=1))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    f32 = np.linspace(*BAND, 32) / 1e9
    for key, lab in (("s32", "sheathed (nominal)"), ("bare32", "bare body")):
        ax[0].plot(f32, 20 * np.log10(np.abs(T[key])), "o-", ms=3, label=lab)
    ax[0].set_xlabel("frequency [GHz]"); ax[0].set_ylabel("backscatter [dB]"); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=8)
    for N, mk in ((8, "o"), (16, "s")):
        d = np.load(RES / f"ensemble_2d_N{N}.npz", allow_pickle=True)
        S = d["S"] / np.linalg.norm(d["S"], axis=1, keepdims=True)
        sv = np.linalg.svd(S[:int(n_train_frac * len(S))].T, compute_uv=False)
        ax[1].semilogy(np.arange(1, len(sv) + 1), 1 - np.cumsum(sv ** 2) / np.sum(sv ** 2) + 1e-12, mk + "-", label=f"N={N}")
    ax[1].set_xlabel("rank k"); ax[1].set_ylabel("energy outside rank-k subspace"); ax[1].grid(alpha=0.3); ax[1].legend()
    fig.tight_layout(); fig.savefig(FIG / "ensemble_2d.png", dpi=200)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "nominal"
    if what == "nominal":
        nominal()
    elif what == "ensemble":
        ensemble(8, 200, seed=11)
        ensemble(16, 100, seed=12)
    elif what == "analyze":
        analyze()
