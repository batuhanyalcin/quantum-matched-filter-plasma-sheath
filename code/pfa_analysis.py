"""False alarms measured directly on the null-only sessions (hw_campaign.py --sets H0) in results/pfa/.

For every session, the per-chain fidelity f is calibrated from the identity circuits and the floor b from the zero-overlap
circuits; chains are screened with the fidelity rule (f >= 0.5 x the batch's 75th-percentile f) and, as a second variant,
with the calibration-scatter screen of control_analysis.py. At design P_FA = 0.1, 1e-2 and 1e-3, the hardware decision
T_hat = (P0 - b)/f > eta, with the assumed floor (1 - f)/N or the measured floor, is paired with the exact NMF decision on
the same null trial (exact McNemar test on the discordant trials).

The number of false alarms on these trials is then predicted by the residual model (mean m0 + m1 x, variance
shot + v0 + v1 x^2, x = T - 1/N) as sum_i Phi_bar{[eta - T_i - mu(T_i)] / sigma(T_i)}, with the model
  prospective - fitted on the earlier full batch (null and signal trials) of the same device, N and chains
                (results/control/), with the shots, mean f and floor of this session in the shot term;
  in sample   - fitted on the null trials of this session.

pfa_false_alarms.csv (one row per session, screen, floor and rate) and pfa_summary.json (pooled over sessions) are written
to --out (default results/pfa/):
    python pfa_analysis.py
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import beta, binom, binomtest, kstest, norm

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qmf_lib import nmf, fidelity_from_cal, cfar_threshold  # noqa: E402

RES = HERE.parent / "results"
_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--pfa", default=str(RES / "pfa"), help="folder with the null-only sessions")
_ap.add_argument("--control", default=str(RES / "control"), help="folder with the full batches (prospective model)")
_ap.add_argument("--out", default=None, help="output folder (default: --pfa)")
_a = _ap.parse_args()
PFA, CONTROL = pathlib.Path(_a.pfa), pathlib.Path(_a.control)
OUT = pathlib.Path(_a.out) if _a.out else PFA
ALL_SETS = ("H0", "H1@4dB", "H1@8dB")
ALPHAS = (0.1, 0.01, 0.001)


def load(sd, b):
    """One batch is loaded: raw P0, circuit kinds, chains, ideal P0 (T), per-chain f and measured floor, screened chains."""
    info = json.load(open(sd / "session.json"))
    d = np.load(sd / f"{b['name']}_data.npz", allow_pickle=True)
    meta = [tuple(m) for m in d["meta"]]
    kind = np.array([m[0] for m in meta]); idx = np.array([int(m[1]) for m in meta]); lay = np.array([int(m[2]) for m in meta])
    N, L, P = int(b["N"]), len(b["layouts"]), np.asarray(d["P_raw"], float)
    T = np.full(len(meta), np.nan)
    for k in b.get("sets", ALL_SETS):
        m = kind == k
        T[m] = nmf(d[f"R_{k}"][idx[m]], d["s"])
    T[kind == "CAL"] = 1.0; T[kind == "CAL0"] = 0.0
    grid, nt = list(info.get("cal_grid") or []), int(info.get("n_calt") or 0)
    if grid and nt:
        m = kind == "CALT"; T[m] = np.asarray(grid)[idx[m] // nt]
    f = np.array([fidelity_from_cal(P[(kind == "CAL") & (lay == l)], N) for l in range(L)])
    bm = np.array([P[(kind == "CAL0") & (lay == l)].mean() if ((kind == "CAL0") & (lay == l)).any() else np.nan for l in range(L)])
    keep = np.array([l for l in range(L) if f[l] >= 0.5 * np.percentile(f, 75)])
    calres = np.full(L, np.nan)                       # calibration-scatter screen, as in control_analysis.py
    for l in range(L):
        mc = np.isin(kind, ("CAL", "CAL0", "CALT")) & (lay == l)
        if mc.sum() > 3 and np.ptp(T[mc]) > 0:
            Xc = np.c_[np.ones(mc.sum()), T[mc]]
            calres[l] = np.std(P[mc] - Xc @ np.linalg.lstsq(Xc, P[mc], rcond=None)[0], ddof=2)
    keep_s = np.array([l for l in keep if not calres[l] > 3 * np.nanmedian(calres[keep])])
    return dict(info=info, sess=sd.name, N=N, L=L, P=P, kind=kind, lay=lay, T=T, f=f, b_meas=bm, keep=keep,
                keep_s=keep_s, shots=int(info["shots"]), layouts=[tuple(x) for x in b["layouts"]],
                sets=tuple(b.get("sets", ALL_SETS)), backend=info["backend"])


def floors(B, which):
    return B["b_meas"] if which == "measured" else (1 - B["f"]) / B["N"]


def fit_model(B, mask, floor):
    """The residual model is fitted on the circuits in mask (as in paired_tests.py): mean m0 + m1 x, variance shot + v0 + v1 x^2."""
    N, f, bfl = B["N"], B["f"], floors(B, floor)
    lay, T, P = B["lay"][mask], B["T"][mask], B["P"][mask]
    fl, bl = f[lay], bfl[lay]
    e = (P - bl) / fl - T; x = T - 1 / N
    A = np.c_[np.ones_like(x), x]; mc, *_ = np.linalg.lstsq(A, e, rcond=None)
    r2 = (e - A @ mc) ** 2
    pp = np.clip(fl * T + bl, 1e-6, 1 - 1e-6)
    vc, *_ = np.linalg.lstsq(np.c_[np.ones_like(x), x ** 2], r2 - pp * (1 - pp) / B["shots"] / fl ** 2, rcond=None)
    vc = np.maximum(vc, 0.0)
    return dict(m0=mc[0], m1=mc[1], v0=vc[0], v1=vc[1], N=N)


def predicted_count(M, t, eta, shots, fbar, bbar):
    pp = np.clip(fbar * t + bbar, 1e-6, 1 - 1e-6)
    x = t - 1 / M["N"]
    mu = M["m0"] + M["m1"] * x
    sd = np.sqrt(pp * (1 - pp) / shots / fbar ** 2 + M["v0"] + M["v1"] * x ** 2)
    return float(norm.sf((eta - t - mu) / sd).sum())


def reference_batch(B):
    """The full batch (all three sets) of the same device, N and chains, run before this session, is returned."""
    best = None
    for sd in sorted(CONTROL.glob("2026*")):
        if sd.name >= B["sess"]:
            continue
        info = json.load(open(sd / "session.json"))
        if info.get("fake") or info["backend"] != B["backend"]:
            continue
        for b in info["batches"]:
            if (int(b["N"]) == B["N"] and set(b.get("sets", ALL_SETS)) == set(ALL_SETS)
                    and [tuple(x) for x in b["layouts"]] == B["layouts"] and (sd / f"{b['name']}_data.npz").exists()):
                best = (sd, b)
    return load(*best) if best else None


def mcnemar(h, e):
    return float(binomtest(min(h, e), h + e, 0.5).pvalue) if h + e else 1.0


rows, ks = [], {}
for sd in sorted(PFA.glob("2026*")):
    info = json.load(open(sd / "session.json"))
    if info.get("fake"):
        continue
    for b in info["batches"]:
        if tuple(b.get("sets", ALL_SETS)) != ("H0",) or not (sd / f"{b['name']}_data.npz").exists():
            continue
        B = load(sd, b)
        R = reference_batch(B)
        _t0 = B["T"][B["kind"] == "H0"]                  # exact NMF on every null trial: Beta(1, N-1) by construction
        ks[B["sess"]] = dict(N=B["N"], n=int(len(_t0)), ks_p=float(kstest(_t0, beta(1, B["N"] - 1).cdf).pvalue))
        print(f"{B['sess']} N={B['N']}: {len(B['keep'])}/{B['L']} chains kept ({len(B['keep_s'])} after the scatter screen); "
              f"prospective model from {R['sess'] if R else 'none'}")
        for screen, kept in (("main", B["keep"]), ("scatter", B["keep_s"])):
            m0 = (B["kind"] == "H0") & np.isin(B["lay"], kept)
            t = B["T"][m0]; lay0 = B["lay"][m0]
            for floor in ("assumed", "measured"):
                bfl = floors(B, floor)
                th = (B["P"][m0] - bfl[lay0]) / B["f"][lay0]
                fbar, bbar = float(np.mean(B["f"][kept])), float(np.mean(bfl[kept]))
                M_in = fit_model(B, m0, floor)
                M_pro = fit_model(R, np.isin(R["kind"], ALL_SETS) & np.isin(R["lay"], R["keep"]), floor) if R else None
                for a in ALPHAS:
                    eta = cfar_threshold(B["N"], a)
                    hw, ex = th > eta, t > eta
                    rows.append(dict(session=B["sess"], backend=B["backend"], N=B["N"], shots=B["shots"], screen=screen,
                                     floor=floor, alpha=a, chains=len(kept), n_null=int(m0.sum()), fa_hw=int(hw.sum()),
                                     fa_exact=int(ex.sum()), hw_only=int((hw & ~ex).sum()), exact_only=int((~hw & ex).sum()),
                                     design=a * int(m0.sum()),
                                     pred_in_sample=predicted_count(M_in, t, eta, B["shots"], fbar, bbar),
                                     pred_prospective=(predicted_count(M_pro, t, eta, B["shots"], fbar, bbar) if M_pro else np.nan),
                                     reference=R["sess"] if R else "", f_mean=fbar,
                                     floor_ratio=float(np.nanmedian(B["b_meas"][kept] / ((1 - B["f"][kept]) / B["N"])))))

if not rows:
    sys.exit(f"no null-only sessions in {PFA}")
D = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
D.to_csv(OUT / "pfa_false_alarms.csv", index=False)

summary = {}
_groups = [(f"{sc}|{fl}|{a:g}", g) for (sc, fl, a), g in D.groupby(["screen", "floor", "alpha"])]
_groups += [(f"N{N}|{sc}|{fl}|{a:g}", g) for (N, sc, fl, a), g in D.groupby(["N", "screen", "floor", "alpha"])]
for key, g in _groups:
    h, e = int(g.hw_only.sum()), int(g.exact_only.sum())
    summary[key] = dict(
        sessions=int(g.session.nunique()), n_null=int(g.n_null.sum()), fa_hw=int(g.fa_hw.sum()), fa_exact=int(g.fa_exact.sum()),
        design=float(g.design.sum()), pred_in_sample=float(g.pred_in_sample.sum()),
        pred_prospective=float(g.pred_prospective.sum()), hw_only=h, exact_only=e, p=mcnemar(h, e))
json.dump(summary, open(OUT / "pfa_summary.json", "w"), indent=1)
# the exact detector is tested against its design rate: Kolmogorov-Smirnov test of the null statistic per session, and the
# binomial upper tail of the exact false-alarm count on the screened trials (pooled, and per N)
_ex = {"sessions": ks}
for key in [k for k in summary if k.endswith(("main|measured|0.1", "main|measured|0.01", "main|measured|0.001"))]:
    v = summary[key]; a = float(key.split("|")[-1])
    _ex[key] = dict(n=v["n_null"], exact=v["fa_exact"], design=v["design"],
                    p_upper=float(binom.sf(v["fa_exact"] - 1, v["n_null"], a)), p_lower=float(binom.cdf(v["fa_exact"], v["n_null"], a)))
json.dump(_ex, open(OUT / "pfa_exact_check.json", "w"), indent=1)
print("exact detector vs Beta(1, N-1): KS p per session", {k[-6:]: round(v["ks_p"], 2) for k, v in ks.items()})
for k, v in _ex.items():
    if k != "sessions":
        print(f"  {k:24s} exact {v['exact']:5d} of {v['n']:6d}, design {v['design']:7.1f}: P(X >= k) = {v['p_upper']:.3g}, P(X <= k) = {v['p_lower']:.3g}")

pd.set_option("display.width", 220)
print("\n=== false alarms on null-only sessions, pooled ===")
for k, v in summary.items():
    print(f"{k:24s} nulls {v['n_null']:6d}  hardware {v['fa_hw']:4d}  exact {v['fa_exact']:4d}  design {v['design']:7.1f}  "
          f"model {v['pred_prospective']:7.1f} (prospective) {v['pred_in_sample']:7.1f} (in sample)  |  "
          f"hardware-only {v['hw_only']} vs exact-only {v['exact_only']}, McNemar p = {v['p']:.2g}")
print(f"\nwrote {OUT / 'pfa_false_alarms.csv'} and {OUT / 'pfa_summary.json'}")
