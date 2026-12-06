"""Decomposition of the low false-alarm rates predicted by the residual model.

The Gaussian residual model of e = T_hat - T, with mean m0 + m1 (T - 1/N) and variance shot(T) + v0 + v1 (T - 1/N)^2, is
refitted batch by batch (as in residual_model.py) and integrated against the exact Beta(1, N-1) null. Besides the fitted
model, two counterfactuals are evaluated:

  m0 = 0  any constant bias of T_hat is removed, including the bias left by a mis-assumed noise floor b
          (T_hat = (P0 - b)/f, so that an error in b shifts e by a constant);
  v1 = 0  the growth of the residual variance with T (circuit-to-circuit fidelity dispersion) is removed.

The fitted ratios are checked against results/residual_model/residual_model.csv. Results are written to
results/residual_model/residual_decomposition.csv.
"""
import json, pathlib, sys
import numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from qmf_lib import fidelity_from_cal, nmf

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES = ROOT / "results"; OUT = RES / "residual_model"
SHOTS = 4000
ALPHAS = (1e-4, 1e-6)


def keep_rule(f):
    v = np.array(list(f.values())); return [l for l in f if f[l] >= 0.5 * np.percentile(v, 75)]


rows = []
for sd in sorted((RES / "campaign").glob("2026*")):
    info = json.load(open(sd / "session.json"))
    camp = 2 if info.get("template") == "2d" else 1
    for b in info["batches"]:
        d = np.load(sd / f"{b['name']}_data.npz", allow_pickle=True)
        meta = [tuple(m) for m in d["meta"]]; P = np.asarray(d["P_raw"], float); N = int(b["N"]); L = len(b["layouts"])
        s = d["s"]
        f = {l: fidelity_from_cal([p for p, m in zip(P, meta) if m[0] == "CAL" and m[2] == l], N) for l in range(L)}
        f0 = {l: [p for p, m in zip(P, meta) if m[0] == "CAL0" and m[2] == l] for l in range(L)}
        keep = keep_rule(f)
        T = np.full(len(meta), np.nan)
        for j, m in enumerate(meta):
            if m[0] in ("H0", "H1@4dB", "H1@8dB"):
                T[j] = nmf(d[f"R_{m[0]}"][m[1]:m[1] + 1], s)[0]
        lay = np.array([m[2] for m in meta]); isdata = ~np.isnan(T)
        for floor_kind in (("assumed", "measured") if f0[keep[0]] else ("assumed",)):
            bfl = {l: (np.mean(f0[l]) if floor_kind == "measured" else (1 - f[l]) / N) for l in keep}
            sel = isdata & np.isin(lay, keep)
            fl = np.array([f[l] for l in lay[sel]]); bl = np.array([bfl[l] for l in lay[sel]])
            That = (P[sel] - bl) / fl; Tt = T[sel]; e = That - Tt; x = Tt - 1 / N
            A = np.c_[np.ones_like(x), x]; mcoef, *_ = np.linalg.lstsq(A, e, rcond=None)
            r2 = (e - A @ mcoef) ** 2
            p_pred = np.clip(fl * Tt + bl, 1e-6, 1 - 1e-6); shot = p_pred * (1 - p_pred) / SHOTS / fl ** 2
            vcoef, *_ = np.linalg.lstsq(np.c_[np.ones_like(x), x ** 2], r2 - shot, rcond=None)
            vcoef = np.maximum(vcoef, 0.0)
            fbar = float(np.mean([f[l] for l in keep])); bbar = float(np.mean([bfl[l] for l in keep]))
            tg = np.linspace(0, 1, 200_001); pdf = (N - 1) * (1 - tg) ** (N - 2)
            pp = np.clip(fbar * tg + bbar, 1e-6, 1 - 1e-6); vshot = pp * (1 - pp) / SHOTS / fbar ** 2

            def ratio(a, m0, m1, v0, v1):
                eta = 1 - a ** (1 / (N - 1))
                mu = m0 + m1 * (tg - 1 / N); sd_ = np.sqrt(vshot + v0 + v1 * (tg - 1 / N) ** 2)
                return float(np.trapezoid(norm.sf((eta - tg - mu) / sd_) * pdf, tg) / a)

            row = dict(session=sd.name, backend=info["backend"], campaign=camp, N=N, loading=info.get("loading", "exact"),
                       floor=floor_kind, m0=mcoef[0], m1=mcoef[1], v0=vcoef[0], v1=vcoef[1])
            for a in ALPHAS:
                row[f"ratio_{a:.0e}"] = ratio(a, mcoef[0], mcoef[1], vcoef[0], vcoef[1])
                row[f"ratio_{a:.0e}_m0zero"] = ratio(a, 0.0, mcoef[1], vcoef[0], vcoef[1])
                row[f"ratio_{a:.0e}_v1zero"] = ratio(a, mcoef[0], mcoef[1], vcoef[0], 0.0)
            rows.append(row)

D = pd.DataFrame(rows)
# the fitted ratios must reproduce the residual model of residual_model.py
ref = pd.read_csv(OUT / "residual_model.csv")
chk = D.merge(ref, on=["session", "N", "loading", "floor"], suffixes=("", "_ref"))
assert len(chk) == len(ref) == len(D), (len(chk), len(ref), len(D))
for c in ("ratio_1e-04", "ratio_1e-06", "m0", "m1", "v0", "v1"):
    err = float(np.max(np.abs(chk[c] - chk[f"{c}_ref"]) / np.maximum(np.abs(chk[f"{c}_ref"]), 1e-12)))
    assert err < 1e-9, (c, err)
D.to_csv(OUT / "residual_decomposition.csv", index=False)

c2 = D[(D.campaign == 2) & (D.floor == "assumed")]; c1 = D[D.campaign == 1]
print(f"checked against residual_model.csv: {len(D)} rows")
for name, g in (("campaign 2, assumed floor", c2), ("campaign 1", c1)):
    print(f"{name}: 1e-6 ratio fitted {g['ratio_1e-06'].min():.2f}-{g['ratio_1e-06'].max():.2f}, "
          f"m0=0 {g['ratio_1e-06_m0zero'].min():.2f}-{g['ratio_1e-06_m0zero'].max():.2f}, "
          f"v1=0 {g['ratio_1e-06_v1zero'].min():.2f}-{g['ratio_1e-06_v1zero'].max():.2f}")
