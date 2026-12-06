"""Extrapolation of the Campaign-2 hardware false-alarm behaviour to low design P_FA.

For each Campaign-2 batch, the residual e = T_hat - T is measured on the screened null trials (T_hat: affine-corrected
hardware statistic with the calibrated f and the floor b, measured by the zero-overlap circuits where present and otherwise
taken as (1 - f)/N; T: exact NMF). Under the assumption e ~ N(mu, sd), independent of T, the false-alarm rate of a threshold
designed for alpha is E_T[ Q((eta_alpha - T - mu)/sd) ] with T ~ Beta(1, N-1). The Gaussian tails are an assumption that
cannot be tested below about 1e-2 with 40-100 null trials per batch.

In addition, inverse-variance pooled estimates (standard errors from the reported 95% intervals) are computed for the
N <= 16 losses of each campaign and for the exact-minus-rank-one loss difference of the five N = 32 pairs.

Results are written to results/low_pfa.csv and results/pooled.json.
"""
import json, glob, pathlib, sys
import numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from qmf_lib import fidelity_from_cal, nmf, cfar_threshold

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES = ROOT / "results"

# ---- residual statistics per Campaign-2 batch
rows = []
for sd in sorted((RES / "campaign").glob("2026*")):
    info = json.load(open(sd / "session.json"))
    if info.get("template") != "2d":
        continue
    for b in info["batches"]:
        d = np.load(sd / f"{b['name']}_data.npz", allow_pickle=True)
        meta = [tuple(m) for m in d["meta"]]; P = d["P_raw"]; N = int(b["N"]); L = len(b["layouts"])
        f = {l: fidelity_from_cal([p for p, m in zip(P, meta) if m[0] == "CAL" and m[2] == l], N) for l in range(L)}
        f0 = {l: [p for p, m in zip(P, meta) if m[0] == "CAL0" and m[2] == l] for l in range(L)}
        keep = [l for l in range(L) if f[l] >= 0.5 * np.percentile(list(f.values()), 75)]
        e = []
        for j, m in enumerate(meta):
            if m[0] != "H0" or m[2] not in keep:
                continue
            l = m[2]; b0 = np.mean(f0[l]) if f0[l] else (1 - f[l]) / N
            e.append((P[j] - b0) / f[l] - nmf(d["R_H0"][m[1]:m[1] + 1], d["s"])[0])
        e = np.array(e)
        rows.append(dict(session=sd.name, N=N, loading=info.get("loading", "exact"), mu=e.mean(), sd=e.std(ddof=1),
                         n=len(e), floor_cal=bool(f0[keep[0]])))
R = pd.DataFrame(rows)

out = []
tg = np.linspace(0.0, 1.0, 400_001)                 # exact quadrature over the Beta(1, N-1) null density
for N in sorted(R.N.unique()):
    pdf = (N - 1) * (1 - tg) ** (N - 2)
    for a in (1e-2, 1e-4, 1e-6):
        eta = 1 - a ** (1 / (N - 1))
        for _, r in R[R.N == N].iterrows():
            pfa = np.trapezoid(norm.sf((eta - tg - r.mu) / r.sd) * pdf, tg)
            out.append(dict(session=r.session, N=N, floor_cal=r.floor_cal, mu=r.mu, sd=r.sd, design=a, ratio=float(pfa / a)))
LP = pd.DataFrame(out); LP.to_csv(RES / "low_pfa.csv", index=False)

# ---- pooled estimates
S = pd.read_csv(RES / "campaign_summary.csv")
S = S[(S.readout == "raw") & (S.selection == "screened")].copy()
lo = np.fmin(S.loss_lo_8, S.loss_clo_8.fillna(np.inf)); hi = np.fmax(S.loss_hi_8, S.loss_chi_8.fillna(-np.inf))
S["se"] = (hi - lo) / 3.92


def pool(x, se):
    w = 1 / np.asarray(se) ** 2; m = float((w * np.asarray(x)).sum() / w.sum()); s = float(w.sum() ** -0.5)
    return m, m - 1.96 * s, m + 1.96 * s


pooled = {}
for tag, sel in (("c1", S.template != "2d"), ("c2", S.template == "2d")):
    g = S[sel & (S.N <= 16)]
    pooled[f"{tag}_small"] = pool(g.loss_db_8, g.se) + (len(g),)
ix = S.set_index("session"); diffs, ses, df = [], [], []
for (bk, day), g in S[S.N == 32].assign(day=S.session.str[:8]).groupby(["backend", "day"]):
    pass
# exact / rank-one pairs: same backend, sessions within 2 h of each other
n32 = S[S.N == 32].sort_values("session")
for _, r in n32[n32.loading == "rank1"].iterrows():
    cand = n32[(n32.loading == "exact") & (n32.backend == r.backend)]
    t = pd.to_datetime(r.session[:13], format="%Y%m%d-%H%M")
    dt = (pd.to_datetime(cand.session.str[:13], format="%Y%m%d-%H%M") - t).abs()
    e = cand.loc[dt.idxmin()]
    if dt.min() <= pd.Timedelta(hours=2):
        diffs.append(e.loss_db_8 - r.loss_db_8); ses.append(np.hypot(e.se, r.se))
        df.append(dict(backend=r.backend, exact=e.session, rank1=r.session, gain=e.loss_db_8 - r.loss_db_8,
                       f_exact=e.f_mean, f_rank1=r.f_mean))
pooled["rank1_gain"] = pool(diffs, ses) + (len(diffs),)
pooled["rank1_pairs"] = df
pooled["rank1_f_higher"] = int(sum(d["f_rank1"] > d["f_exact"] for d in df))
heron = [i for i, d in enumerate(df) if d["backend"] != "ibm_rensselaer"]
pooled["rank1_gain_heron"] = pool([diffs[i] for i in heron], [ses[i] for i in heron]) + (len(heron),)
for N in sorted(R.N.unique()):
    for a in (1e-4, 1e-6):
        g = LP[(LP.N == N) & (LP.design == a)]
        pooled[f"lowpfa_N{N}_{a:.0e}"] = (float(g.ratio.min()), float(g.ratio.median()), float(g.ratio.max()))
pooled["mu_floorcal"] = [float(x) for x in R[R.floor_cal].mu]
pooled["mu_nofloor"] = (float(R[~R.floor_cal].mu.min()), float(R[~R.floor_cal].mu.max()))
json.dump(pooled, open(RES / "pooled.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in pooled.items() if k != "rank1_pairs"}, indent=1, default=float))
