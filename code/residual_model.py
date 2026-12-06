"""Calibration accuracy, residual model, pooling and shot budgets of the hardware campaigns.

1. Calibration and data circuits: for every screened chain, the measured P0 of its data circuits (H0, H1@4dB, H1@8dB) is
   regressed on the exact NMF statistic T. The slope is the fidelity experienced by the data circuits; it is compared with
   the fidelity f calibrated on the r = s circuits.
2. A residual model that depends on T: with T_hat = (P0 - b)/f (b = measured floor where available, otherwise (1 - f)/N),
   e = T_hat - T is modelled as Gaussian with mean m0 + m1 (T - 1/N) and variance shot(T) + v0 + v1 (T - 1/N)^2 and fitted
   on all data circuits of a batch. The model is integrated against the exact Beta(1, N-1) null to obtain the false-alarm
   rate of a threshold designed for 1e-4 and 1e-6, and against simulated H1 statistics at 8 dB to obtain P_D at
   P_FA = 1e-4 (hardware model and exact detector). Gaussian tails remain an assumption.
3. The assumed and the measured floor are compared within the same batch.
4. Per-batch summaries for screening, pooling and rank-one loading: unweighted and DerSimonian-Laird random-effects means,
   the Clopper-Pearson interval of the screening failure rate, and rank-one pairs at 8 and 4 dB.
5. The sequential test is compared with the shot rule S_min = 21 (N+1)/f^2.

Results are written to results/residual_model/*.csv and results/residual_model/summary.json.
"""
import json, pathlib, sys
import numpy as np, pandas as pd
from scipy.stats import norm, beta as beta_dist
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from qmf_lib import fidelity_from_cal, nmf, cfar_threshold, draw_returns

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES = ROOT / "results"; OUT = RES / "residual_model"; OUT.mkdir(exist_ok=True)
SHOTS = 4000
SUM = pd.read_csv(RES / "campaign_summary.csv")
SUMS = SUM[(SUM.readout == "raw") & (SUM.selection == "screened")].copy()


def keep_rule(f):
    v = np.array(list(f.values())); return [l for l in f if f[l] >= 0.5 * np.percentile(v, 75)]


chains, batches = [], []
rng = np.random.default_rng(7)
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
        # ---- 1. per-chain slope and calibrated f
        for l in range(L):
            sel = isdata & (lay == l)
            if sel.sum() < 5:
                continue
            X = np.c_[np.ones(sel.sum()), T[sel]]; y = P[sel]
            coef, *_ = np.linalg.lstsq(X, y, rcond=None); res = y - X @ coef
            cov = np.linalg.inv(X.T @ X) * res.var(ddof=2)
            se = np.sqrt(cov[1, 1])
            chains.append(dict(session=sd.name, backend=info["backend"], campaign=camp, N=N,
                               loading=info.get("loading", "exact"), layout=l, qubits=str(b["layouts"][l]),
                               kept=l in keep, f_cal=f[l], slope=coef[1], slope_lo=coef[1] - 1.96 * se,
                               slope_hi=coef[1] + 1.96 * se, n_data=int(sel.sum())))
        # ---- 2./3. residual model on the screened chains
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

            def mu(t): return mcoef[0] + mcoef[1] * (t - 1 / N)

            def sd_(t):
                pp = np.clip(fbar * t + bbar, 1e-6, 1 - 1e-6)
                return np.sqrt(pp * (1 - pp) / SHOTS / fbar ** 2 + vcoef[0] + vcoef[1] * (t - 1 / N) ** 2)
            tg = np.linspace(0, 1, 200_001); pdf = (N - 1) * (1 - tg) ** (N - 2)
            row = dict(session=sd.name, backend=info["backend"], campaign=camp, N=N, loading=info.get("loading", "exact"),
                       floor=floor_kind, m0=mcoef[0], m1=mcoef[1], v0=vcoef[0], v1=vcoef[1], n_circ=int(sel.sum()),
                       mean_e_null=float(e[d_null].mean()) if (d_null := np.array([meta[j][0] == "H0" for j in np.flatnonzero(sel)])).any() else np.nan)
            for a in (1e-1, 1e-4, 1e-6):
                eta = 1 - a ** (1 / (N - 1))
                row[f"ratio_{a:.0e}"] = float(np.trapezoid(norm.sf((eta - tg - mu(tg)) / sd_(tg)) * pdf, tg) / a)
            # P_D at P_FA = 1e-4, 8 dB: exact detector and hardware residual model
            eta4 = 1 - 1e-4 ** (1 / (N - 1))
            R1 = draw_returns(s, 20000, 8.0, True, rng); T1 = nmf(R1, s)
            row["pd_exact_1e-4"] = float((T1 > eta4).mean())
            row["pd_hw_1e-4"] = float(np.mean(norm.sf((eta4 - T1 - mu(T1)) / sd_(T1))))
            # hardware threshold reset to hold P_FA = 1e-4 under the model
            lo, hi = 0.0, 1.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                pf = np.trapezoid(norm.sf((mid - tg - mu(tg)) / sd_(tg)) * pdf, tg)
                lo, hi = (mid, hi) if pf > 1e-4 else (lo, mid)
            row["pd_hw_1e-4_reset"] = float(np.mean(norm.sf((hi - T1 - mu(T1)) / sd_(T1))))
            # observed false alarms at design 0.1 on the null trials (same batch, this floor)
            eta1 = cfar_threshold(N, 0.1); null = np.array([meta[j][0] == "H0" for j in np.flatnonzero(sel)])
            row["fa_hw_0.1"] = int((That[null] > eta1).sum()); row["fa_exact_0.1"] = int((Tt[null] > eta1).sum())
            row["n_null"] = int(null.sum())
            batches.append(row)

C = pd.DataFrame(chains); B = pd.DataFrame(batches)
C["ratio"] = C.slope / C.f_cal
C.to_csv(OUT / "chain_slopes.csv", index=False); B.to_csv(OUT / "residual_model.csv", index=False)
K = C[C.kept]
summ = {}
grp = K.groupby(["campaign", "N"]).ratio.median()
summ["slope_ratio_median"] = {f"c{c}_N{n}": float(v) for (c, n), v in grp.items()}
summ["n_kept_chains"] = int(len(K))
summ["slope_ci_below_f"] = int((K.slope_hi < K.f_cal).sum()); summ["slope_ci_above_f"] = int((K.slope_lo > K.f_cal).sum())
summ["off_by_20pct"] = int((np.abs(K.ratio - 1) > 0.2).sum())
summ["ratio_N32_median"] = float(K[K.N == 32].ratio.median())
summ["ratio_rank1_range"] = [float(K[K.loading == "rank1"].groupby("session").ratio.median().min()),
                             float(K[K.loading == "rank1"].groupby("session").ratio.median().max())]
bad = K[(K.backend == "ibm_marrakesh") & (K.session.str.startswith("20261115")) & (K.N == 16)].sort_values("f_cal").iloc[0]
summ["marrakesh_bad_chain"] = dict(qubits=bad.qubits, f_cal=float(bad.f_cal), slope=float(bad.slope), n=int(bad.n_data))
oth = K[(K.session == bad.session) & (K.N == 16) & (K.layout != bad.layout)].ratio
summ["marrakesh_other_ratio"] = [float(oth.min()), float(oth.max())]

# ---- low-P_FA and P_D
B2 = B[B.campaign == 2]
for fk in ("assumed", "measured"):
    g = B2[B2.floor == fk]
    if len(g):
        summ[f"ratio_1e-4_{fk}"] = [float(g["ratio_1e-04"].min()), float(g["ratio_1e-04"].max())]
        summ[f"ratio_1e-6_{fk}"] = [float(g["ratio_1e-06"].min()), float(g["ratio_1e-06"].max())]
same = B2[B2.session.isin(B2[B2.floor == "measured"].session)]
summ["same_batch_floor"] = same[["session", "floor", "mean_e_null", "fa_hw_0.1", "fa_exact_0.1", "n_null", "ratio_1e-06"]].to_dict("records")
summ["floor_null_trials"] = int(same[same.floor == "measured"].n_null.sum())
ga = B2[B2.floor == "assumed"]
summ["pd_1e-4"] = dict(exact=[float(ga["pd_exact_1e-4"].min()), float(ga["pd_exact_1e-4"].max())],
                       hw=[float(ga["pd_hw_1e-4"].min()), float(ga["pd_hw_1e-4"].max())],
                       hw_reset=[float(ga["pd_hw_1e-4_reset"].min()), float(ga["pd_hw_1e-4_reset"].max())],
                       median_drop=float((ga["pd_exact_1e-4"] - ga["pd_hw_1e-4_reset"]).median()))
summ["m1_range"] = [float(ga.m1.min()), float(ga.m1.max())]

# ---- pooling
S = SUMS.copy()
lo = np.fmin(S.loss_lo_8, S.loss_clo_8.fillna(np.inf)); hi = np.fmax(S.loss_hi_8, S.loss_chi_8.fillna(-np.inf))
S["se"] = (hi - lo) / 3.92


def dersimonian(x, se):
    x = np.asarray(x, float); w = 1 / np.asarray(se) ** 2; m = (w * x).sum() / w.sum()
    q = (w * (x - m) ** 2).sum(); tau2 = max(0.0, (q - (len(x) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (np.asarray(se) ** 2 + tau2); mr = (ws * x).sum() / ws.sum(); s_ = ws.sum() ** -0.5
    return float(mr), float(mr - 1.96 * s_), float(mr + 1.96 * s_)


for tag, sel in (("c1", S.template != "2d"), ("c2", S.template == "2d")):
    g = S[sel & (S.N <= 16)]
    summ[f"{tag}_small"] = dict(n=int(len(g)), lo=float(g.loss_db_8.min()), hi=float(g.loss_db_8.max()),
                                mean=float(g.loss_db_8.mean()), sem=float(g.loss_db_8.std(ddof=1) / np.sqrt(len(g))),
                                random_effects=dersimonian(g.loss_db_8, g.se),
                                n_ci_excl_zero=int(((g.loss_lo_8 > 0)).sum()))
k, n = 1, int(len(S[(S.template == "2d") & (S.N <= 16)]))
summ["screen_fail_cp"] = [float(beta_dist.ppf(0.025, k, n - k + 1)), float(beta_dist.ppf(0.975, k + 1, n - k))]

# ---- rank-one pairs at 8 and 4 dB
n32 = S[S.N == 32].sort_values("session"); pairs = []
for _, r in n32[n32.loading == "rank1"].iterrows():
    cand = n32[(n32.loading == "exact") & (n32.backend == r.backend)]
    t = pd.to_datetime(r.session[:13], format="%Y%m%d-%H%M")
    dt = (pd.to_datetime(cand.session.str[:13], format="%Y%m%d-%H%M") - t).abs()
    e = cand.loc[dt.idxmin()]
    if dt.min() <= pd.Timedelta(hours=2):
        se_ = K[K.session == e.session].slope.mean(); sr_ = K[K.session == r.session].slope.mean()
        pairs.append(dict(backend=r.backend, day=r.session[4:8], gain8=float(e.loss_db_8 - r.loss_db_8),
                          gain4=float(e.loss_db_4 - r.loss_db_4), f_exact=float(e.f_mean), f_rank1=float(r.f_mean),
                          slope_exact=float(se_), slope_rank1=float(sr_),
                          same_data=bool(e.seed == r.seed) if "seed" in S else None))
P_ = pd.DataFrame(pairs); P_.to_csv(OUT / "rank1_pairs.csv", index=False)
summ["rank1"] = dict(n=int(len(P_)), f_higher=int((P_.f_rank1 > P_.f_exact).sum()),
                     slope_higher=int((P_.slope_rank1 > P_.slope_exact).sum()),
                     mean_gain8=float(P_.gain8.mean()), mean_gain4=float(P_.gain4.mean()),
                     gains8=[round(x, 2) for x in P_.gain8], gains4=[round(x, 2) for x in P_.gain4])

# ---- SPRT and S_min
SP = pd.read_csv(RES / "campaign_sprt.csv")
SP = SP.merge(S[["session", "N", "loading", "f_mean"]], on=["session", "N", "loading"], how="left")
SP["s_min"] = 21.2 * (SP.N + 1) / SP.f_mean ** 2; SP["sprt_mean"] = 0.5 * (SP.shots_h0 + SP.shots_h1)
SP["ratio"] = SP.s_min / SP.sprt_mean
c1 = SP[~SP.session.isin(S[S.template == "2d"].session)]
summ["sprt"] = dict(small=dict(median=float(c1[c1.N <= 16].ratio.median()), lo=float(c1[c1.N <= 16].ratio.min()),
                               hi=float(c1[c1.N <= 16].ratio.max())),
                    n32=dict(median=float(c1[c1.N == 32].ratio.median()), lo=float(c1[c1.N == 32].ratio.min()),
                             hi=float(c1[c1.N == 32].ratio.max())),
                    smin_small=[float(c1[c1.N <= 16].s_min.min()), float(c1[c1.N <= 16].s_min.max())],
                    sprt_small=[float(c1[c1.N <= 16].sprt_mean.min()), float(c1[c1.N <= 16].sprt_mean.max())])
c2_ = SP[SP.session.isin(S[S.template == "2d"].session)]          # Campaign 2 (two-dimensional template)
if len(c2_):
    summ["sprt_c2"] = dict(small=dict(median=float(c2_[c2_.N <= 16].ratio.median()), lo=float(c2_[c2_.N <= 16].ratio.min()),
                                      hi=float(c2_[c2_.N <= 16].ratio.max())),
                           n32=dict(median=float(c2_[c2_.N == 32].ratio.median())),
                           smin_small=[float(c2_[c2_.N <= 16].s_min.min()), float(c2_[c2_.N <= 16].s_min.max())])
json.dump(summ, open(OUT / "summary.json", "w"), indent=1, default=float)
print(json.dumps(summ, indent=1, default=float))
