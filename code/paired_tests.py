"""Paired false-alarm tests, the 1e-2 anchor of the residual model, the extended loss law and the routing check.

1. Paired false-alarm test. On the screened null trials of every batch, the hardware decision T_hat > eta
   (T_hat = (P0 - b)/f with per-chain f; b = (1 - f)/N, or the floor measured by the zero-overlap circuits in batches that
   contain them) is paired with the exact-NMF decision on the same trial, at design P_FA = 0.1 and 0.01. The discordant
   pairs give an exact McNemar test per campaign: Campaign 1, Campaign 2, Campaign 2 without the batch that contained the
   signal-blind chain, and the randomized-order control runs (results/control, both floors).
2. 1e-2 anchor. Hardware false alarms at design 0.01 are compared with the count predicted for the same null trials by the
   residual model: Gaussian e = T_hat - T with mean m0 + m1 (T - 1/N) and variance shot + v0 + v1 (T - 1/N)^2, fitted per
   batch on all of its data circuits (as in residual_model.py).
3. Extended loss law. The 8-dB loss predicted by the residual model (parametric resampling of the batch's own exact
   statistics, 300 replicates) is compared with the loss law fed with rho^2:
     in sample:        the model is fitted on the same batch;
     day to day:       the model (and rho^2 for the loss law) is fitted on day d and applied on day d+1 to the same chains
                       (Campaign 1: ibm_fez and ibm_rensselaer, 8 -> 9 -> 10 Nov.; Campaign 2: ibm_marrakesh and
                       ibm_rensselaer, 15 -> 16 Nov.), with the calibrated fidelity of day d+1 in the shot term;
     calibration only: (control runs) the model is fitted on the identity, zero-overlap and known-T circuits alone.
   Because the AUC is rank based, the mean m0 + m1 (T - 1/N) cannot change the loss; the growth v1 of the variance with T is
   the term that is not contained in the loss law.
4. The Campaign-1 loss on ibm_rensselaer, where 43% of the circuits ran partly off their chains, is compared with that on
   the other processors.

Results are written to results/paired_tests/false_alarms.csv, loss_law.csv and summary.json.
"""
import json, pathlib, sys
import numpy as np, pandas as pd
from scipy.stats import norm, binomtest, pearsonr

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qmf_lib import template, draw_returns, nmf, auc, snr_equivalent, fidelity_from_cal, rho2_h0, predicted_loss_db, cfar_threshold  # noqa: E402

ROOT = HERE.parent
RES = ROOT / "results"; OUT = RES / "paired_tests"; OUT.mkdir(exist_ok=True)
SETS = ("H0", "H1@4dB", "H1@8dB")
GRID = np.arange(-6, 16.01, 0.25)
N_SIM = 300
_rng_curve = np.random.default_rng(7); _curves = {}


def auc_curve(N, n=20000):
    """The exact NMF AUC is tabulated against SNR, in the order N = 8, 16, 32 from one generator (as in hw_analysis.py)."""
    if N not in _curves:
        s = template(np.linspace(8e9, 12e9, N))
        t0 = nmf(draw_returns(s, n, 0, False, _rng_curve), s)
        _curves[N] = np.array([auc(t0, nmf(draw_returns(s, n, x, True, _rng_curve), s)) for x in GRID])
    return _curves[N]


for _N in (8, 16, 32):
    auc_curve(_N)


def loss_db(tq0, tq1, tc0, tc1, N):
    c = auc_curve(N)
    return float(snr_equivalent(auc(tc0, tc1), c, GRID) - snr_equivalent(auc(tq0, tq1), c, GRID))


def load(sd, b):
    """One batch is loaded: raw P0, circuit kinds, chains, ideal P0 (T), per-chain f and measured floor, screened chains."""
    info = json.load(open(sd / "session.json"))
    d = np.load(sd / f"{b['name']}_data.npz", allow_pickle=True)
    meta = [tuple(m) for m in d["meta"]]
    kind = np.array([m[0] for m in meta]); idx = np.array([int(m[1]) for m in meta]); lay = np.array([int(m[2]) for m in meta])
    N, L, P = int(b["N"]), len(b["layouts"]), np.asarray(d["P_raw"], float)
    T = np.full(len(meta), np.nan)
    for k in SETS:
        m = kind == k
        T[m] = nmf(d[f"R_{k}"][idx[m]], d["s"])
    T[kind == "CAL"] = 1.0; T[kind == "CAL0"] = 0.0
    grid, nt = list(info.get("cal_grid") or []), int(info.get("n_calt") or 0)
    if grid and nt:
        m = kind == "CALT"; T[m] = np.asarray(grid)[idx[m] // nt]
    f = np.array([fidelity_from_cal(P[(kind == "CAL") & (lay == l)], N) for l in range(L)])
    bm = np.array([P[(kind == "CAL0") & (lay == l)].mean() if ((kind == "CAL0") & (lay == l)).any() else np.nan for l in range(L)])
    keep = np.array([l for l in range(L) if f[l] >= 0.5 * np.percentile(f, 75)])
    return dict(info=info, sess=sd.name, N=N, L=L, P=P, kind=kind, lay=lay, T=T, f=f, b_meas=bm, keep=keep,
                shots=int(info["shots"]), loading=info.get("loading", "exact"), layouts=b["layouts"],
                has_floor=bool(np.isfinite(bm).any()))


def floors(B, which):
    return B["b_meas"] if which == "measured" else (1 - B["f"]) / B["N"]


def fit_model(B, mask, floor="assumed"):
    """The residual model is fitted on the circuits in mask (as in residual_model.py): mean m0 + m1 x, variance shot + v0 + v1 x^2."""
    N, f, bfl = B["N"], B["f"], floors(B, floor)
    lay, T, P = B["lay"][mask], B["T"][mask], B["P"][mask]
    fl, bl = f[lay], bfl[lay]
    e = (P - bl) / fl - T; x = T - 1 / N
    A = np.c_[np.ones_like(x), x]; mc, *_ = np.linalg.lstsq(A, e, rcond=None)
    r2 = (e - A @ mc) ** 2
    pp = np.clip(fl * T + bl, 1e-6, 1 - 1e-6)
    vc, *_ = np.linalg.lstsq(np.c_[np.ones_like(x), x ** 2], r2 - pp * (1 - pp) / B["shots"] / fl ** 2, rcond=None)
    vc = np.maximum(vc, 0.0)
    k = B["keep"]
    return dict(m0=mc[0], m1=mc[1], v0=vc[0], v1=vc[1], fbar=float(np.mean(f[k])), bbar=float(np.mean(bfl[k])), N=N)


def mu_sd(M, t, shots, fbar=None, bbar=None):
    fbar = M["fbar"] if fbar is None else fbar; bbar = M["bbar"] if bbar is None else bbar
    pp = np.clip(fbar * t + bbar, 1e-6, 1 - 1e-6)
    x = t - 1 / M["N"]
    return M["m0"] + M["m1"] * x, np.sqrt(pp * (1 - pp) / shots / fbar ** 2 + M["v0"] + M["v1"] * x ** 2)


def predict_loss(M, t0, t1, shots, fbar=None, bbar=None, seed=0):
    """The expected 8-dB loss under the residual model is computed on these exact statistics (parametric resampling)."""
    rng = np.random.default_rng(seed)
    m0_, s0 = mu_sd(M, t0, shots, fbar, bbar); m1_, s1 = mu_sd(M, t1, shots, fbar, bbar)
    out = [loss_db(t0 + m0_ + s0 * rng.standard_normal(len(t0)), t1 + m1_ + s1 * rng.standard_normal(len(t1)), t0, t1, M["N"])
           for _ in range(N_SIM)]
    return float(np.mean(out))


def data_split(B, floor="assumed"):
    """The affine-corrected and exact statistics of the screened data circuits are returned."""
    k = np.isin(B["lay"], B["keep"])
    bfl = floors(B, floor)
    That = (B["P"] - bfl[B["lay"]]) / B["f"][B["lay"]]
    return {s: (That[(B["kind"] == s) & k], B["T"][(B["kind"] == s) & k]) for s in SETS}


def campaign_of(sd):
    if sd.parent.name == "control":
        return "control"
    return "C2" if json.load(open(sd / "session.json")).get("template") == "2d" else "C1"


batches = []
for base in (RES / "campaign", RES / "control"):
    for sd in sorted(base.glob("2026*")):
        for b in json.load(open(sd / "session.json"))["batches"]:
            if set(b.get("sets", SETS)) != set(SETS):          # null-only runs (hw_campaign.py --sets H0) are not batches here
                continue
            if (sd / f"{b['name']}_data.npz").exists():
                B = load(sd, b); B["campaign"] = campaign_of(sd); batches.append(B)
BAD = ("20261115-2230_ibm_marrakesh_c2day1", 16)                 # the batch that contained the signal-blind chain

# ---------------------------------------------------------------- 1 + 2: paired false alarms and the 1e-2 anchor
fa_rows = []
for B in batches:
    rules = ["campaign"] if B["campaign"] != "control" else ["assumed", "measured"]
    for rule in rules:
        floor = ("measured" if B["has_floor"] else "assumed") if rule == "campaign" else rule
        S = data_split(B, floor)
        th0, t0 = S["H0"]
        M = fit_model(B, np.isin(B["kind"], SETS) & np.isin(B["lay"], B["keep"]), floor)
        mu0, sd0 = mu_sd(M, t0, B["shots"])
        for a in (0.1, 0.01, 0.001):
            eta = cfar_threshold(B["N"], a)
            hw, ex = th0 > eta, t0 > eta
            fa_rows.append(dict(campaign=B["campaign"], session=B["sess"], backend=B["info"]["backend"], N=B["N"],
                                loading=B["loading"], floor=floor, rule=rule, alpha=a, n_null=len(t0), fa_hw=int(hw.sum()),
                                fa_exact=int(ex.sum()), hw_only=int((hw & ~ex).sum()), exact_only=int((~hw & ex).sum()),
                                pred_model=float(norm.sf((eta - t0 - mu0) / sd0).sum()), design=a * len(t0)))
FA = pd.DataFrame(fa_rows); FA.to_csv(OUT / "false_alarms.csv", index=False)


def pool(g):
    h, e = int(g.hw_only.sum()), int(g.exact_only.sum())
    return dict(n_null=int(g.n_null.sum()), batches=int(len(g)), fa_hw=int(g.fa_hw.sum()), fa_exact=int(g.fa_exact.sum()),
                design=float(g.design.sum()), pred_model=float(g.pred_model.sum()), hw_only=h, exact_only=e,
                p=float(binomtest(min(h, e), h + e, 0.5).pvalue) if h + e else 1.0)


summ = {"false_alarms": {}}
for a in (0.1, 0.01, 0.001):
    g = FA[FA.alpha == a]
    sel = {"C1": g[g.campaign == "C1"], "C2": g[g.campaign == "C2"],
           "C2_without_bad": g[(g.campaign == "C2") & ~((g.session == BAD[0]) & (g.N == BAD[1]))],
           "control_assumed": g[(g.campaign == "control") & (g.floor == "assumed")],
           "control_measured": g[(g.campaign == "control") & (g.floor == "measured")]}
    summ["false_alarms"][str(a)] = {k: pool(v) for k, v in sel.items()}

# ---------------------------------------------------------------- 3: extended loss law
CS = pd.read_csv(RES / "campaign_summary.csv")
CS = CS[(CS.readout == "raw") & (CS.selection == "screened")].set_index(["session", "N", "loading"])
law_rows, models = [], {}
for i, B in enumerate(batches):
    S = data_split(B)
    (q0, t0), (q1, t1) = S["H0"], S["H1@8dB"]
    meas = loss_db(q0, q1, t0, t1, B["N"])
    M = fit_model(B, np.isin(B["kind"], SETS) & np.isin(B["lay"], B["keep"]))
    models[(B["sess"], B["N"])] = (M, B)
    rho2 = rho2_h0(q0, t0, B["N"])
    row = dict(campaign=B["campaign"], session=B["sess"], backend=B["info"]["backend"], N=B["N"], loading=B["loading"],
               measured=meas, rho2=rho2, law2_in=float(predicted_loss_db(rho2)), ext_in=predict_loss(M, t0, t1, B["shots"], seed=i),
               v0=M["v0"], v1=M["v1"], m1=M["m1"])
    key = (B["sess"], B["N"], B["loading"])
    row["reported_loss"] = float(CS.loc[key, "loss_db_8"]) if key in CS.index else np.nan
    if B["campaign"] == "control":                         # calibration circuits only
        Mc = fit_model(B, np.isin(B["kind"], ("CAL", "CAL0", "CALT")) & np.isin(B["lay"], B["keep"]))
        _, sdx = mu_sd(Mc, np.array([1 / B["N"]]), B["shots"])
        row.update(ext_cal=predict_loss(Mc, t0, t1, B["shots"], seed=100 + i),
                   law2_cal=float(predicted_loss_db(sdx[0] ** 2 / (((B["N"] - 1) / (B["N"] ** 2 * (B["N"] + 1)))))),
                   v1_cal=Mc["v1"])
    law_rows.append(row)
LAW = pd.DataFrame(law_rows)

# day-to-day: same device, N and chains on consecutive campaign days
pairs = [("20261108-1526_ibm_fez_day2", "20261109-1646_ibm_fez_day3"), ("20261109-1646_ibm_fez_day3", "20261110-1456_ibm_fez_day4"),
         ("20261108-1511_ibm_rensselaer_day2", "20261109-1606_ibm_rensselaer_day3"),
         ("20261109-1606_ibm_rensselaer_day3", "20261110-1400_ibm_rensselaer_day4"),
         ("20261115-2230_ibm_marrakesh_c2day1", "20261116-2234_ibm_marrakesh_c2day2"),
         ("20261115-2307_ibm_rensselaer_c2day1", "20261116-2308_ibm_rensselaer_c2day2"),
         ("20261205-1105_ibm_rensselaer_rand2", "20261206-0010_ibm_rensselaer_rand3")]     # control runs 2 -> 3, 24 chains
oos = []
for a_, b_ in pairs:
    for N in (8, 16):
        if (a_, N) not in models or (b_, N) not in models:
            continue
        Ma, Ba = models[(a_, N)]; Mb, Bb = models[(b_, N)]
        if [list(x) for x in Ba["layouts"]] != [list(x) for x in Bb["layouts"]]:
            continue
        S = data_split(Bb); (q0, t0), (q1, t1) = S["H0"], S["H1@8dB"]
        ra = LAW[(LAW.session == a_) & (LAW.N == N)].iloc[0]; rb = LAW[(LAW.session == b_) & (LAW.N == N)].iloc[0]
        oos.append(dict(campaign=rb.campaign, fit_session=a_, session=b_, backend=rb.backend, N=N, measured=rb.measured,
                        law2_oos=ra.law2_in, ext_oos=predict_loss(Ma, t0, t1, Bb["shots"], fbar=Mb["fbar"], bbar=Mb["bbar"], seed=7 + N),
                        law2_in=rb.law2_in, ext_in=rb.ext_in))
OOS = pd.DataFrame(oos)


def agree(meas, pred):
    meas, pred = np.asarray(meas, float), np.asarray(pred, float)
    return dict(n=int(len(meas)), r=float(pearsonr(pred, meas).statistic) if len(meas) > 2 else float("nan"),
                mae=float(np.mean(np.abs(pred - meas))), bias=float(np.mean(pred - meas)),
                within02=int(np.sum(np.abs(pred - meas) <= 0.2)))


summ["max_abs_diff_vs_reported_loss"] = float(np.nanmax(np.abs(LAW.measured - LAW.reported_loss)))
# sampling error of each measured loss: 95% interval (wider of the trial and chain bootstraps) / 3.92
_cs = pd.read_csv(RES / "campaign_summary.csv"); _cs = _cs[(_cs.readout == "raw") & (_cs.selection == "screened")]
_se = pd.concat([pd.DataFrame(dict(session=_cs.session, N=_cs.N, loading=_cs.loading,
                                   se=(np.fmax(_cs.loss_hi_8, _cs.loss_chi_8.fillna(-np.inf))
                                       - np.fmin(_cs.loss_lo_8, _cs.loss_clo_8.fillna(np.inf))) / 3.92))])
_cb = RES / "control" / "control_batches.csv"
if _cb.exists():
    _c = pd.read_csv(_cb)
    _se = pd.concat([_se, pd.DataFrame(dict(session=_c.session, N=_c.N, loading=_c.loading, se=(_c.loss_8_hi - _c.loss_8_lo) / 3.92))])
LAW = LAW.merge(_se, on=["session", "N", "loading"], how="left")
OOS = OOS.merge(_se.drop(columns="loading"), on=["session", "N"], how="left")
LAW.to_csv(OUT / "loss_law.csv", index=False); OOS.to_csv(OUT / "loss_law_day_to_day.csv", index=False)


def noise(g):
    """The part of the scatter of the measured losses that is explained by their own sampling error is computed."""
    return dict(spread=float(g.measured.std(ddof=1)), median_se=float(g.se.median()),
                noise_only_mae=float(0.798 * g.se.median()))    # E|e| = 0.798 sd for a perfect predictor
grp = {"C1_small": LAW[(LAW.campaign == "C1") & (LAW.N <= 16)], "C1_all": LAW[LAW.campaign == "C1"],
       "C2_all": LAW[LAW.campaign == "C2"], "C2_small": LAW[(LAW.campaign == "C2") & (LAW.N <= 16)],
       "control": LAW[LAW.campaign == "control"], "all": LAW}
summ["law_in_sample"] = {k: dict(law2=agree(g.measured, g.law2_in), ext=agree(g.measured, g.ext_in), noise=noise(g))
                         for k, g in grp.items()}
summ["law_day_to_day"] = dict(law2=agree(OOS.measured, OOS.law2_oos), ext=agree(OOS.measured, OOS.ext_oos),
                              n_pairs=int(len(OOS)), noise=noise(OOS))
_oc = OOS[OOS.campaign == "control"]
if len(_oc):
    summ["law_day_to_day_control"] = [dict(N=int(r.N), measured=float(r.measured), law2=float(r.law2_oos), ext=float(r.ext_oos),
                                           se=float(r.se)) for _, r in _oc.iterrows()]
Cc = LAW[LAW.campaign == "control"]
summ["law_calibration_only"] = dict(law2=agree(Cc.measured, Cc.law2_cal), ext=agree(Cc.measured, Cc.ext_cal))
summ["v1_share"] = float(np.median(LAW.ext_in - LAW.law2_in))

# ---------------------------------------------------------------- 4: Campaign-1 loss, ibm_rensselaer vs the others
c1s = LAW[(LAW.campaign == "C1") & (LAW.N <= 16)]
summ["c1_rensselaer"] = dict(ren=float(c1s[c1s.backend == "ibm_rensselaer"].reported_loss.mean()),
                             others=float(c1s[c1s.backend != "ibm_rensselaer"].reported_loss.mean()),
                             n_ren=int((c1s.backend == "ibm_rensselaer").sum()), n_others=int((c1s.backend != "ibm_rensselaer").sum()))
json.dump(summ, open(OUT / "summary.json", "w"), indent=1, default=float)
print(json.dumps(summ, indent=1, default=float))
print(OOS.round(3).to_string())
print(LAW[["campaign", "session", "N", "loading", "measured", "reported_loss", "law2_in", "ext_in"]].round(3).to_string())
