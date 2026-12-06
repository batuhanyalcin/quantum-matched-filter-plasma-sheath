"""Analysis of every hardware-campaign session in results/campaign/ (python hw_analysis.py).

For each session (device, day), batch (N = 8, 16, 32) and readout treatment (raw counts, M3, and the live-calibration
noise-model prediction), the following quantities are computed:
  * the per-chain calibrated fidelity f (from the r = s calibration circuits only);
  * the screened chain set: chains with f >= SCREEN_FRAC x upper-quartile f are kept (calibration circuits only, never
    the data). A rule based on 0.5 x the median failed on Day 3, when 3 of 8 chains were degraded and lowered the median;
    every rule that was evaluated is reported in results/campaign_screen_rules.csv;
  * the per-chain affine correction and the excess-error ratio rho^2 = Var(T_hat - T | H0) / sigma_T^2;
  * the paired AUC difference (95% bootstrap interval) and the equivalent-SNR loss (from the exact AUC-versus-SNR curve),
    for H1 at 4 dB and 8 dB;
  * a Wald SPRT replay on the recorded shots.
Results are written to results/campaign_summary.csv, campaign_layouts.csv, campaign_screen_rules.csv, campaign_drift.csv
and campaign_sprt.csv; the figures are drawn by fig_campaign1.py, fig_campaign2.py and fig_drift.py.
"""
import json, pathlib, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qmf_lib import (template, draw_returns, nmf, auc, auc_diff_ci, fidelity_from_cal, affine_correct,  # noqa: E402
                     rho2_h0, predicted_loss_db, snr_equivalent, cfar_threshold, sprt_batch)

PFA = 0.1               # CFAR false-alarm rate for the SPRT / fixed-threshold comparison (as in the simulations)
SPRT_ALPHA = 0.01       # Wald error targets
SPRT_DELTA_FRAC = 0.1   # indifference half-width, as a fraction of the CFAR threshold (0.03 at N = 8)


def hw_sprt(P0, meta, sets, s, N, keep, shots):
    """A Wald SPRT is replayed on the recorded hardware shots of the kept chains.

    The shots of one circuit are assumed i.i.d., hence exchangeable, so that a uniformly random order of the recorded
    outcomes has the same law as the time order; reading it until the SPRT stops is then an exact replay of an
    early-stopping run. Per-chain threshold: p_thr = f*eta + (1 - f)/N (affine readout of T)."""
    meta = [tuple(m) for m in meta]
    eta = cfar_threshold(N, PFA)
    fl = {l: fidelity_from_cal([p for p, m in zip(P0, meta) if m[0] == "CAL" and m[2] == l], N) for l in keep}
    # noise floor: measured by the orthogonal calibration circuits when the session has them, else (1 - f)/N
    fl0 = {l: [p for p, m in zip(P0, meta) if m[0] == "CAL0" and m[2] == l] for l in keep}
    floor = {l: (float(np.mean(fl0[l])) if fl0[l] else (1 - fl[l]) / N) for l in keep}
    out = {}
    for k in ("H0", "H1@8dB"):
        idx = [j for j, m in enumerate(meta) if m[0] == k and m[2] in keep]
        dec, used, fixed = [], [], []
        for j in idx:
            l = meta[j][2]; thr = fl[l] * eta + floor[l]
            kk = int(round(P0[j] * shots))
            d_, n_ = sprt_batch([kk], shots, thr, SPRT_DELTA_FRAC * eta * fl[l], SPRT_ALPHA, SPRT_ALPHA, seed=j)
            dec.append(d_[0]); used.append(n_[0]); fixed.append(P0[j] > thr)
        ii = np.array([meta[j][1] for j in idx])
        out[k] = dict(dec=np.array(dec), used=np.array(used), fixed=np.array(fixed),
                      exact=nmf(sets[k][ii], s) > eta)
    return dict(pfa_sprt=out["H0"]["dec"].mean(), pd_sprt=out["H1@8dB"]["dec"].mean(),
                pfa_fixed=out["H0"]["fixed"].mean(), pd_fixed=out["H1@8dB"]["fixed"].mean(),
                pfa_exact=out["H0"]["exact"].mean(), pd_exact=out["H1@8dB"]["exact"].mean(),
                shots_h0=out["H0"]["used"].mean(), shots_h1=out["H1@8dB"]["used"].mean(),
                agree=float(np.mean(np.r_[out["H0"]["dec"] == out["H0"]["fixed"], out["H1@8dB"]["dec"] == out["H1@8dB"]["fixed"]])),
                capped=float(np.mean(np.r_[out["H0"]["used"], out["H1@8dB"]["used"]] >= shots)), shots_fixed=shots)

ROOT = HERE.parent
CAMP, RES, FIG = ROOT / "results" / "campaign", ROOT / "results", ROOT / "figures" / "hw"
FIG.mkdir(parents=True, exist_ok=True)
SCREEN_FRAC = 0.5
SCREEN_REF = lambda f: np.quantile(f, 0.75)          # reference fidelity for screening
RULES = {"0.5 x median": lambda f: f >= 0.5 * np.median(f),
         "0.5 x upper quartile (adopted)": lambda f: f >= 0.5 * np.quantile(f, 0.75),
         "0.6 x max": lambda f: f >= 0.6 * f.max(),
         "f >= 0.5 (absolute)": lambda f: f >= 0.5}
GRID = np.arange(-6, 16.01, 0.25)
_curves = {}

def auc_curve(N, rng=np.random.default_rng(7), n=20000):
    """The exact NMF AUC is tabulated against SNR for an N-frequency template (cached)."""
    if N not in _curves:
        s = template(np.linspace(8e9, 12e9, N))
        t0 = nmf(draw_returns(s, n, 0, False, rng), s)
        _curves[N] = np.array([auc(t0, nmf(draw_returns(s, n, x, True, rng), s)) for x in GRID])
    return _curves[N]

def loss_auc_db(a_q, a_c, N):
    c = auc_curve(N)
    return float(snr_equivalent(a_c, c, GRID) - snr_equivalent(a_q, c, GRID))

def loss_db_ci(tq0, tq1, tc0, tc1, N, n_boot=2000, seed=0):
    """A paired-bootstrap 95% interval is computed on the dB loss (trials resampled; quantum and exact statistics kept paired)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        i0 = rng.integers(len(tq0), size=len(tq0)); i1 = rng.integers(len(tq1), size=len(tq1))
        out.append(loss_auc_db(auc(tq0[i0], tq1[i1]), auc(tc0[i0], tc1[i1]), N))
    return np.percentile(out, [2.5, 97.5])

def loss_db_ci_chain(tq0, tq1, tc0, tc1, l0, l1, N, n_boot=2000, seed=1):
    """Cluster bootstrap: qubit chains are resampled with all of their trials, since chain-to-chain variation dominates."""
    rng = np.random.default_rng(seed)
    chains = np.unique(np.r_[l0, l1]); out = []
    i0 = {c: np.flatnonzero(l0 == c) for c in chains}; i1 = {c: np.flatnonzero(l1 == c) for c in chains}
    for _ in range(n_boot):
        pick = rng.choice(chains, size=len(chains), replace=True)
        a = np.concatenate([i0[c] for c in pick]); b = np.concatenate([i1[c] for c in pick])
        if len(a) < 2 or len(b) < 2:
            continue
        out.append(loss_auc_db(auc(tq0[a], tq1[b]), auc(tc0[a], tc1[b]), N))
    return np.percentile(out, [2.5, 97.5])

def analyse(P0, meta, sets, s, N, keep):
    """The per-layout calibrated analysis is restricted to the chains in `keep`."""
    meta = [tuple(m) for m in meta]
    cal = {l: [p for p, m in zip(P0, meta) if m[0] == "CAL" and m[2] == l] for l in keep}
    fl = {l: fidelity_from_cal(cal[l], N) for l in keep}
    est = {}
    for k in sets:
        idx = [j for j, m in enumerate(meta) if m[0] == k and m[2] in keep]
        ii = np.array([meta[j][1] for j in idx]); ll = np.array([meta[j][2] for j in idx])
        est[k] = (affine_correct(P0[idx], np.array([fl[l] for l in ll]), N), nmf(sets[k][ii], s), ll)
    out = dict(n_layouts=len(keep), n_trials_h0=len(est["H0"][0]), f_mean=float(np.mean(list(fl.values()))),
               rho2=rho2_h0(est["H0"][0], est["H0"][1], N))
    out["predicted_loss_db"] = float(predicted_loss_db(out["rho2"]))
    for k, tag in (("H1@4dB", "4"), ("H1@8dB", "8")):
        tq0, tq1, tc0, tc1 = est["H0"][0], est[k][0], est["H0"][1], est[k][1]
        lo, hi = auc_diff_ci(tq0, tq1, tc0, tc1)
        aq, ac = auc(tq0, tq1), auc(tc0, tc1)
        out.update({f"auc_q_{tag}": aq, f"auc_exact_{tag}": ac, f"dauc_lo_{tag}": lo, f"dauc_hi_{tag}": hi,
                    f"loss_db_{tag}": loss_auc_db(aq, ac, N)})
        if tag == "8":
            out["loss_lo_8"], out["loss_hi_8"] = loss_db_ci(np.asarray(tq0), np.asarray(tq1), np.asarray(tc0),
                                                            np.asarray(tc1), N)
            if len(keep) >= 3:
                out["loss_clo_8"], out["loss_chi_8"] = loss_db_ci_chain(np.asarray(tq0), np.asarray(tq1), np.asarray(tc0),
                                                                        np.asarray(tc1), est["H0"][2], est[k][2], N)
    return out

rows, lay_rows, rule_rows, sprt_rows = [], [], [], []
for sess in sorted(CAMP.glob("*/session.json")):
    info = json.load(open(sess))
    if info.get("fake"):
        continue
    for b in info["batches"]:
        f_npz = sess.parent / f"{b['name']}_data.npz"
        if not f_npz.exists():
            continue
        d = np.load(f_npz, allow_pickle=True)
        N, L = int(b["N"]), len(b["layouts"])
        sets = {k: d[f"R_{k}"] for k in b["sets"]}
        meta = [tuple(m) for m in d["meta"]]
        tags = [t for t in ("raw", "M3", "live_model") if f"P_{t}" in d.files]
        f_by = {t: [fidelity_from_cal([p for p, m in zip(d[f"P_{t}"], meta) if m[0] == "CAL" and m[2] == l], N)
                    for l in range(L)] for t in tags}
        f_raw = np.array(f_by["raw"])
        keep_screen = [l for l in range(L) if f_raw[l] >= SCREEN_FRAC * SCREEN_REF(f_raw)]
        for rname, rule in RULES.items():
            kr = [l for l in range(L) if rule(f_raw)[l]]
            rr = analyse(d["P_raw"], meta, sets, d["s"], N, kr)
            rule_rows.append(dict(session=sess.parent.name, backend=info["backend"], N=N, rule=rname, kept=len(kr),
                                  loss_db_8=rr["loss_db_8"], dauc_lo_8=rr["dauc_lo_8"], dauc_hi_8=rr["dauc_hi_8"]))
        for l in range(L):
            lay_rows.append(dict(session=sess.parent.name, backend=info["backend"], N=N, layout=l,
                                 loading=info.get("loading", "exact"),
                                 qubits=str(b["layouts"][l]), score=b["layout_scores"][l],
                                 **{f"f_{t}": f_by[t][l] for t in tags}, kept=l in keep_screen))
        loading = info.get("loading", "exact")
        extra = dict(template=info.get("template", "1d"), routing=info.get("routing", "free"), seed=info.get("seed"))
        for t in tags:
            for sel, keep in (("all chains", list(range(L))), ("screened", keep_screen)):
                r = analyse(d[f"P_{t}"], meta, sets, d["s"], N, keep)
                rows.append(dict(session=sess.parent.name, backend=info["backend"], N=N, loading=loading,
                                 readout=t, selection=sel, gates=b.get("ecr_mean"), **extra, **r))
        sprt_rows.append(dict(session=sess.parent.name, backend=info["backend"], N=N, loading=loading,
                              **hw_sprt(d["P_raw"], meta, sets, d["s"], N, keep_screen, int(info["shots"]))))
        print(f"{sess.parent.name} {b['name']}: raw f per chain {np.round(f_raw, 2)}; kept {keep_screen}")

SUM = pd.DataFrame(rows); LAYS = pd.DataFrame(lay_rows)
pd.DataFrame(rule_rows).to_csv(RES / "campaign_screen_rules.csv", index=False)
SPR = pd.DataFrame(sprt_rows); SPR.to_csv(RES / "campaign_sprt.csv", index=False)
SUM.to_csv(RES / "campaign_summary.csv", index=False); LAYS.to_csv(RES / "campaign_layouts.csv", index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print(SUM[["backend", "N", "readout", "selection", "n_layouts", "f_mean", "rho2", "dauc_lo_8", "dauc_hi_8",
           "loss_db_8", "loss_db_4"]].round(3).to_string())

# ---- Campaign 2 (two-dimensional template, fresh seed per session, on-chain routing) is shown in its own figure; the
# remaining figures and the drift table describe Campaign 1 (one-dimensional template, 7-14 Nov. 2026)
# full-width figures are printed at about 0.6-0.7 of their drawn size, so larger fonts are used
plt.rcParams.update({"font.size": 13, "axes.labelsize": 13, "axes.titlesize": 13, "xtick.labelsize": 12,
                     "ytick.labelsize": 12, "legend.fontsize": 11})
C2_MASK = SUM.template == "2d"
SUM2 = SUM[C2_MASK].reset_index(drop=True)
import fig_campaign2  # noqa: E402,F401  (Campaign-2 figure from the CSV files written above)
SUM = SUM[~C2_MASK].reset_index(drop=True)
LAYS = LAYS[~LAYS.session.isin(SUM2.session)].reset_index(drop=True)

# ---- figure: loss by session (raw counts)
def day_of(sessions):
    """The campaign day ('day1', 'day2', ...) is derived from the date stamp of the session folder."""
    d = sessions.str[:8]
    order = {x: f"day{i + 1}" for i, x in enumerate(sorted(d.unique()))}
    return d.map(order)
LAYS["day"] = day_of(LAYS.session)
SUM["day"] = day_of(SUM.session)
import fig_campaign1  # noqa: E402,F401  (Campaign-1 figure from the CSV files written above)

# ---- drift: the same chains re-measured on later days (sessions submitted with --reuse)
LAYS["qkey"] = LAYS.backend + "|" + LAYS.N.astype(str) + "|" + LAYS.qubits
# day-to-day series of Days 2-4 (N <= 16, exact loading); the N = 32 repeats are compared separately
rep = (LAYS[(LAYS.loading == "exact") & (LAYS.N <= 16)].groupby("qkey")
       .filter(lambda g: g.day.nunique() > 1).sort_values(["qkey", "day"]))
DR = rep.pivot_table(index=["backend", "N", "qubits"], columns="day", values=["f_raw", "score"]).reset_index()
DR.columns = ["_".join(c).strip("_") for c in DR.columns]
DR.to_csv(RES / "campaign_drift.csv", index=False)
if len(DR):
    import fig_drift  # noqa: E402,F401  (chain-drift figure from campaign_drift.csv and campaign_layouts.csv)
