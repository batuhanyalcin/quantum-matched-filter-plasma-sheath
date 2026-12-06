"""Analysis of the randomized-order control runs (results/control/).

    python control_analysis.py

Raw counts and screened chains (f >= 0.5 x upper-quartile f) are used. The following quantities are computed per batch:
  * the loss at 8 and 4 dB, with a 95% interval given by the wider of the paired trial bootstrap and the chain bootstrap
    (2000 resamples each), the measured rho^2 and the loss predicted from it by the loss law;
  * the drift within the job: P0 = a_chain + f_chain T + delta (pos - 1/2) T + eps (pos - 1/2) is fitted on every circuit
    with a known ideal value (data, identity, zero-overlap and known-T calibration circuits), where pos is the place in the
    job (0 = first, 1 = last) and HC1 standard errors are used; delta is the change in fidelity from the first to the last
    circuit and eps that of the floor;
  * the bias that a drift of that size would have introduced into a fixed-order loss (H0, H1@4dB, H1@8dB, then calibration);
  * the calibration accuracy per chain: the data-circuit slope of P0 on T is compared with the identity-calibrated f and
    with the slope of the calibration circuits at known T (0, 0.25, 0.5, 0.75 and 1);
  * the false alarms at design P_FA = 0.1 and 0.01 on the null trials, compared with the exact NMF on the same trials
    (McNemar test), with the assumed floor (1 - f)/N and with the floor measured by the zero-overlap circuits.
A comparison with Campaign 2 is printed, and control_batches.csv, control_false_alarms.csv and control_chains.csv are
written to results/control/ (or to --out).
"""
import argparse, json, pathlib, sys
import numpy as np, pandas as pd
from scipy.stats import binomtest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qmf_lib import (template, draw_returns, nmf, auc, snr_equivalent, fidelity_from_cal,  # noqa: E402
                     rho2_h0, predicted_loss_db, cfar_threshold)

GRID = np.arange(-6, 16.01, 0.25)
N_BOOT = 2000
_curves = {}
# Campaign-2 job layout (100 trials x 3 sets, followed by 64 calibration circuits): centre of each block as a place in the job
FIXED_POS = {"H0": 50 / 364, "H1@4dB": 150 / 364, "H1@8dB": 250 / 364, "CAL": 332 / 364}
SETS = ("H0", "H1@4dB", "H1@8dB")


_rng_curve = np.random.default_rng(7)


def auc_curve(N, n=20000):
    """The exact NMF AUC is tabulated against SNR, in the order N = 8, 16, 32 from one generator (as in hw_analysis.py)."""
    if N not in _curves:
        rng = _rng_curve
        s = template(np.linspace(8e9, 12e9, N))
        t0 = nmf(draw_returns(s, n, 0, False, rng), s)
        _curves[N] = np.array([auc(t0, nmf(draw_returns(s, n, x, True, rng), s)) for x in GRID])
    return _curves[N]


for _N in (8, 16, 32):
    auc_curve(_N)


def loss_db(tq0, tq1, tc0, tc1, N):
    c = auc_curve(N)
    return float(snr_equivalent(auc(tc0, tc1), c, GRID) - snr_equivalent(auc(tq0, tq1), c, GRID))


def loss_ci(tq0, tq1, tc0, tc1, l0, l1, N):
    """The 95% interval is taken as the wider of the paired trial bootstrap and the chain (cluster) bootstrap intervals."""
    rng = np.random.default_rng(0)
    tr = []
    for _ in range(N_BOOT):
        i0 = rng.integers(len(tq0), size=len(tq0)); i1 = rng.integers(len(tq1), size=len(tq1))
        tr.append(loss_db(tq0[i0], tq1[i1], tc0[i0], tc1[i1], N))
    rng = np.random.default_rng(1)
    chains = np.unique(np.r_[l0, l1])
    g0 = {c: np.flatnonzero(l0 == c) for c in chains}; g1 = {c: np.flatnonzero(l1 == c) for c in chains}
    cl = []
    for _ in range(N_BOOT):
        pick = rng.choice(chains, size=len(chains), replace=True)
        a = np.concatenate([g0[c] for c in pick]); b = np.concatenate([g1[c] for c in pick])
        if len(a) > 1 and len(b) > 1:
            cl.append(loss_db(tq0[a], tq1[b], tc0[a], tc1[b], N))
    (a1, b1), (a2, b2) = np.percentile(tr, [2.5, 97.5]), np.percentile(cl, [2.5, 97.5])
    return float(min(a1, a2)), float(max(b1, b2))


def ols_hc1(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta; n, k = X.shape
    bread = np.linalg.pinv(X.T @ X)
    cov = bread @ ((X * (r ** 2)[:, None]).T @ X) @ bread * n / (n - k)
    return beta, np.sqrt(np.diag(cov))


def slope(x, y):
    X = np.c_[np.ones_like(x), x]
    return float(np.linalg.lstsq(X, y, rcond=None)[0][1])


def analyse_batch(info, b, d):
    N = int(b["N"]); L = len(b["layouts"]); s = d["s"]; P = np.asarray(d["P_raw"], float)
    meta = [tuple(m) for m in d["meta"]]
    kind = np.array([m[0] for m in meta]); idx = np.array([int(m[1]) for m in meta]); lay = np.array([int(m[2]) for m in meta])
    n = len(meta); pos = np.arange(n) / (n - 1)
    sets = {k: d[f"R_{k}"] for k in SETS}
    T = np.full(n, np.nan)                                   # ideal P0 of every circuit
    for k in SETS:
        sel = kind == k
        T[sel] = nmf(sets[k][idx[sel]], s)
    T[kind == "CAL"] = 1.0
    T[kind == "CAL0"] = 0.0
    grid, nt = list(info.get("cal_grid") or []), int(info.get("n_calt") or 0)
    if grid and nt:
        sel = kind == "CALT"
        T[sel] = np.asarray(grid)[idx[sel] // nt]
    f = np.array([fidelity_from_cal(P[(kind == "CAL") & (lay == l)], N) for l in range(L)])
    b_meas = np.array([P[(kind == "CAL0") & (lay == l)].mean() if ((kind == "CAL0") & (lay == l)).any() else np.nan
                       for l in range(L)])
    keep = [l for l in range(L) if f[l] >= 0.5 * np.quantile(f, 0.75)]
    kmask = np.isin(lay, keep)
    isdata = np.isin(kind, SETS)

    # ---- loss (per-chain affine correction with the depolarizing floor)
    That = (P - (1 - f[lay]) / N) / f[lay]
    e = {k: (That[(kind == k) & kmask], T[(kind == k) & kmask], lay[(kind == k) & kmask]) for k in SETS}
    rho2 = rho2_h0(e["H0"][0], e["H0"][1], N)
    loss8 = loss_db(e["H0"][0], e["H1@8dB"][0], e["H0"][1], e["H1@8dB"][1], N)
    loss4 = loss_db(e["H0"][0], e["H1@4dB"][0], e["H0"][1], e["H1@4dB"][1], N)
    lo8, hi8 = loss_ci(e["H0"][0], e["H1@8dB"][0], e["H0"][1], e["H1@8dB"][1], e["H0"][2], e["H1@8dB"][2], N)
    # calibration-scatter screen (calibration circuits only): kept chains are dropped when their identity / zero-overlap /
    # known-T circuits scatter about the chain's own affine fit by more than 3x the batch median (non-affine error)
    calres = np.full(L, np.nan)
    for l in range(L):
        mc = np.isin(kind, ("CAL", "CAL0", "CALT")) & (lay == l)
        if mc.sum() > 3 and np.ptp(T[mc]) > 0:
            Xc = np.c_[np.ones(mc.sum()), T[mc]]
            calres[l] = np.std(P[mc] - Xc @ np.linalg.lstsq(Xc, P[mc], rcond=None)[0], ddof=2)
    keep_s = [l for l in keep if not calres[l] > 3 * np.nanmedian(calres[keep])]
    es = {k: tuple(v[np.isin(e[k][2], keep_s)] for v in e[k]) for k in ("H0", "H1@8dB")}
    loss8_s = loss_db(es["H0"][0], es["H1@8dB"][0], es["H0"][1], es["H1@8dB"][1], N)
    rho2_s = rho2_h0(es["H0"][0], es["H0"][1], N)                 # null error of the chains kept by the scatter screen
    lo8_s, hi8_s = loss_ci(es["H0"][0], es["H1@8dB"][0], es["H0"][1], es["H1@8dB"][1], es["H0"][2], es["H1@8dB"][2], N)

    # ---- drift within the job (all circuits with a known ideal value, kept chains)
    sel = kmask & ~np.isnan(T)
    lk = lay[sel]; ch = np.array(keep)
    D = (lk[:, None] == ch[None, :]).astype(float)
    pc = pos[sel] - 0.5
    X = np.c_[D, D * T[sel][:, None], pc * T[sel], pc]
    beta, se = ols_hc1(X, P[sel])
    delta, eps, se_d, se_e = beta[-2], beta[-1], se[-2], se[-1]
    # identity calibration alone: P0 vs place in the job, chain means removed
    cs = (kind == "CAL") & kmask
    y = P[cs].copy(); x = pos[cs].copy()
    for l in keep:
        m = lay[cs] == l
        y[m] -= y[m].mean(); x[m] -= x[m].mean()
    cal_drift = float(np.sum(x * y) / np.sum(x * x) / (1 - 1 / N))

    # ---- bias that a drift of this size would cause under the fixed order (H0, H1@4, H1@8, then calibration)
    def fixed_order_loss(dl, ep):
        tq = {}
        for k in ("H0", "H1@8dB"):
            th, _, ll = e[k]
            g = (FIXED_POS[k] - FIXED_POS["CAL"]) / f[ll]
            tq[k] = th + (th - 1 / N) * dl * g + ep * g
        return loss_db(tq["H0"], tq["H1@8dB"], e["H0"][1], e["H1@8dB"][1], N)
    combos = [(delta, eps)] + [(delta + a * 1.96 * se_d, eps + c * 1.96 * se_e) for a in (-1, 1) for c in (-1, 1)]
    biases = [fixed_order_loss(dl, ep) - loss8 for dl, ep in combos]

    # ---- calibration accuracy per kept chain
    rows_c = []
    for l in keep:
        md = isdata & (lay == l); mc = np.isin(kind, ("CAL", "CAL0", "CALT")) & (lay == l)
        sd_, sc_ = slope(T[md], P[md]), slope(T[mc], P[mc])
        rows_c.append((sd_, sc_, f[l]))
    sd_, sc_, fk = map(np.array, zip(*rows_c))
    chain_rows = []
    nsd = {l: float(np.std(That[(kind == "H0") & (lay == l)] - T[(kind == "H0") & (lay == l)])) for l in range(L)}
    med_nsd = float(np.median([nsd[l] for l in keep])); med_cr = float(np.nanmedian(calres[keep]))
    for l in range(L):
        md = isdata & (lay == l); mc = np.isin(kind, ("CAL", "CAL0", "CALT")) & (lay == l)
        chain_rows.append(dict(backend=info["backend"], N=N, layout=l, qubits=str(b["layouts"][l]), f=float(f[l]),
                               kept=bool(l in keep), kept_scatter=bool(l in keep_s), slope_data=slope(T[md], P[md]),
                               slope_calT=slope(T[mc], P[mc]), null_sd=nsd[l], null_sd_over_median=nsd[l] / med_nsd,
                               cal_resid=float(calres[l]), cal_resid_over_median=float(calres[l] / med_cr)))
    lin = {}
    for T0 in grid:
        m = (kind == "CALT") & kmask & np.isclose(T, T0)
        pred = f[lay[m]] * T0 + b_meas[lay[m]]
        lin[T0] = float(np.mean(P[m] - pred))

    # ---- false alarms on the null trials, assumed and measured floor
    fa_rows = []
    m0 = (kind == "H0") & kmask
    for floor in ("assumed", "measured"):
        bl = (1 - f[lay[m0]]) / N if floor == "assumed" else b_meas[lay[m0]]
        th0 = (P[m0] - bl) / f[lay[m0]]
        for a in (0.1, 0.01):
            eta = cfar_threshold(N, a)
            hw, ex = th0 > eta, T[m0] > eta
            bd, cd = int(np.sum(hw & ~ex)), int(np.sum(~hw & ex))
            fa_rows.append(dict(floor=floor, alpha=a, n_null=int(m0.sum()), fa_hw=int(hw.sum()), fa_exact=int(ex.sum()),
                                expected=a * int(m0.sum()), hw_only=bd, exact_only=cd,
                                p_mcnemar=float(binomtest(min(bd, cd), bd + cd, 0.5).pvalue) if bd + cd else 1.0))

    shots = int(info["shots"])
    row = dict(backend=info["backend"], N=N, loading=info.get("loading", "exact"), shots=shots, chains=L, kept=len(keep),
               trials=int((kind == "H0").sum()),
               circuits=n, f_mean=float(f[keep].mean()), b_meas_over_assumed=float(np.nanmedian(b_meas[keep] / ((1 - f[keep]) / N))),
               loss_8=loss8, loss_8_lo=lo8, loss_8_hi=hi8, loss_4=loss4,
               kept_scatter=len(keep_s), dropped_scatter=str([b["layouts"][l] for l in keep if l not in keep_s]),
               loss_8_scatter=loss8_s, loss_8_scatter_lo=lo8_s, loss_8_scatter_hi=hi8_s, rho2=rho2,
               rho2_scatter=rho2_s, pred_loss_2_scatter=float(predicted_loss_db(rho2_s)),
               f_mean_scatter=float(f[keep_s].mean()),
               rho2_over_shot=float(rho2 / ((N + 1) / shots / np.mean(f[keep]) ** 2)), pred_loss_2=float(predicted_loss_db(rho2)),
               drift_f=float(delta), drift_f_se=float(se_d), drift_floor=float(eps), drift_floor_se=float(se_e),
               drift_f_cal_only=cal_drift, fixed_order_bias=float(biases[0]), fixed_order_bias_max=float(np.max(np.abs(biases))),
               slope_over_f=float(np.median(sd_ / fk)), slope_over_calT=float(np.median(sd_ / sc_)),
               mae_slope_f=float(np.median(np.abs(sd_ - fk))), mae_slope_calT=float(np.median(np.abs(sd_ - sc_))),
               **{f"calT_dev_{t0}": v for t0, v in lin.items()})
    for r in fa_rows:
        r.update(backend=info["backend"], N=N)
    return row, fa_rows, chain_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camp", default=str(HERE.parent / "results" / "control"), help="control-run sessions")
    ap.add_argument("--main", default=str(HERE.parent / "results"), help="results folder with the campaign summary (comparison)")
    ap.add_argument("--out", default=str(HERE.parent / "results" / "control"))
    a = ap.parse_args()
    rows, fas, chains = [], [], []
    for sj in sorted(pathlib.Path(a.camp).glob("*/session.json")):
        info = json.load(open(sj))
        if info.get("fake"):
            continue
        for b in info["batches"]:
            if set(b.get("sets", SETS)) != set(SETS):          # e.g. a null-only run (hw_campaign.py --sets H0)
                print(f"{sj.parent.name} {b['name']}: sets {b.get('sets')}, not a full control batch; skipped")
                continue
            f = sj.parent / f"{b['name']}_data.npz"
            if not f.exists():
                print(f"{sj.parent.name} {b['name']}: not collected yet (run: python hw_campaign.py collect)")
                continue
            r, fr, cr = analyse_batch(info, b, np.load(f, allow_pickle=True))
            r["session"] = sj.parent.name; rows.append(r); fas += fr
            chains += [dict(session=sj.parent.name, **c) for c in cr]
            print(f"analysed {sj.parent.name} {b['name']}", flush=True)
    if not rows:
        return
    R, F = pd.DataFrame(rows), pd.DataFrame(fas)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R.to_csv(out / "control_batches.csv", index=False); F.to_csv(out / "control_false_alarms.csv", index=False)
    pd.DataFrame(chains).to_csv(out / "control_chains.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)

    print("\n=== loss (raw counts, screened chains) ===")
    C2 = None
    cs = pathlib.Path(a.main) / "campaign_summary.csv"
    if cs.exists():
        S = pd.read_csv(cs)
        C2 = S[(S.readout == "raw") & (S.selection == "screened") & (S.template == "2d")].copy()
        C2["lo"] = np.fmin(C2.loss_lo_8, C2.loss_clo_8.fillna(np.inf)); C2["hi"] = np.fmax(C2.loss_hi_8, C2.loss_chi_8.fillna(-np.inf))
    for _, r in R.iterrows():
        prev = ""
        if C2 is not None:
            g = C2[(C2.backend == r.backend) & (C2.N == r.N) & (C2.loading == r.loading)]
            prev = "; Campaign 2 (fixed order): " + ", ".join(f"{x.loss_db_8:+.2f} [{x.lo:+.2f}, {x.hi:+.2f}]" for x in g.itertuples())
        print(f"{r.backend:<15} N={r.N:<3} kept {r.kept}/{r.chains}  f={r.f_mean:.2f}  loss 8 dB {r.loss_8:+.2f} "
              f"[{r.loss_8_lo:+.2f}, {r.loss_8_hi:+.2f}]  4 dB {r.loss_4:+.2f}  | rho2 {r.rho2:.3f} "
              f"({r.rho2_over_shot:.1f}x shot noise) -> (2) predicts {r.pred_loss_2:.2f}{prev}")
        if r.kept_scatter < r.kept:
            print(f"{'':<22}calibration-scatter screen drops {r.dropped_scatter}: loss 8 dB {r.loss_8_scatter:+.2f} "
                  f"[{r.loss_8_scatter_lo:+.2f}, {r.loss_8_scatter_hi:+.2f}]")

    print("\n=== drift within the job (change from first to last circuit) ===")
    for _, r in R.iterrows():
        print(f"{r.backend:<15} N={r.N:<3} fidelity {r.drift_f:+.4f} +/- {1.96 * r.drift_f_se:.4f}  floor {r.drift_floor:+.4f} "
              f"+/- {1.96 * r.drift_floor_se:.4f}  (identity circuits alone: {r.drift_f_cal_only:+.4f}) | fixed-order loss bias from "
              f"this drift {r.fixed_order_bias:+.3f} dB, at most {r.fixed_order_bias_max:.3f} dB within the 95% interval")

    print("\n=== calibration accuracy (median over kept chains) ===")
    for _, r in R.iterrows():
        dev = ", ".join(f"T={c.split('_')[-1]}: {r[c]:+.3f}" for c in R.columns if c.startswith("calT_dev_"))
        print(f"{r.backend:<15} N={r.N:<3} data slope / identity f = {r.slope_over_f:.3f} (|diff| {r.mae_slope_f:.3f}); "
              f"data slope / known-T slope = {r.slope_over_calT:.3f} (|diff| {r.mae_slope_calT:.3f}); "
              f"known-T P0 minus (f T + b_meas): {dev}; measured floor = {r.b_meas_over_assumed:.2f} x (1-f)/N")

    print("\n=== false alarms on null trials vs exact NMF (pooled over batches) ===")
    G = F.groupby(["floor", "alpha"])[["n_null", "fa_hw", "fa_exact", "expected", "hw_only", "exact_only"]].sum().reset_index()
    for _, g in G.iterrows():
        p = binomtest(int(min(g.hw_only, g.exact_only)), int(g.hw_only + g.exact_only), 0.5).pvalue if g.hw_only + g.exact_only else 1.0
        print(f"floor {g.floor:<9} design {g.alpha:<5} null trials {int(g.n_null)}: hardware {int(g.fa_hw)}, exact {int(g.fa_exact)}, "
              f"design {g.expected:.1f} | hardware-only {int(g.hw_only)} vs exact-only {int(g.exact_only)} (McNemar p = {p:.2g})")
    rm = pathlib.Path(a.main) / "residual_model" / "residual_model.csv"
    if rm.exists():
        B = pd.read_csv(rm); B = B[(B.campaign == 2) & (B.floor == "assumed")]
        print(f"Campaign 2 (fixed order), design 0.1, assumed floor: hardware {int(B['fa_hw_0.1'].sum())}, exact "
              f"{int(B['fa_exact_0.1'].sum())} on {int(B.n_null.sum())} null trials")
    print(f"\nwrote {out / 'control_batches.csv'} and {out / 'control_false_alarms.csv'}")


if __name__ == "__main__":
    main()
