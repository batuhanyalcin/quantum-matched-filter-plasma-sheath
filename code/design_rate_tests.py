"""False alarms against the design rate, tail audit of the residual model, early-stopping replay and range tolerance.

All computations are classical and use the recorded hardware data only.

1. False alarms against the design rate. The paired McNemar test (paired_tests.py, pfa_analysis.py) addresses whether the
   hardware decision differs from the exact NMF decision on the same trials. Here the hardware and the exact counts are
   also tested against the design count alpha * n (exact two-sided binomial test), pooled as follows:
     0.1:          control runs and null-only runs, measured floor (the runs with zero-overlap circuits);
     1e-2, 1e-3:   Campaigns 1 and 2 (assumed or measured floor), control runs and null-only runs (measured floor).
2. Tail audit of the Gaussian residual model. For every full batch (Campaigns 1 and 2, control runs), the residual model
   (mean m0 + m1 x, variance shot + v0 + v1 x^2, x = T - 1/N) is fitted in sample (as in paired_tests.py); the null-trial
   residuals of the screened chains are standardized, z = (T_hat - T - mu)/sd, and pooled. Moments and upper-tail
   exceedances are reported against the Gaussian expectation, and the same is done for the null-only sessions under the
   prospective model (fitted on the earlier full batch of their chains, as in pfa_analysis.py).
3. Early-stopping replay on Campaign 2 (4000 shots, two-dimensional template): the Wald SPRT of hw_analysis.py
   (results/campaign_sprt.csv) is summarized for Campaign 2, and a group-sequential (batched) rule that can be executed on
   a cloud backend is replayed: shots are submitted in rounds of cumulative totals, and a trial is stopped at the first
   round whose estimate lies at least z* standard errors from the per-chain threshold. Shots are drawn without replacement
   from the 4000 recorded outcomes of each circuit (exchangeable shots are assumed).
4. Range-error tolerance of the templates: the NMF mismatch loss -10 log10 |sum |s_k|^2 exp(i 4 pi f_k dR / c)|^2 / ||s||^4
   is evaluated for a residual range error dR, for the two- and one-dimensional templates at N = 8, 16 and 32.

Results are written to results/design_rate/{summary.json, batched_replay.csv, tail_audit.csv}.
"""
import json, pathlib, sys
import numpy as np, pandas as pd
from scipy.stats import norm, binomtest, kurtosis, skew
from scipy.optimize import brentq

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qmf_lib import nmf, fidelity_from_cal, cfar_threshold, template  # noqa: E402

ROOT = HERE.parent
RES = ROOT / "results"; OUT = RES / "design_rate"; OUT.mkdir(exist_ok=True)
SETS = ("H0", "H1@4dB", "H1@8dB")
C0 = 299792458.0
summ = {}


# ---------------------------------------------------------------- loaders and residual model (as in paired_tests.py)
def load(sd, b):
    info = json.load(open(sd / "session.json"))
    d = np.load(sd / f"{b['name']}_data.npz", allow_pickle=True)
    meta = [tuple(m) for m in d["meta"]]
    kind = np.array([m[0] for m in meta]); idx = np.array([int(m[1]) for m in meta]); lay = np.array([int(m[2]) for m in meta])
    N, L, P = int(b["N"]), len(b["layouts"]), np.asarray(d["P_raw"], float)
    T = np.full(len(meta), np.nan)
    for k in b.get("sets", SETS):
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
                shots=int(info["shots"]), loading=info.get("loading", "exact"), layouts=[tuple(x) for x in b["layouts"]],
                has_floor=bool(np.isfinite(bm).any()), sets=tuple(b.get("sets", SETS)), backend=info["backend"],
                template=info.get("template", "1d"))


def floors(B, which):
    return B["b_meas"] if which == "measured" else (1 - B["f"]) / B["N"]


def fit_model(B, mask, floor):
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


def z_null(B, M, floor):
    """The standardized null-trial residuals of the screened chains are returned (per-chain f and floor in the shot term)."""
    k = (B["kind"] == "H0") & np.isin(B["lay"], B["keep"])
    lay, T, P = B["lay"][k], B["T"][k], B["P"][k]
    fl, bl = B["f"][lay], floors(B, floor)[lay]
    e = (P - bl) / fl - T; x = T - 1 / B["N"]
    pp = np.clip(fl * T + bl, 1e-6, 1 - 1e-6)
    mu = M["m0"] + M["m1"] * x
    sd = np.sqrt(pp * (1 - pp) / B["shots"] / fl ** 2 + M["v0"] + M["v1"] * x ** 2)
    return (e - mu) / sd


def campaign_of(sd):
    if sd.parent.name == "control":
        return "control"
    return "C2" if json.load(open(sd / "session.json")).get("template") == "2d" else "C1"


batches = []
for base in (RES / "campaign", RES / "control"):
    for sd in sorted(base.glob("2026*")):
        for b in json.load(open(sd / "session.json"))["batches"]:
            if set(b.get("sets", SETS)) != set(SETS) or not (sd / f"{b['name']}_data.npz").exists():
                continue
            B = load(sd, b); B["campaign"] = campaign_of(sd); batches.append(B)

# ---------------------------------------------------------------- 1. counts against the design rate
R2 = json.load(open(RES / "paired_tests" / "summary.json"))["false_alarms"]
PS = json.load(open(RES / "pfa" / "pfa_summary.json"))


def counts(sets_r2, pfa_key, a):
    n = sum(R2[a][s]["n_null"] for s in sets_r2) + PS[pfa_key]["n_null"]
    hw = sum(R2[a][s]["fa_hw"] for s in sets_r2) + PS[pfa_key]["fa_hw"]
    ex = sum(R2[a][s]["fa_exact"] for s in sets_r2) + PS[pfa_key]["fa_exact"]
    ho = sum(R2[a][s]["hw_only"] for s in sets_r2) + PS[pfa_key]["hw_only"]
    eo = sum(R2[a][s]["exact_only"] for s in sets_r2) + PS[pfa_key]["exact_only"]
    mod = sum(R2[a][s]["pred_model"] for s in sets_r2) + PS[pfa_key]["pred_prospective"]
    al = float(a)
    return dict(alpha=al, n_null=n, fa_hw=hw, fa_exact=ex, design=al * n, model=mod, hw_only=ho, exact_only=eo,
                p_hw_vs_design=float(binomtest(hw, n, al).pvalue), p_exact_vs_design=float(binomtest(ex, n, al).pvalue),
                p_mcnemar=float(binomtest(min(ho, eo), ho + eo, 0.5).pvalue),
                hw_rate_ci=[float(x) for x in binomtest(hw, n, al).proportion_ci(0.95, method="exact")],
                ratio_hw_design=hw / (al * n), ratio_hw_exact=hw / ex, ratio_model_exact=mod / ex)


design = {"0.1": counts(["control_measured"], "main|measured|0.1", "0.1"),
          "0.01": counts(["C1", "C2", "control_measured"], "main|measured|0.01", "0.01"),
          "0.001": counts(["C1", "C2", "control_measured"], "main|measured|0.001", "0.001")}
summ["design_tests"] = design
for a, v in design.items():
    print(f"design {a}: n {v['n_null']}, hw {v['fa_hw']} (p vs design {v['p_hw_vs_design']:.3g}), exact {v['fa_exact']} "
          f"(p {v['p_exact_vs_design']:.3g}), design {v['design']:.1f}, model {v['model']:.1f}, McNemar {v['hw_only']}:{v['exact_only']} "
          f"p {v['p_mcnemar']:.3g}; hw/design {v['ratio_hw_design']:.2f}, hw/exact {v['ratio_hw_exact']:.2f}, model/exact {v['ratio_model_exact']:.2f}")

# ---------------------------------------------------------------- 2. tail audit of the Gaussian residual model
zs, rows = [], []
for B in batches:
    floor = "measured" if (B["campaign"] == "control" or B["has_floor"]) else "assumed"
    M = fit_model(B, np.isin(B["kind"], SETS) & np.isin(B["lay"], B["keep"]), floor)
    z = z_null(B, M, floor)
    zs.append(z)
    rows.append(dict(campaign=B["campaign"], session=B["sess"], N=B["N"], loading=B["loading"], n=len(z),
                     mean=float(z.mean()), sd=float(z.std()), exkurt=float(kurtosis(z)), skew=float(skew(z)),
                     n_gt3=int((z > 3).sum()), n_gt2=int((z > 2).sum())))
Z = np.concatenate(zs)
TA = pd.DataFrame(rows); TA.to_csv(OUT / "tail_audit.csv", index=False)


def tails(z):
    out = dict(n=int(len(z)), mean=float(z.mean()), sd=float(z.std()), skew=float(skew(z)), exkurt=float(kurtosis(z)))
    for t in (2.0, 2.5, 3.0, 3.5, 4.0):
        obs, exp = int((z > t).sum()), float(norm.sf(t) * len(z))
        out[f"gt{t:g}"] = dict(obs=obs, exp=exp, ratio=obs / exp if exp else np.nan,
                               p=float(binomtest(obs, len(z), norm.sf(t)).pvalue))
    zz = (z - z.mean()) / z.std()                  # shape only: the same after rescaling to unit variance
    out["rescaled"] = {f"gt{t:g}": dict(obs=int((zz > t).sum()), exp=float(norm.sf(t) * len(z))) for t in (3.0, 3.5, 4.0)}
    return out


summ["tail_audit_full"] = tails(Z)
print("tail audit, full batches (in-sample model):", json.dumps(summ["tail_audit_full"], default=float)[:600])

# null-only sessions under the prospective model (fitted on the earlier full batch of the same chains)
PFA = RES / "pfa"; zp = []
for sd in sorted(PFA.glob("2026*")):
    info = json.load(open(sd / "session.json"))
    for b in info["batches"]:
        if not (sd / f"{b['name']}_data.npz").exists():
            continue
        Bn = load(sd, b)
        ref = None
        for cd in sorted((RES / "control").glob("2026*")):
            if cd.name >= sd.name:
                continue
            ci = json.load(open(cd / "session.json"))
            if ci["backend"] != Bn["backend"]:
                continue
            for cb in ci["batches"]:
                if (int(cb["N"]) == Bn["N"] and set(cb.get("sets", SETS)) == set(SETS)
                        and [tuple(x) for x in cb["layouts"]] == Bn["layouts"] and (cd / f"{cb['name']}_data.npz").exists()):
                    ref = load(cd, cb)
        if ref is None:
            continue
        Mr = fit_model(ref, np.isin(ref["kind"], SETS) & np.isin(ref["lay"], ref["keep"]), "measured")
        zp.append(z_null(Bn, Mr, "measured"))
if zp:
    summ["tail_audit_nullonly"] = tails(np.concatenate(zp))
    print("tail audit, null-only (prospective model):", json.dumps(summ["tail_audit_nullonly"], default=float)[:600])

# ---------------------------------------------------------------- 3. early-stopping replay on Campaign 2
SP = pd.read_csv(RES / "campaign_sprt.csv")
tmpl = {sd.name: json.load(open(sd / "session.json")).get("template", "1d") for sd in (RES / "campaign").glob("2026*")}
SP["template"] = SP.session.map(tmpl)
c2 = SP[SP.template == "2d"].copy(); c2["sprt_mean"] = 0.5 * (c2.shots_h0 + c2.shots_h1)
summ["sprt_c2"] = dict(n_batches=int(len(c2)), agree_min=float(c2.agree.min()),
                       small=[float(c2[c2.N <= 16].sprt_mean.min()), float(c2[c2.N <= 16].sprt_mean.max())],
                       big=[float(c2[c2.N == 32].sprt_mean.min()), float(c2[c2.N == 32].sprt_mean.max())],
                       dpfa_max=float((c2.pfa_sprt - c2.pfa_fixed).abs().max()), dpd_max=float((c2.pd_sprt - c2.pd_fixed).abs().max()))
print("SPRT, Campaign 2:", summ["sprt_c2"])

PFA_DESIGN = 0.1


def batched(k, S, thr, stages, zstar, rng):
    """A group-sequential rule is applied to one circuit: the cumulative shot totals `stages` are submitted as one job
    each, the trial is stopped at the first stage whose estimate lies at least zstar standard errors from the threshold,
    and the last stage decides p_hat > thr."""
    seq = np.zeros(S, dtype=np.int8); seq[:k] = 1; rng.shuffle(seq)
    for j, n in enumerate(stages):
        ph = seq[:n].mean()
        if j == len(stages) - 1 or abs(ph - thr) >= zstar * np.sqrt(thr * (1 - thr) / n):
            return ph > thr, n


rep_rows = []
RULES = [((250, 1000), 3.0), ((250, 4000), 3.0), ((250, 1000, 4000), 3.0), ((500, 4000), 3.0)]
for B in batches:
    if B["campaign"] != "C2":
        continue
    N, S = B["N"], B["shots"]
    eta = cfar_threshold(N, PFA_DESIGN)
    floor = (B["b_meas"] if B["has_floor"] else (1 - B["f"]) / N)
    for (stages, zstar) in RULES:
        rng = np.random.default_rng(12345)
        agree, used, dec = [], [], {"H0": [], "H1@8dB": []}
        fixed = {"H0": [], "H1@8dB": []}
        for kset in ("H0", "H1@8dB"):
            m = (B["kind"] == kset) & np.isin(B["lay"], B["keep"])
            for p0, l in zip(B["P"][m], B["lay"][m]):
                thr = B["f"][l] * eta + floor[l]
                k = int(round(p0 * S))
                d_, n_ = batched(k, S, thr, stages, zstar, rng)
                fx = p0 > thr
                dec[kset].append(d_); fixed[kset].append(fx); agree.append(d_ == fx); used.append(n_)
        rep_rows.append(dict(session=B["sess"], N=N, loading=B["loading"], rule="+".join(map(str, stages)), zstar=zstar,
                             agree=float(np.mean(agree)), mean_shots=float(np.mean(used)),
                             frac_second=float(np.mean(np.array(used) > stages[0])),
                             frac_last=float(np.mean(np.array(used) == stages[-1])),
                             pfa=float(np.mean(dec["H0"])), pfa_fixed=float(np.mean(fixed["H0"])),
                             pd=float(np.mean(dec["H1@8dB"])), pd_fixed=float(np.mean(fixed["H1@8dB"]))))
REP = pd.DataFrame(rep_rows); REP.to_csv(OUT / "batched_replay.csv", index=False)
bat = {}
for (rule, zstar), g in REP.groupby(["rule", "zstar"]):
    bat[f"{rule}|{zstar:g}"] = dict(agree_min=float(g.agree.min()), agree_mean=float(g.agree.mean()),
                                         shots_small=[float(g[g.N <= 16].mean_shots.min()), float(g[g.N <= 16].mean_shots.max())],
                                         shots_big=[float(g[g.N == 32].mean_shots.min()), float(g[g.N == 32].mean_shots.max())],
                                         frac_second=[float(g.frac_second.min()), float(g.frac_second.max())],
                                         frac_last=[float(g.frac_last.min()), float(g.frac_last.max())],
                                         shots_all_small=float(g[g.N <= 16].mean_shots.mean()), shots_all_big=float(g[g.N == 32].mean_shots.mean()),
                                         dpfa_max=float((g.pfa - g.pfa_fixed).abs().max()), dpd_max=float((g.pd - g.pd_fixed).abs().max()))
    print(f"batched {rule}, z*={zstar}: agree min {g.agree.min():.4f} mean {g.agree.mean():.4f}, shots N<=16 "
          f"{g[g.N <= 16].mean_shots.min():.0f}-{g[g.N <= 16].mean_shots.max():.0f}, N=32 {g[g.N == 32].mean_shots.min():.0f}-"
          f"{g[g.N == 32].mean_shots.max():.0f}, second stage {g.frac_second.min():.2f}-{g.frac_second.max():.2f}, "
          f"last stage {g.frac_last.min():.2f}-{g.frac_last.max():.2f}, |dPfa| max {bat[f'{rule}|{zstar:g}']['dpfa_max']:.3f}, "
          f"|dPd| max {bat[f'{rule}|{zstar:g}']['dpd_max']:.3f}")
summ["batched_c2"] = bat

# ---------------------------------------------------------------- 4. range-error tolerance of the templates
T2 = np.load(RES / "vie" / "templates_2d.npz")


def loss_dr(s, f, dR):
    w = np.abs(s) ** 2
    return -10 * np.log10(np.abs(np.sum(w * np.exp(1j * 4 * np.pi * f * dR / C0))) ** 2 / np.sum(w) ** 2)


rng_tol = {}
for N in (8, 16, 32):
    f = np.linspace(8e9, 12e9, N)
    for name, s in (("2d", T2[f"s{N}"]), ("1d", template(f))):
        rng_tol[f"{name}_{N}"] = dict(dR_1dB_cm=100 * brentq(lambda x: loss_dr(s, f, x) - 1.0, 1e-5, 0.02),
                                      dR_01dB_cm=100 * brentq(lambda x: loss_dr(s, f, x) - 0.1, 1e-6, 0.02))
summ["range_tolerance"] = dict(by_template=rng_tol, resolution_cm=100 * C0 / (2 * 4e9))
print("range tolerance [cm]:", {k: round(v["dR_1dB_cm"], 2) for k, v in rng_tol.items()})

json.dump(summ, open(OUT / "summary.json", "w"), indent=1, default=float)
print("wrote", OUT / "summary.json")
