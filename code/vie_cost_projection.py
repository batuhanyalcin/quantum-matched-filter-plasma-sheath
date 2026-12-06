"""Far-field projection efficiency eta, solver precision and measured classical time in the fault-tolerant cost.

In the base cost model (vie_feasibility.py), a factor 2 is allowed for the template norm in the amplitude-estimation count,
N_AE = 2 pi sqrt(N_rx)/rho. In a circuit, the QLSA returns the normalized field |E_k>; the template entry
s_k = c_k <u_k|E_k> is obtained by projection onto the backscatter vector u_k, and equalization of the 16 frequencies
leaves the overlap amplitude <r|s>/G with G = max_k |c_k| ||u_k|| ||E_k|| / ||s|| = 1/eta (vie_projection_eta.py). The
factor 2 is therefore replaced by 1/eta, and every T count is scaled by F = 1/(2 eta). eta is computed at three sizes and
extrapolated as a power law.

  * QLSA queries: Theorem 1 of Jennings et al. (vie_lib.qlsa_queries, expected count including the success probability) is
    evaluated at the precision required for detection, eps = 1e-2 * eta; the bound Q = 837 kappa stated for eps = 1e-10 is
    reported for reference. The query count is dominated by the log(2 kappa + 3) term, so that the precision has a minor
    effect.
  * Amplitude estimation: the worst-case error pi/M of Brassard et al. (not pi/(2M)) doubles the iteration count, and each
    Grover iterate applies the state preparation and its inverse, i.e. two solver calls: AE_FIX = 4.
  * The equalization norms ||E_k|| and the coherent (purified) form of the randomized solver are not costed, so that the
    estimates are biased in favour of the quantum route.
  * Classical comparator: the measured wall-clock time of the 16 FFT-GMRES solves (classical_timing.py) is used at the
    computed sizes; the extrapolated classical curve is the flop model rescaled to these measurements.

results/vie/{resource_estimate,extrapolation,sensitivity}.csv, farfield_projection.json and summary_vie.json are read;
*_eta.csv files are written, summary_vie.json is updated and figures/vie/feasibility.png is drawn.
"""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results" / "vie", ROOT / "figures" / "vie"
from vie_lib import qlsa_queries
AE_FIX = 4.0                                     # Brassard error bound (x2) and two solver calls per Grover iterate (x2)
Q_837 = lambda kappa: 837.0 * np.asarray(kappa, dtype=float)    # bound of Jennings et al. stated for eps = 1e-10 (reference)
EPS_REL = 1e-2                                                  # solver precision = EPS_REL * eta (required for detection)
Q_REQ = lambda kappa, eta_: qlsa_queries(np.asarray(kappa, dtype=float), EPS_REL * np.asarray(eta_, dtype=float))
ETA = json.load(open(RES / "farfield_projection.json"))
kr = np.array([v["k0R"] for v in ETA.values()]); eta = np.array([v["eta"] for v in ETA.values()])
b_eta, a_eta = np.polyfit(np.log(kr), np.log(eta), 1)
eta_of = lambda x: np.exp(a_eta) * np.asarray(x) ** b_eta
F = lambda x: 1.0 / (2.0 * eta_of(x))            # replaces the factor-2 allowance of the base model

COST = pd.read_csv(RES / "resource_estimate.csv")
COST["eta"] = [ETA[str(s)]["eta"] if str(s) in ETA else float(eta_of(k)) for s, k in zip(COST.scale, COST.kR_fc)]
COST["ae_calls_eta"] = COST.ae_calls / 2 / COST.eta * AE_FIX
COST["qlsa_queries_837kappa"] = Q_837(COST.kappa_eff)
COST["eps_req"] = EPS_REL * COST.eta
COST["qlsa_queries_req"] = Q_REQ(COST.kappa_eff, COST.eta)
COST["T_total_eta"] = COST.ae_calls_eta * (COST.qlsa_queries_req + 2) * COST.T_per_query
COST["T_total_noeta"] = COST.ae_calls / 2 * AE_FIX * (COST.qlsa_queries_req + 2) * COST.T_per_query
_tm = RES / "classical_timing.json"
TIMING = json.load(open(_tm)) if _tm.exists() else None
if TIMING:
    _per = {round(r["scale"], 3): r["seconds"] for r in TIMING["per_decision"]}
    COST["classical_seconds_measured"] = [_per.get(round(x, 3), np.nan) for x in COST.scale]
    COST["flop_rate_effective"] = COST.classical_flops / COST.classical_seconds_measured
else:
    COST["classical_seconds_measured"] = np.nan; COST["flop_rate_effective"] = np.nan
for c in ("quantum_seconds_fast", "quantum_seconds_slow"):
    COST[c + "_eta"] = COST[c] * COST.T_total_eta / COST.T_total
COST.to_csv(RES / "resource_estimate_eta.csv", index=False)

EXT = pd.read_csv(RES / "extrapolation.csv")
_qbase = qlsa_queries(EXT.kappa_eff, 1e-2)
_fix = AE_FIX * (Q_REQ(EXT.kappa_eff, eta_of(EXT.kR)) + 2) / (_qbase + 2)   # queries at eps = 1e-2 eta, corrected AE count
for c in ("T_total", "quantum_s_fast", "quantum_s_slow"):
    EXT[c + "_eta"] = EXT[c] * F(EXT.kR) * _fix
EXT["T_total_noeta"] = EXT.T_total * _fix                       # same model without the projection factor 1/eta
_rate = float(np.nanmedian(COST.flop_rate_effective)) if COST.flop_rate_effective.notna().any() else np.nan
if np.isfinite(_rate):                                          # flop model rescaled to the measured wall-clock time
    EXT["classical_s_flop_model"] = EXT.classical_s
    EXT["classical_s"] = EXT.classical_s * 1e13 / _rate
EXT.to_csv(RES / "extrapolation_eta.csv", index=False)
cross = EXT[EXT.classical_s > EXT.quantum_s_fast_eta]

SENS = pd.read_csv(RES / "sensitivity.csv")
nom = COST[COST.scale == 1.0].iloc[0]
_kap = np.where(SENS.lever.str.contains("preconditioner|all three"), 10.0, nom.kappa_eff)
SENS["T_total_eta"] = [T_ / 2 / nom.eta * AE_FIX * (float(Q_REQ(k_, nom.eta)) + 2) / (float(qlsa_queries(k_, 1e-2)) + 2)
                       for k_, T_ in zip(_kap, SENS.T_total)]
SENS["vs_1e8_budget_eta"] = SENS.T_total_eta / 1e8
SENS.to_csv(RES / "sensitivity_eta.csv", index=False)

S = json.load(open(RES / "summary_vie.json"))
S.update(eta_nominal=float(nom.eta), eta_exponent=float(b_eta),
         eta_by_kR={f"{k:.1f}": float(e) for k, e in zip(kr, eta)},
         ae_calls_eta_nominal=float(nom.ae_calls_eta),
         T_total_nominal_eta=float(nom.T_total_eta), T_total_nominal_noeta=float(nom.T_total_noeta),
         qlsa_queries_837kappa_nominal=float(nom.qlsa_queries_837kappa), ae_fix=AE_FIX, budget_gap_nominal_eta=float(nom.T_total_eta / 1e8),
         qlsa_queries_req_nominal=float(nom.qlsa_queries_req), eps_req_nominal=float(nom.eps_req),
         qlsa_queries_1e10_nominal=float(qlsa_queries(nom.kappa_eff, 1e-10)),
         classical_seconds_measured_nominal=float(nom.classical_seconds_measured),
         classical_timing_machine=(TIMING or {}).get("machine"), flop_rate_effective=_rate,
         T_all_levers_eta=float(SENS.iloc[-1].T_total_eta),
         crossover_kR_fast_eta=float(cross.kR.iloc[0]) if len(cross) else None)
json.dump(S, open(RES / "summary_vie.json", "w"), indent=2, default=float)
print({k: S[k] for k in ("eta_nominal", "eta_exponent", "ae_calls_eta_nominal", "T_total_nominal_eta",
                         "budget_gap_nominal_eta", "T_all_levers_eta", "crossover_kR_fast_eta")})

import plot_style as ps
ps.apply()
fig, ax = plt.subplots(1, 2, figsize=ps.COL)
E2 = EXT[EXT.kR <= 300]                              # no conclusion is drawn beyond k0R ~ 200
kmax = COST.kR_fc.max(); ins, ext = E2[E2.kR <= kmax * 1.001], E2[E2.kR >= kmax * 0.999]
ax[0].loglog(ins.kR, ins.T_total_eta, "-", c="C0", label="with $1/\\eta$")
ax[0].loglog(ext.kR, ext.T_total_eta, "--", c="C0", alpha=0.6, label="extrapolated")
ax[0].loglog(ins.kR, ins.T_total_noeta, "-", c="C2", lw=1.2, label="without $1/\\eta$")
ax[0].loglog(ext.kR, ext.T_total_noeta, "--", c="C2", lw=1.2, alpha=0.6)
ax[0].loglog(COST.kR_fc, COST.T_total_eta, "o", c="C1", label="computed")
for b, ls in zip((1e7, 1e8, 1e9), (":", "--", "-.")):
    ax[0].axhline(b, c="gray", ls=ls, lw=1.0)
ax[0].text(E2.kR.max() / 1.2, 3e9, "budgets $10^7$-$10^9$", fontsize=12, ha="right", va="bottom", color="gray")
ax[0].set_xlabel(r"$k_0R$"); ax[0].set_ylabel("T gates per decision")
ax[0].grid(alpha=0.3); ax[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=11, frameon=False,
             columnspacing=0.6, handlelength=1.4, handletextpad=0.3)
ax[1].loglog(E2.kR, E2.classical_s, "k-", label="FFT-GMRES, no precond.")
if COST.classical_seconds_measured.notna().any():
    ax[1].loglog(COST.kR_fc, COST.classical_seconds_measured, "ko", ms=4)
ax[1].fill_between(E2.kR, E2.quantum_s_fast_eta, E2.quantum_s_slow_eta, alpha=0.3, label="quantum, 1-100 $\\mu$s/T")
ax[1].axvspan(kmax, E2.kR.max(), color="gray", alpha=0.12, lw=0)
ax[1].text(kmax * 1.15, ax[1].get_ylim()[0] * 30, "extrapolated", fontsize=12, color="gray")
ax[1].set_xlabel(r"$k_0R$"); ax[1].set_ylabel("seconds per decision"); ax[1].grid(alpha=0.3)
ax[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, fontsize=11, frameon=False, handlelength=1.4, handletextpad=0.4)
fig.tight_layout(w_pad=0.6); fig.savefig(FIG / "feasibility.png")
print("saved", FIG / "feasibility.png")
