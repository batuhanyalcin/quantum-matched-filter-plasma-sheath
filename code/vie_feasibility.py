# %% [markdown]
# # Volume-integral templates and their fault-tolerant quantum cost
#
# In the near-term (hardware) setting, the detection template is *loaded*. In the model-based setting, it must be
# *computed*: the radar return of a sheathed vehicle is obtained by solving the Lippmann–Schwinger (volume-integral)
# equation at every radar frequency. In this script,
# 1. a two-dimensional TM volume-integral solver (Richmond discretization, FFT matvecs) is validated against the exact Mie series;
# 2. the change of the stepped-frequency signature of the vehicle caused by the sheath is quantified;
# 3. the absorption bound on $\|A^{-1}\|$ is tested, and $\kappa$, the block-encoding subnormalization $\alpha$ and the
#    GMRES iteration counts are measured versus collision rate, body loss and electrical size;
# 4. an end-to-end fault-tolerant resource estimate is built — QLSA queries (Jennings et al. 2023) × block-encoding
#    T count × amplitude-estimation calls set by the detection-noise law — and compared with the FFT-GMRES classical
#    cost and with Starling-class budgets.

# %%
import sys, json, time, pathlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vie_lib import *

ROOT = HERE.parent
RES, FIG = ROOT / "results" / "vie", ROOT / "figures" / "vie"
RES.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
CFG = dict(f_c=10e9, band=(8e9, 12e9), n_rx=16, cells_per_lambda=20, body_radius=0.05, sheath=0.05,
           fp_peak=10e9, nu=5e9, eps_body=4.0 + 0.4j, solver_eps=1e-2, rho_detect=0.217,
           budgets=(1e7, 1e8, 1e9), t_gate_s=(1e-6, 1e-4), classical_flops=1e13)
SUM = {}
k0c = 2 * np.pi * CFG["f_c"] / C0
print("free-space wavelength at f_c:", round(C0 / CFG["f_c"] * 100, 2), "cm")

# %% [markdown]
# ## 1. Validation against the exact Mie series (homogeneous cylinder, TM)

# %%
R = 0.05; phis = np.linspace(0, np.pi, 19)
val = []
for label, eps in [("lossy dielectric 4+0.4i", 4 + 0.4j), ("overdense plasma (fp=12 GHz, nu=5e9)", plasma_eps(CFG["f_c"], density_from_fp(12e9), 5e9)),
                   ("lossless dielectric 2", 2.0 + 0j)]:
    ref = mie_cylinder_far_field(k0c, R, eps, phis)
    for m in (32, 64, 128):
        X, Y, h = grid(m, 2 * R * 1.05)
        chi = np.where(np.hypot(X, Y) <= R, eps - 1, 0)
        op = VIE2D(k0c, h, m, chi)
        E, it, info = op.solve(plane_wave(X, Y, k0c), tol=1e-8)
        F = far_field(E, chi, X, Y, h, k0c, phis)
        val.append(dict(material=label, eps=str(np.round(eps, 3)), m=m, cells_per_lambda=round(C0 / CFG["f_c"] / h, 1),
                        rel_far_field_error=float(np.linalg.norm(F - ref) / np.linalg.norm(ref)), gmres_iters=it))
        if m == 128 and "plasma" in label:
            F_plot, ref_plot = F, ref
VAL = pd.DataFrame(val); VAL.to_csv(RES / "validation.csv", index=False)
SUM["val_err_128_max"] = float(VAL[VAL.m == 128].rel_far_field_error.max())
fig, ax = plt.subplots(figsize=(5, 3.6))
ax.plot(np.degrees(phis), 20 * np.log10(np.abs(ref_plot)), "k-", label="Mie series (exact)")
ax.plot(np.degrees(phis), 20 * np.log10(np.abs(F_plot)), "o", ms=4, label="VIE, 128x128")
ax.set_xlabel("scattering angle [deg]"); ax.set_ylabel(r"$|F(\phi)|$ [dB]"); ax.set_title("Overdense plasma cylinder, 10 GHz")
ax.legend(); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(FIG / "validation.png", dpi=200); plt.close(fig)
print(VAL.round(4))

# %% [markdown]
# ## 2. The sheath changes the vehicle's radar signature
# Lossy dielectric body (radius 5 cm, $\varepsilon=4+0.4i$) inside a 5 cm Gaussian plasma shell (the one-dimensional profile
# wrapped around the body). Backscatter ($\phi=\pi$) at 16 stepped frequencies, 8–12 GHz. The NMF mismatch between the
# bare-body template and the sheathed one indicates whether the sheath can be ignored by the radar.

# %%
freqs = np.linspace(*CFG["band"], CFG["n_rx"])
def solve_case(f, scale=1.0, tol=1e-6, **kw):
    """The sheathed-body problem is solved at frequency f; (backscatter F, GMRES iterations, operator) is returned."""
    Rt = scale * (CFG["body_radius"] + CFG["sheath"])
    h = C0 / CFG["band"][1] / CFG["cells_per_lambda"]                       # resolve the highest frequency
    m = int(np.ceil(2 * Rt * 1.02 / h))
    X, Y, h = grid(m, m * h)
    p = dict(body_radius=scale * CFG["body_radius"], sheath=scale * CFG["sheath"], fp_peak=CFG["fp_peak"],
             nu=CFG["nu"], eps_body=CFG["eps_body"]); p.update(kw)
    chi = sheathed_body(X, Y, f, **p)
    k0 = 2 * np.pi * f / C0
    op = VIE2D(k0, h, m, chi)
    E, it, info = op.solve(plane_wave(X, Y, k0), tol=tol)
    return far_field(E, chi, X, Y, h, k0, [np.pi])[0], it, op

sig = {}
for name, kw in [("bare body", dict(fp_peak=1.0)), ("sheath fp=8 GHz", dict(fp_peak=8e9)),
                 ("sheath fp=10 GHz (nominal)", dict()), ("sheath fp=12 GHz", dict(fp_peak=12e9))]:
    out = [solve_case(f, **kw) for f in freqs]
    sig[name] = (np.array([o[0] for o in out]), [o[1] for o in out])
nom = sig["sheath fp=10 GHz (nominal)"][0]
def mismatch_db(a, b):
    return float(10 * np.log10(abs(np.vdot(a, b)) ** 2 / (np.vdot(a, a).real * np.vdot(b, b).real)))
SIG = pd.DataFrame([dict(case=k, mismatch_vs_nominal_db=mismatch_db(v[0], nom), mean_gmres_iters=np.mean(v[1]),
                         rcs_mean_db=float(np.mean(20 * np.log10(np.abs(v[0]))))) for k, v in sig.items()])
SIG.to_csv(RES / "signatures.csv", index=False)
SUM["bare_vs_sheath_mismatch_db"] = float(SIG.set_index("case").loc["bare body", "mismatch_vs_nominal_db"])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for k, v in sig.items():
    ax[0].plot(freqs / 1e9, 20 * np.log10(np.abs(v[0])), "o-", ms=3, label=k)
    ax[1].plot(freqs / 1e9, np.unwrap(np.angle(v[0])), "o-", ms=3, label=k)
ax[0].set_ylabel(r"backscatter $|F(\pi)|$ [dB]"); ax[1].set_ylabel("phase [rad]")
for a in ax: a.set_xlabel("frequency [GHz]"); a.grid(alpha=0.3)
ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(FIG / "signatures.png", dpi=200); plt.close(fig)
print(SIG.round(2))

# %% [markdown]
# ## 3. Conditioning
# **Absorption bound on the inverse.** Let $S$ be the scatterer and $j=\chi E$ on $S$, and assume
# $\operatorname{Im}K\succeq 0$ (energy is removed by radiation) and $\gamma=\min_S \operatorname{Im}\chi/|\chi|^2>0$. Then
# $\|A^{-1}\|\le 1+\|K\|/\gamma$. For a collisional plasma, $\operatorname{Im}\chi/|\chi|^2=\nu\omega/\omega_p^2$, so the bound is set
# by the collision frequency relative to the peak density; it is lost for a lossless region ($\gamma=0$).
# In 3a, the hypothesis and the bound are checked with dense matrices; in 3b, the quantity that sets the cost of a quantum
# solver, $\kappa_{\rm eff}=\alpha\|A^{-1}\|$, is measured, where $\alpha=1+\max|\hat K|\max|\chi|$ is the subnormalization
# of the FFT block encoding.

# %%
m = 30; X, Y, h = grid(m, 0.21)
dense_rows = []
for nu, eb in [(1e9, 4 + 0.4j), (5e9, 4 + 0.4j), (2e10, 4 + 0.4j), (5e10, 4 + 0.4j),
               (5e9, 4 + 0.2j), (5e9, 4 + 0.1j), (5e9, 4 + 0.04j), (5e9, 4 + 0.01j), (5e9, 4 + 0j)]:
    chi = sheathed_body(X, Y, CFG["f_c"], nu=nu, eps_body=eb); op = VIE2D(k0c, h, m, chi)
    Ad = op.dense(); sv = np.linalg.svd(Ad, compute_uv=False)
    # explicit K, used to test the hypothesis Im K >= 0 and to obtain ||K||_2
    Kfull = np.empty((m * m, m * m), dtype=complex); e = np.zeros(m * m, dtype=complex)
    for j in range(m * m):
        e[:] = 0; e[j] = 1; Kfull[:, j] = op.K(e)
    lam_min = float(np.linalg.eigvalsh((Kfull - Kfull.conj().T) / 2j).min())
    kn = float(np.linalg.norm(Kfull, 2))
    dense_rows.append(dict(nu=nu, eps_body=str(eb), gamma=absorption_gamma(chi), inv_norm=1 / sv[-1],
                           bound=inverse_norm_bound(op, kn), kappa=sv[0] / sv[-1], alpha=op.subnormalization(),
                           kappa_eff=op.subnormalization() / sv[-1], min_eig_ImK=lam_min))
DENSE = pd.DataFrame(dense_rows); DENSE.to_csv(RES / "conditioning_dense.csv", index=False)
SUM["ImK_min_eig"] = float(DENSE.min_eig_ImK.min())
SUM["bound_ratio_max"] = float((DENSE.bound / DENSE.inv_norm).replace(np.inf, np.nan).max())
SUM["bound_ratio_min"] = float((DENSE.bound / DENSE.inv_norm).replace(np.inf, np.nan).min())
SUM["inv_norm_lossless"] = float(DENSE[DENSE.eps_body == "(4+0j)"].inv_norm.iloc[0])
SUM["inv_norm_lossy"] = float(DENSE[(DENSE.eps_body == "(4+0.4j)") & (DENSE.nu == 5e9)].inv_norm.iloc[0])
print(DENSE.round(4))

# %%
sizes = (0.5, 1.0, 1.5)       # 1.5 -> ~60k unknowns per frequency; 2.0 (~107k) exceeds a 2-hour budget on 2 CPUs
RECOMPUTE_SCALING = False      # True: kappa is re-estimated at every size (about 1 h); False: results/vie/conditioning_scaling.csv is reused
mf_rows = []
cache = RES / "conditioning_scaling.csv"
for sc in (sizes if (RECOMPUTE_SCALING or not cache.exists()) else []):
    for f in (CFG["band"][0], CFG["f_c"], CFG["band"][1]):
        t0 = time.time()
        _, it, op = solve_case(f, scale=sc)
        kap, smax, smin = estimate_kappa(op, n_iter=10, tol=1e-7)
        a = op.subnormalization()
        mf_rows.append(dict(scale=sc, f_GHz=f / 1e9, kR=2 * np.pi * f / C0 * sc * (CFG["body_radius"] + CFG["sheath"]),
                            m=op.m, M=op.m ** 2, gmres_iters=it, sigma_max=smax, sigma_min=smin, kappa=kap, alpha=a,
                            kappa_eff=a / smin, seconds=time.time() - t0))
        print(mf_rows[-1])
if mf_rows:
    MF = pd.DataFrame(mf_rows); MF.to_csv(cache, index=False)
else:
    MF = pd.read_csv(cache); print("loaded cached kappa estimates from", cache)
print(MF.round(3))

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
d = DENSE[np.isfinite(DENSE.bound)]
ax[0].loglog(d.gamma, d.inv_norm, "o", label=r"$\|A^{-1}\|$ (dense SVD)")
ax[0].loglog(d.gamma, d.bound, "s", label=r"bound $1+\|K\|/\gamma$")
ax[0].axhline(SUM["inv_norm_lossless"], ls=":", c="C3", label=r"lossless body ($\gamma=0$)")
ax[0].set_xlabel(r"$\gamma=\min_S \mathrm{Im}\,\chi/|\chi|^2$"); ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3)
ax[0].set_title("Absorption bounds the inverse")
for f, g in MF.groupby("f_GHz"):
    ax[1].loglog(g.kR, g.kappa_eff, "o-", label=rf"$\kappa_{{\rm eff}}$, {f:g} GHz")
    ax[1].loglog(g.kR, g.gmres_iters, "s--", label=f"GMRES iters, {f:g} GHz")
ax[1].set_xlabel(r"electrical size $k_0 R_{\rm total}$"); ax[1].legend(fontsize=6); ax[1].grid(alpha=0.3)
ax[1].set_title("Growth with target size")
fig.tight_layout(); fig.savefig(FIG / "conditioning.png", dpi=200); plt.close(fig)

# %% [markdown]
# ## 4. End-to-end fault-tolerant cost versus classical cost
# Per detection decision against one hypothesis, the following are costed:
# * **one** block-diagonal QLSA over all $N_{rx}$ frequencies (frequency register of $\log_2 N_{rx}$ qubits; $\kappa_{\rm eff}$ = worst frequency);
# * $Q(\kappa_{\rm eff},\epsilon)$ block-encoding queries (Jennings et al. 2023, Thm. 1), each costing $C_{BE}$ T gates
#   (two two-dimensional QFTs, Green's-symbol and field arithmetic oracles, angle maps, LCU);
# * the template overlap $\langle\Phi_r|E\rangle$ (and the template norm), estimated by amplitude estimation to the precision
#   allowed by the detection-noise law ($\rho=0.217\Rightarrow 0.1$ dB): $N_{AE}=2\pi\sqrt{N_{rx}}/\rho$ calls of the whole solver.
# The classical comparator is FFT-GMRES with the measured iteration counts, one solve per frequency.
# The projection efficiency, the solver precision and the measured classical time are folded in by vie_cost_projection.py.

# %%
def quantum_cost(m, kappa_eff, n_rx=CFG["n_rx"], eps=CFG["solver_eps"], rho=CFG["rho_detect"], oracle_scale=1.0):
    n_space = int(np.ceil(np.log2((2 * m) ** 2)))
    c_be = oracle_scale * block_encoding_T(n_space)
    q = qlsa_queries(kappa_eff, eps)
    n_ae = amplitude_estimation_calls(n_rx, rho)
    c_obs = 2 * c_be                                                  # prepare |Phi_r> and |b> (arithmetic + phases)
    # rough logical-qubit count: space + frequency registers, six 16-bit arithmetic registers, ~10 QLSA/LCU ancillas
    return dict(n_space=n_space, logical_qubits_est=n_space + int(np.log2(n_rx)) + 6 * 16 + 10,
                T_per_query=c_be, qlsa_queries=q, ae_calls=n_ae, T_total=n_ae * (q * c_be + c_obs))

cost_rows = []
for sc, g in MF.groupby("scale"):
    worst = g.loc[g.kappa_eff.idxmax()]
    qc = quantum_cost(int(worst.m), worst.kappa_eff)
    cflops = sum(classical_fft_gmres_flops(int(r.m), int(r.gmres_iters)) for _, r in g.iterrows()) * CFG["n_rx"] / len(g)
    cost_rows.append(dict(scale=sc, kR_fc=float(g[g.f_GHz == CFG["f_c"] / 1e9].kR.iloc[0]), m=int(worst.m),
                          kappa_eff=worst.kappa_eff, **qc, classical_flops=cflops,
                          classical_seconds=cflops / CFG["classical_flops"],
                          quantum_seconds_fast=qc["T_total"] * CFG["t_gate_s"][0],
                          quantum_seconds_slow=qc["T_total"] * CFG["t_gate_s"][1]))
COST = pd.DataFrame(cost_rows); COST.to_csv(RES / "resource_estimate.csv", index=False)
print(COST.round(3))

# %%
# Extrapolation with power-law fits in electrical size: kappa_eff ~ (kR)^a, GMRES iterations ~ (kR)^b, grid m ~ kR.
fit = MF[MF.f_GHz == CFG["f_c"] / 1e9]
a_k, c_k = np.polyfit(np.log(fit.kR), np.log(fit.kappa_eff), 1)
a_i, c_i = np.polyfit(np.log(fit.kR), np.log(fit.gmres_iters), 1)
m_per_kR = float(np.mean(fit.m / fit.kR))
kR_ext = np.logspace(np.log10(fit.kR.min()), 5, 60)
ext = []
for kr in kR_ext:
    mm = int(m_per_kR * kr); kap = float(np.exp(c_k) * kr ** a_k); it = float(np.exp(c_i) * kr ** a_i)
    qc = quantum_cost(mm, kap)
    ext.append(dict(kR=kr, m=mm, kappa_eff=kap, iters=it, T_total=qc["T_total"],
                    classical_s=classical_fft_gmres_flops(mm, it) * CFG["n_rx"] / CFG["classical_flops"],
                    quantum_s_fast=qc["T_total"] * CFG["t_gate_s"][0], quantum_s_slow=qc["T_total"] * CFG["t_gate_s"][1]))
EXT = pd.DataFrame(ext); EXT.to_csv(RES / "extrapolation.csv", index=False)
cross = EXT[EXT.classical_s > EXT.quantum_s_fast]
SUM.update(kappa_exponent=float(a_k), iters_exponent=float(a_i),
           crossover_kR_fast=float(cross.kR.iloc[0]) if len(cross) else None,
           T_total_nominal=float(COST[COST.scale == 1.0].T_total.iloc[0]),
           T_per_query_nominal=float(COST[COST.scale == 1.0].T_per_query.iloc[0]),
           qlsa_queries_nominal=float(COST[COST.scale == 1.0].qlsa_queries.iloc[0]),
           ae_calls=float(COST.ae_calls.iloc[0]),
           kappa_eff_nominal=float(COST[COST.scale == 1.0].kappa_eff.iloc[0]),
           classical_seconds_nominal=float(COST[COST.scale == 1.0].classical_seconds.iloc[0]))
# ratio of the nominal-size cost to a 1e8-T budget
SUM["budget_gap_nominal"] = SUM["T_total_nominal"] / 1e8
print("kappa_eff ~ (kR)^%.2f, GMRES iterations ~ (kR)^%.2f" % (a_k, a_i))
print("crossover electrical size (1 us per logical T, 1e13 flop/s classical):", SUM["crossover_kR_fast"])

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].loglog(EXT.kR, EXT.T_total, "-", label="quantum, extrapolated")
ax[0].loglog(COST.kR_fc, COST.T_total, "o", label="quantum, measured $\\kappa_{\\rm eff}$")
for b, ls in zip(CFG["budgets"], (":", "--", "-.")):
    ax[0].axhline(b, c="gray", ls=ls); ax[0].text(EXT.kR.min() * 1.1, b * 1.3, f"{b:.0e} T", fontsize=7)
ax[0].set_xlabel(r"electrical size $k_0R$"); ax[0].set_ylabel("T gates per detection decision"); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=7)
ax[0].set_title("Starling-class budgets")
ax[1].loglog(EXT.kR, EXT.classical_s, "k-", label="classical FFT-GMRES (1e13 flop/s)")
ax[1].fill_between(EXT.kR, EXT.quantum_s_fast, EXT.quantum_s_slow, alpha=0.3, label="quantum (1-100 us per T)")
ax[1].set_xlabel(r"electrical size $k_0R$"); ax[1].set_ylabel("seconds per decision"); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=7)
ax[1].set_title("Runtime")
fig.tight_layout(); fig.savefig(FIG / "feasibility_base.png", dpi=200); plt.close(fig)

# %%
# Sensitivity: change of the nominal-size cost under each lever
base = COST[COST.scale == 1.0].iloc[0]
sens = []
for name, kw, kap in [("baseline", {}, base.kappa_eff),
                      ("10x cheaper oracles", dict(oracle_scale=0.1), base.kappa_eff),
                      ("perfect preconditioner (kappa_eff = 10)", {}, 10.0),
                      ("relaxed detection precision (rho = 1, ~1.5 dB)", dict(rho=1.0), base.kappa_eff),
                      ("all three", dict(oracle_scale=0.1, rho=1.0), 10.0)]:
    sens.append(dict(lever=name, T_total=quantum_cost(int(base.m), kap, **kw)["T_total"]))
SENS = pd.DataFrame(sens); SENS["vs_1e8_budget"] = SENS.T_total / 1e8
SENS.to_csv(RES / "sensitivity.csv", index=False)
SUM["T_all_levers"] = float(SENS.iloc[-1].T_total)
json.dump(SUM, open(RES / "summary_vie.json", "w"), indent=2, default=float)
SENS
