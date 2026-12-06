# %% [markdown]
# # Quantum matched filtering through a plasma sheath: noise robustness, sequential detection, sheath uncertainty and
# # approximate loading (simulation)
#
# The all-zeros probability of a load/unload circuit equals the normalized matched filter (NMF) statistic $T$
# (sim_baseline.py). In this script, the conditions under which a quantum detector remains robust are examined:
#
# 1. **Noise-robustness theory.** The ROC is left unchanged by a monotone affine noise map. Signal-independent error costs
#    $\approx 5\log_{10}(1+\rho^2)$ dB, with $\rho^2=\mathrm{Var}(\hat T-T\mid H_0)/\sigma_T^2$; signal-proportional error
#    (fidelity dispersion) and non-affine readout bias cost more. The law is tested by synthetic injection and then on the
#    noise model, with circuits forced onto 12 different physical qubit chains, with and without M3 readout mitigation.
# 2. **Sequential detection.** The $P_D$ of the fixed-shot detector is reached by a Wald SPRT on the shot stream with far
#    fewer shots.
# 3. **Sheath-uncertainty detectors.** A principal-template and a matched-subspace detector are built from an ensemble of
#    sheaths, with an exact CFAR threshold and a one-circuit quantum implementation.
# 4. **Approximate loading.** Schmidt-truncated loading of the template and/or the data: gates saved versus dB lost.
#
# Shared code is collected in `qmf_lib.py`. The hardware campaign in which these predictions are tested on
# `ibm_rensselaer` is `hw_campaign.py`; its output is analysed in section 5 when present (the full analysis is in
# `hw_analysis.py`).

# %%
import sys, json, time, pathlib, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mthree
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import SamplerV2
from qiskit_ibm_runtime.fake_provider import FakeSherbrooke, FakeNighthawk, FakePittsburgh, FakeFez
warnings.filterwarnings("ignore", category=DeprecationWarning)
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qmf_lib import *

ROOT = HERE.parent
RES, FIG = ROOT / "results" / "simulation", ROOT / "figures" / "simulation"
RES.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)

CFG = dict(seed=2027, N=8, pfa=0.1, shots=4000, n_cal=8,
           n_synth=20000,          # trials per hypothesis, synthetic tests (section 1a)
           n_layout=800,           # trials per hypothesis set, layout experiment (section 1b)
           n_layouts=12,           # number of physical qubit chains used
           layout_quantile=0.9,    # chains taken from the best up to this quantile of error score (pathological outliers excluded)
           n_sheath_train=1500, n_sheath_test=300,
           n_quantum_msd=300, n_approx=300)
rng = np.random.default_rng(CFG["seed"])
N = CFG["N"]; freqs = np.linspace(8e9, 12e9, N); s = template(freqs)       # nominal sheath
eta = cfar_threshold(N, CFG["pfa"]); sT = null_sigma(N)
grid = np.arange(-6, 16.01, 0.25)
CURVE = pd_curve(s, grid, lambda R: nmf(R, s), eta, rng)                 # exact Pd(SNR) at the CFAR threshold

def auc_curve(sv, stat, rng, n=20000):
    """Exact AUC of a statistic versus SNR (noise-only reference drawn once)."""
    t0 = stat(draw_returns(sv, n, 0, False, rng))
    return np.array([auc(t0, stat(draw_returns(sv, n, x, True, rng))) for x in grid])
AUC_CURVE = auc_curve(s, lambda R: nmf(R, s), rng)
fake = FakeNighthawk()        # digital twin of ibm_rensselaer (Nighthawk r1, 120 qubits, CZ): the main fake tier
STRESS = FakeSherbrooke()     # noisier 127-qubit Eagle r3 model: a stress case for the noise theory
SUMMARY = {}
print(f"N={N}, eta={eta:.4f}, sigma_T={sT:.4f}, f*(S={CFG['shots']})={f_star(N, CFG['shots']):.4f}")

def loss_db(pd_tier, pd_exact, curve=None):
    """Paired equivalent-SNR loss (dB) from detection probabilities at P_FA = 0.1."""
    c = CURVE if curve is None else curve
    return float(snr_equivalent(pd_exact, c, grid) - snr_equivalent(pd_tier, c, grid))

def loss_auc_db(auc_tier, auc_exact, curve=None):
    """Paired equivalent-SNR loss (dB) from AUCs: much less noisy than the P_D version for a few hundred trials."""
    c = AUC_CURVE if curve is None else curve
    return float(snr_equivalent(auc_exact, c, grid) - snr_equivalent(auc_tier, c, grid))

# %% [markdown]
# ## 1a. Theory check by synthetic noise injection
# Exact NMF values are corrupted by three error mechanisms, then affinely corrected:
# * **shot** — $\hat P_0\sim\mathrm{Bin}(S, fT+(1-f)/N)/S$ with a fixed $f$ (signal-independent after correction);
# * **additive** — $\hat T = T + \epsilon$, $\epsilon\sim\mathcal N(0,(c\,\sigma_T)^2)$ (a stand-in for readout bias);
# * **dispersion** — every circuit has its own fidelity $f_i\sim\mathcal N(\bar f,(\sigma_f)^2)$ but is corrected with $\bar f$
#   (the error is $\propto(T-1/N)$, so it grows with the signal).

# %%
def inject(T, mech, par, rng):
    if mech == "shot":
        P = rng.binomial(CFG["shots"], par * T + (1 - par) / N) / CFG["shots"]
        return affine_correct(P, par, N)
    if mech == "additive":
        return T + rng.normal(0, par * sT, len(T))
    fbar = 0.8                                                     # dispersion: par = sigma_f / fbar
    fi = np.clip(rng.normal(fbar, par * fbar, len(T)), 0.05, 1.0)
    return affine_correct(fi * T + (1 - fi) / N, fbar, N)

synth = []
for snr in (4.0, 8.0):
    T0 = nmf(draw_returns(s, CFG["n_synth"], 0, False, rng), s)
    T1 = nmf(draw_returns(s, CFG["n_synth"], snr, True, rng), s)
    pd_exact = pd_at_pfa(T0, T1, CFG["pfa"])
    for mech, pars in [("shot", [0.5, 0.2, 0.1, 0.06, 0.04, 0.03]),
                       ("additive", [0.25, 0.5, 1.0, 1.5, 2.0]),
                       ("dispersion", [0.1, 0.25, 0.5, 0.75, 1.0])]:
        for p in pars:
            A, B = inject(T0, mech, p, rng), inject(T1, mech, p, rng)
            r2 = rho2_h0(A, T0, N)
            synth.append(dict(snr_db=snr, mechanism=mech, param=p, rho2=r2,
                              measured_loss_db=loss_db(pd_at_pfa(A, B, CFG["pfa"]), pd_exact),
                              predicted_loss_db=float(predicted_loss_db(r2))))
SYNTH = pd.DataFrame(synth)
SYNTH.to_csv(RES / "synthetic_injection.csv", index=False)
indep = SYNTH[SYNTH.mechanism != "dispersion"]
SUMMARY["law_max_abs_err_db"] = float((indep.measured_loss_db - indep.predicted_loss_db).abs().max())
SUMMARY["law_max_loss_tested_db"] = float(indep.measured_loss_db.max())
print("signal-independent mechanisms: max |measured - 5log10(1+rho^2)| =",
      round(SUMMARY["law_max_abs_err_db"], 2), "dB over losses up to", round(SUMMARY["law_max_loss_tested_db"], 2), "dB")
print(SYNTH.round(3))

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
r = np.logspace(-2.5, 0.8, 100)
for a, snr in zip(ax, (4.0, 8.0)):
    a.plot(r, predicted_loss_db(r), "k-", lw=1, label=r"$5\log_{10}(1+\rho^2)$")
    for mech, mk in [("shot", "o"), ("additive", "s"), ("dispersion", "^")]:
        d = SYNTH[(SYNTH.snr_db == snr) & (SYNTH.mechanism == mech)]
        a.plot(d.rho2, d.measured_loss_db, mk, label=mech)
    a.set_xscale("log"); a.set_xlabel(r"$\rho^2=\mathrm{Var}(\hat T-T\,|\,H_0)/\sigma_T^2$"); a.set_title(f"SNR = {snr:g} dB")
    a.grid(alpha=0.3)
ax[0].set_ylabel("detection loss [dB]"); ax[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "noise_law.png", dpi=200); plt.close(fig)

# %% [markdown]
# ## 1b. Noise-model validation with forced layouts
# Each circuit is placed on one of 12 linear 3-qubit chains that span the error range of the device (best chain up to the
# 90th percentile of error score, so that pathological outliers such as a qubit with 20% readout error are excluded); the
# fidelity and readout error therefore differ from circuit to circuit. Global and per-layout calibration, and raw counts and
# M3 readout-mitigated quasi-probabilities, are compared on two device models: FakeNighthawk (twin of `ibm_rensselaer`)
# and the noisier FakeSherbrooke (Eagle r3) as a stress case.

# %%
def run_layout_experiment(dev, rng, quantile=None):
    """Forced-layout batch on one device model; the raw and M3 all-zeros probabilities and the bookkeeping are returned."""
    chains = three_qubit_chains(dev)
    top = int((CFG["layout_quantile"] if quantile is None else quantile) * (len(chains) - 1))
    pick = np.linspace(0, top, CFG["n_layouts"]).astype(int)
    lay, score = [chains[i][1] for i in pick], [chains[i][0] for i in pick]
    M = CFG["n_layout"]
    sets = {"H0": draw_returns(s, M, 0, False, rng), "H1@4dB": draw_returns(s, M, 4, True, rng),
            "H1@8dB": draw_returns(s, M, 8, True, rng)}
    circ, meta = [], []
    for k, R in sets.items():
        for i in range(M):
            l = int(rng.integers(len(lay))); circ.append((overlap_circuit(R[i], s), l)); meta.append((k, i, l))
    for l in range(len(lay)):
        for j in range(CFG["n_cal"]):
            circ.append((overlap_circuit(s, s), l)); meta.append(("CAL", j, l))
    pms = [generate_preset_pass_manager(optimization_level=3, backend=dev, initial_layout=list(x),
                                        seed_transpiler=CFG["seed"]) for x in lay]
    isa = [pms[l].run(c) for c, l in circ]
    smp = SamplerV2(mode=dev); smp.options.simulator.seed_simulator = CFG["seed"]
    t0 = time.time(); res = smp.run(isa, shots=CFG["shots"]).result()
    print(f"{dev.name}: {len(isa)} circuits on {len(lay)} layouts, mean 2q gates "
          f"{np.mean([two_qubit_count(c) for c in isa]):.1f}, ran in {time.time()-t0:.0f}s")
    counts = [p.data.meas.get_counts() for p in res]
    m3 = mthree.M3Mitigation(dev)
    m3.cals_from_system(sorted({q for x in lay for q in x}), shots=CFG["shots"])
    maps = [mthree.utils.final_measurement_mapping(c) for c in isa]
    P = {"raw": np.array([c.get("0" * 3, 0) / CFG["shots"] for c in counts]),
         "M3": np.array([m3.apply_correction(c, mp).get("0" * 3, 0.0) for c, mp in zip(counts, maps)])}
    return dict(P=P, meta=meta, sets=sets, lay=lay, score=score, mit=m3)

def analyse_layout_run(P0, meta, sets, s, N, L):
    """Global versus per-layout calibration analysis of one batch; (rows, per-layout fidelities) is returned."""
    cal = {l: [p for p, m in zip(P0, meta) if m[0] == "CAL" and m[2] == l] for l in range(L)}
    fl = np.array([fidelity_from_cal(cal[l], N) for l in range(L)])
    rows = []
    for mode in ("global", "per-layout"):
        est = {}
        for k in sets:
            idx = [j for j, m in enumerate(meta) if m[0] == k]
            ii = np.array([meta[j][1] for j in idx]); ll = np.array([meta[j][2] for j in idx])
            f_use = fl.mean() if mode == "global" else fl[ll]
            est[k] = (affine_correct(P0[idx], f_use, N), nmf(sets[k][ii], s))
        r2 = rho2_h0(est["H0"][0], est["H0"][1], N)
        for k in [k for k in sets if k != "H0"]:
            tq0, tq1, tc0, tc1 = est["H0"][0], est[k][0], est["H0"][1], est[k][1]
            pq, pc = pd_at_pfa(tq0, tq1, CFG["pfa"]), pd_at_pfa(tc0, tc1, CFG["pfa"])
            lo, hi = auc_diff_ci(tq0, tq1, tc0, tc1)
            aq, ac = auc(tq0, tq1), auc(tc0, tc1)
            rows.append(dict(calibration=mode, set=k, f_mean=fl.mean(), f_rel_sd=fl.std() / fl.mean(), rho2=r2,
                             predicted_loss_db=float(predicted_loss_db(r2)), pd_q=pq, pd_exact=pc,
                             loss_pd_db=loss_db(pq, pc), auc_q=aq, auc_exact=ac, measured_loss_db=loss_auc_db(aq, ac),
                             dauc_lo=lo, dauc_hi=hi))
    return rows, fl

RUNS, rows, FLS, OUT_ROWS, FL_OUT = {}, [], {}, [], {}
for dev in (fake, STRESS):
    RUNS[dev.name] = run_layout_experiment(dev, rng)                       # realistic spread (<= 90th percentile)
    run = RUNS[dev.name]
    for tag in ("raw", "M3"):
        rr, FLS[(dev.name, tag)] = analyse_layout_run(run["P"][tag], run["meta"], run["sets"], s, N, len(run["lay"]))
        rows += [dict(device=dev.name, selection="realistic", readout=tag, **x) for x in rr]
    out = run_layout_experiment(dev, rng, quantile=1.0)                    # full range, worst chains included
    for tag in ("raw", "M3"):
        rr, FL_OUT[(dev.name, tag)] = analyse_layout_run(out["P"][tag], out["meta"], out["sets"], s, N, len(out["lay"]))
        rows += [dict(device=dev.name, selection="incl. outliers", readout=tag, **x) for x in rr]
LAYOUT_ALL = pd.DataFrame(rows); LAYOUT_ALL.to_csv(RES / "layout_experiment.csv", index=False)
LAYOUT = LAYOUT_ALL[LAYOUT_ALL.selection == "realistic"].reset_index(drop=True)
for k, v in FL_OUT.items():
    print("incl. outliers", k, "per-layout f:", np.round(v, 3))
# the target-device run is reused below (SPRT on noisy counts)
P, meta, SETS = RUNS[fake.name]["P"], RUNS[fake.name]["meta"], RUNS[fake.name]["sets"]
FL = {tag: FLS[(fake.name, tag)] for tag in ("raw", "M3")}
mit = RUNS[fake.name]["mit"]
sampler = SamplerV2(mode=fake); sampler.options.simulator.seed_simulator = CFG["seed"]   # reused in sections 3-4
for k, v in FLS.items():
    print(k, "per-layout f:", np.round(v, 3))
print(LAYOUT.round(3))

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for dev, mk in ((fake, "o"), (STRESS, "s")):
    run = RUNS[dev.name]
    ax[0].plot(run["score"], FLS[(dev.name, "raw")], mk, label=f"{dev.name}, raw")
    ax[0].plot(run["score"], FLS[(dev.name, "M3")], mk, mfc="none", label=f"{dev.name}, M3")
ax[0].set_xlabel("chain error score (sum of 2q + readout errors)"); ax[0].set_ylabel("calibrated fidelity f")
ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3); ax[0].set_title("Per-layout fidelity")
d8 = LAYOUT_ALL[(LAYOUT_ALL.set == "H1@8dB") & (LAYOUT_ALL.calibration == "global")].reset_index(drop=True)
ax[1].bar(range(len(d8)), d8.measured_loss_db, color=["C0" if x == "realistic" else "C3" for x in d8.selection],
          label="measured (blue: realistic chains, red: incl. outliers)")
ax[1].plot(range(len(d8)), d8.predicted_loss_db, "kD", label=r"$5\log_{10}(1+\rho^2)$")
ax[1].set_xticks(range(len(d8)))
ax[1].set_xticklabels([f"{d.replace('fake_', '')}\n{'real' if sel == 'realistic' else 'outl.'}\n{a}" for d, sel, a in zip(d8.device, d8.selection, d8.readout)], fontsize=7)
ax[1].set_ylabel("detection loss at 8 dB [dB]"); ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3, axis="y")
ax[1].set_title("Outlier chains, not typical noise, break invariance"); ax[1].set_yscale("symlog", linthresh=0.05)
fig.tight_layout(); fig.savefig(FIG / "layouts.png", dpi=200); plt.close(fig)

# %% [markdown]
# ## 1c. Device families on identical circuits (digital twins)
# Default (transpiler-chosen) layout, 200 trials per set, raw and M3: Nighthawk r1 (`ibm_rensselaer`), Heron r3
# (`ibm_pittsburgh`), Heron r2 (`ibm_fez`), and Eagle r3 for reference.

# %%
fam_rows = []
M_f = 200
R0f, R8f = draw_returns(s, M_f, 0, False, rng), draw_returns(s, M_f, 8, True, rng)
for dev in (fake, FakePittsburgh(), FakeFez(), STRESS):
    pm_d = generate_preset_pass_manager(optimization_level=3, backend=dev, seed_transpiler=CFG["seed"])
    circs = [overlap_circuit(r, s) for r in np.vstack([R0f, R8f])] + [overlap_circuit(s, s) for _ in range(CFG["n_cal"])]
    isa_d = pm_d.run(circs)
    smp = SamplerV2(mode=dev); smp.options.simulator.seed_simulator = CFG["seed"]
    t0 = time.time(); cnt = [p.data.meas.get_counts() for p in smp.run(isa_d, shots=CFG["shots"]).result()]
    m3d = mthree.M3Mitigation(dev)
    m3d.cals_from_system(sorted({q for c in isa_d for q in mthree.utils.final_measurement_mapping(c).values()}), shots=CFG["shots"])
    pr = {"raw": np.array([c.get("000", 0) / CFG["shots"] for c in cnt]),
          "M3": np.array([m3d.apply_correction(c, mthree.utils.final_measurement_mapping(ic)).get("000", 0.0) for c, ic in zip(cnt, isa_d)])}
    t0c, t8c = nmf(R0f, s), nmf(R8f, s)
    for tag, pv in pr.items():
        q0, q8, cal = pv[:M_f], pv[M_f:2 * M_f], pv[2 * M_f:]
        f_d = fidelity_from_cal(cal, N)
        t0q, t8q = affine_correct(q0, f_d, N), affine_correct(q8, f_d, N)
        lo, hi = auc_diff_ci(t0q, t8q, t0c, t8c)
        fam_rows.append(dict(device=dev.name, readout=tag, two_q=np.mean([two_qubit_count(c) for c in isa_d[:-CFG["n_cal"]]]),
                             fidelity=f_d, rho2=rho2_h0(t0q, t0c, N), dauc_lo=lo, dauc_hi=hi,
                             loss_db=loss_auc_db(auc(t0q, t8q), auc(t0c, t8c))))
    print(f"{dev.name}: done in {time.time()-t0:.0f}s")
FAMILY = pd.DataFrame(fam_rows); FAMILY.to_csv(RES / "device_families.csv", index=False)
print(FAMILY.round(4))

# %% [markdown]
# ## 2. Sequential (SPRT) detection
# The shots of each circuit are i.i.d. Bernoulli($P_0$), so a random permutation of its recorded outcomes is a
# statistically exact shot stream: the SPRT is evaluated offline on the counts of any tier, including hardware, with no
# additional QPU time. The threshold is mapped into probability space with the calibrated fidelity, $p_\eta=f\eta+(1-f)/N$,
# which is valid by the monotone-invariance result.

# %%
n_sp = CFG["n_synth"]
T0 = nmf(draw_returns(s, n_sp, 0, False, rng), s)
sprt_rows = []
for snr in (4.0, 8.0):
    T1 = nmf(draw_returns(s, n_sp, snr, True, rng), s)
    k0, k1 = rng.binomial(CFG["shots"], T0), rng.binomial(CFG["shots"], T1)
    pd_ref = float(np.mean(T1 > eta))                              # exact NMF at the same analytic threshold
    for S in (25, 50, 100, 200, 400, 800, 1600, 4000):           # fixed-shot detectors
        a = rng.binomial(S, T0) / S > eta; b = rng.binomial(S, T1) / S > eta
        sprt_rows.append(dict(snr_db=snr, rule="fixed", param=S, pfa=a.mean(), pd=b.mean(),
                              shots_h0=S, shots_h1=S, loss_db=loss_db(b.mean(), pd_ref)))
    for delta in (0.02, 0.03, 0.05):
        for al in (0.01, 0.001):
            d0, n0 = sprt_batch(k0, CFG["shots"], eta, delta, al, al, seed=1)
            d1, n1 = sprt_batch(k1, CFG["shots"], eta, delta, al, al, seed=2)
            sprt_rows.append(dict(snr_db=snr, rule="SPRT", param=f"d={delta},a={al}", pfa=d0.mean(), pd=d1.mean(),
                                  shots_h0=n0.mean(), shots_h1=n1.mean(), loss_db=loss_db(d1.mean(), pd_ref)))
SPRT = pd.DataFrame(sprt_rows); SPRT.to_csv(RES / "sprt_ideal.csv", index=False)
print(SPRT.round(3))

# %%
# SPRT on the noise-model counts of section 1b (raw readout, per-layout calibrated threshold)
def sprt_on_counts(P0, meta, sets, fl, delta=0.03, al=0.01):
    out = {}
    for k in sets:
        idx = [j for j, m in enumerate(meta) if m[0] == k]
        ll = np.array([meta[j][2] for j in idx])
        kk = np.round(P0[idx] * CFG["shots"]).astype(int)
        dec, used = [], []
        for j, (kj, lj) in enumerate(zip(kk, ll)):
            d_, n_ = sprt_batch([kj], CFG["shots"], fl[lj] * eta + (1 - fl[lj]) / N, delta * fl[lj], al, al, seed=j)
            dec.append(d_[0]); used.append(n_[0])
        fixed = P0[idx] > fl[ll] * eta + (1 - fl[ll]) / N
        out[k] = (np.array(dec), np.array(used), fixed)
    return out
SP_FAKE = sprt_on_counts(P["raw"], meta, SETS, FL["raw"])
rows = []
for k in ("H1@4dB", "H1@8dB"):
    rows.append(dict(set=k, pfa_sprt=SP_FAKE["H0"][0].mean(), pd_sprt=SP_FAKE[k][0].mean(),
                     pfa_fixed=SP_FAKE["H0"][2].mean(), pd_fixed=SP_FAKE[k][2].mean(),
                     shots_h0=SP_FAKE["H0"][1].mean(), shots_h1=SP_FAKE[k][1].mean(), shots_fixed=CFG["shots"]))
SPRT_FAKE = pd.DataFrame(rows); SPRT_FAKE.to_csv(RES / "sprt_fake.csv", index=False)
print(SPRT_FAKE.round(3))

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for a, snr in zip(ax, (4.0, 8.0)):
    d = SPRT[(SPRT.snr_db == snr) & (SPRT.rule == "fixed")]
    a.plot(d.shots_h0, d.loss_db, "o-", label="fixed shots S")
    d = SPRT[(SPRT.snr_db == snr) & (SPRT.rule == "SPRT")]
    a.plot(0.5 * (d.shots_h0 + d.shots_h1), d.loss_db, "s", label="SPRT (mean shots)")
    s_min = (N + 1) / (10 ** (0.1 / 5) - 1)                         # law: smallest S for 0.1 dB at f = 1
    a.axvline(s_min, ls=":", c="gray"); a.text(s_min * 1.1, 0.9, r"$S_{\min}(0.1\,\mathrm{dB})$", fontsize=8)
    a.set_xscale("log"); a.set_xlabel("shots per decision"); a.set_title(f"Ideal tier, SNR = {snr:g} dB"); a.grid(alpha=0.3)
    a.set_ylim(-0.3, 1.2)
ax[0].set_ylabel("detection loss [dB]"); ax[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "sprt.png", dpi=200); plt.close(fig)

# %% [markdown]
# ## 3. Detectors robust to sheath uncertainty
# Sheath parameters are drawn from an ensemble ($f_{p,\max}\in[8,12]$ GHz, $\nu\in[10^9,2\times10^{10}]$ s$^{-1}$ log-uniform,
# profile centre and width varied). The SVD of the normalized training templates gives orthonormal directions $u_j$.
# * **principal template** = $u_1$ (an NMF with a data-derived template);
# * **matched subspace detector** (MSD) of rank $k$: $T_k=\|U_k^\dagger r\|^2/\|r\|^2$, null $\mathrm{Beta}(k,N-k)$, so the CFAR
#   threshold is exact for *every* sheath;
# * baselines: oracle (true template), nominal template (ensemble centre), free-space template with the true range.
# In the quantum version, one circuit is required: $\hat r$ is loaded, the completed unitary $U^\dagger$ is applied and all qubits
# are measured; $P(j)=|\langle u_j|\hat r\rangle|^2$, so that every rank $k$ is obtained from the same shots.

# %%
def draw_sheath(rng):
    return dict(fp_peak=rng.uniform(8e9, 12e9), nu=10 ** rng.uniform(9, np.log10(2e10)),
                center=rng.uniform(0.010, 0.020), width=rng.uniform(0.008, 0.016))
NOMINAL = dict(fp_peak=10e9, nu=np.sqrt(1e9 * 2e10), center=0.015, width=0.012)

def sheath_study(Nn, snrs, rng):
    fr = np.linspace(8e9, 12e9, Nn)
    tr = np.array([template(fr, **draw_sheath(rng)) for _ in range(CFG["n_sheath_train"])])
    tr /= np.linalg.norm(tr, axis=1, keepdims=True)
    U, sv, _ = np.linalg.svd(tr.T, full_matrices=True)
    energy = np.cumsum(sv ** 2) / np.sum(sv ** 2)
    nom = template(fr, **NOMINAL)
    R_grid = np.linspace(0, C0 / (2 * (fr[1] - fr[0])), 4000, endpoint=False)
    D_free = np.exp(1j * 4 * np.pi * np.outer(R_grid, fr) / C0)      # candidate free-space templates
    curve_n = pd_curve(template(fr), grid, lambda R: nmf(R, template(fr)), cfar_threshold(Nn, CFG["pfa"]), rng)
    test = [draw_sheath(rng) for _ in range(CFG["n_sheath_test"])]
    rows = []
    for snr in snrs:
        res = {}
        for th in test:
            st = template(fr, **th); R1 = draw_returns(st, 200, snr, True, rng)
            e1 = cfar_threshold(Nn, CFG["pfa"])
            free = D_free[np.argmax(np.abs(D_free.conj() @ st))]       # free-space template at the best range
            for name, val in [("oracle", nmf(R1, st) > e1), ("nominal", nmf(R1, nom) > e1),
                              ("free-space (best range)", nmf(R1, free) > e1)] + \
                             [(f"MSD k={k}", msd(R1, U[:, :k]) > cfar_threshold(Nn, CFG["pfa"], k)) for k in (1, 2, 3, 4)]:
                res.setdefault(name, []).append(val.mean())
        for name, v in res.items():
            v = np.array(v)
            rows.append(dict(N=Nn, snr_db=snr, detector=name, pd_mean=v.mean(), pd_worst5=np.percentile(v, 5),
                             loss_mean_db=snr - float(snr_equivalent(v.mean(), curve_n, grid))))
    return pd.DataFrame(rows), U, energy

SHEATH8, U8, E8 = sheath_study(8, (4.0, 8.0), rng)
SHEATH16, U16, E16 = sheath_study(16, (4.0, 8.0), rng)
SHEATH = pd.concat([SHEATH8, SHEATH16]); SHEATH.to_csv(RES / "sheath_uncertainty.csv", index=False)
print("energy captured, N=8 :", np.round(E8[:4], 4)); print("energy captured, N=16:", np.round(E16[:4], 4))
SHEATH.pivot_table(index=["N", "snr_db"], columns="detector", values="loss_mean_db").round(2)

# %%
# Quantum MSD: one circuit per received vector on the noise model; each H1 vector comes from a different random sheath.
Mq = CFG["n_quantum_msd"]
Ufull = complete_unitary(U8[:, :4])
R0q = draw_returns(s, Mq, 0, False, rng)
R1q = np.array([draw_returns(template(freqs, **draw_sheath(rng)), 1, 4.0, True, rng)[0] for _ in range(Mq)])
pm_def = generate_preset_pass_manager(optimization_level=3, backend=fake, seed_transpiler=CFG["seed"])
isa_q = pm_def.run([subspace_circuit(r, Ufull) for r in np.vstack([R0q, R1q])])
res_q = sampler.run(isa_q, shots=CFG["shots"]).result()
cnt_q = [p.data.meas.get_counts() for p in res_q]
mit.cals_from_system(sorted({q for c in isa_q for q in mthree.utils.final_measurement_mapping(c).values()}), shots=CFG["shots"])
quasi_q = [mit.apply_correction(c, mthree.utils.final_measurement_mapping(ic)) for c, ic in zip(cnt_q, isa_q)]
def p_first_k(dist, k, n=3, total=None):
    tot = total or 1.0
    return sum(dist.get(format(j, f"0{n}b"), 0.0) for j in range(k)) / tot
rows = []
for k in (1, 2, 3):
    exact0, exact1 = msd(R0q, U8[:, :k]), msd(R1q, U8[:, :k])
    for tag, dists, tot in [("raw", cnt_q, CFG["shots"]), ("M3", quasi_q, None)]:
        q = np.array([p_first_k(d, k, total=tot) for d in dists]); q0, q1 = q[:Mq], q[Mq:]
        lo, hi = auc_diff_ci(q0, q1, exact0, exact1)
        rows.append(dict(rank=k, readout=tag, pd_q=pd_at_pfa(q0, q1, CFG["pfa"]), pd_exact=pd_at_pfa(exact0, exact1, CFG["pfa"]),
                         dauc_lo=lo, dauc_hi=hi, ecr=np.mean([two_qubit_count(c) for c in isa_q])))
QMSD = pd.DataFrame(rows); QMSD.to_csv(RES / "quantum_msd.csv", index=False)
print(QMSD.round(3))

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for Nn, E in ((8, E8), (16, E16)):
    ax[0].plot(range(1, 7), 1 - E[:6], "o-", label=f"N={Nn}")
ax[0].set_yscale("log"); ax[0].set_xlabel("rank k"); ax[0].set_ylabel("ensemble energy outside rank-k subspace")
ax[0].legend(); ax[0].grid(alpha=0.3); ax[0].set_title("Sheath ensemble is nearly rank one")
order = ["oracle", "MSD k=1", "MSD k=2", "MSD k=3", "nominal", "free-space (best range)"]
for j, (Nn, snr) in enumerate([(8, 4.0), (8, 8.0), (16, 4.0), (16, 8.0)]):
    d = SHEATH[(SHEATH.N == Nn) & (SHEATH.snr_db == snr)].set_index("detector").loc[order]
    ax[1].bar(np.arange(len(order)) + 0.2 * j - 0.3, d.loss_mean_db, width=0.2, label=f"N={Nn}, {snr:g} dB")
ax[1].set_xticks(range(len(order))); ax[1].set_xticklabels(order, rotation=25, fontsize=8)
ax[1].set_ylabel("mean loss vs. matched template [dB]"); ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3, axis="y")
fig.tight_layout(); fig.savefig(FIG / "sheath_uncertainty.png", dpi=200); plt.close(fig)

# %% [markdown]
# ## 4. Approximate (Schmidt-truncated) loading
# Physical templates are smooth, hence nearly product states; noisy data are not. The data are loaded at Schmidt rank
# $\chi_r$ and the template at rank $\chi_s$, and the exact detection cost (classically) and the net effect on the noise
# model (fewer gates versus a slightly perturbed statistic) are measured. Thresholds are set from the $H_0$ samples of
# each configuration, because the null distribution is changed by truncation.

# %%
CONFIGS = [(None, None), (None, 1), (2, 1), (1, 1)]
def cfg_name(c): return f"r:{'exact' if c[0] is None else c[0]} / s:{'exact' if c[1] is None else c[1]}"
apx_rows = []
for Nn in (16, 32):
    fr = np.linspace(8e9, 12e9, Nn); sn = template(fr); Ma = CFG["n_approx"]
    R0a, R1a = draw_returns(sn, Ma, 0, False, rng), draw_returns(sn, Ma, 4.0, True, rng)
    ex0, ex1 = nmf(R0a, sn), nmf(R1a, sn)
    auc_c = auc_curve(sn, lambda R: nmf(R, sn), rng, n=10000)
    R0b, R1b = draw_returns(sn, 10000, 0, False, rng), draw_returns(sn, 10000, 4.0, True, rng)   # large classical sample
    au_ex_big = auc(nmf(R0b, sn), nmf(R1b, sn))
    for c in CONFIGS:
        st = truncated_vector(sn, c[1])
        cl0 = np.array([abs(np.vdot(st, truncated_vector(x, c[0]))) ** 2 for x in R0b])
        cl1 = np.array([abs(np.vdot(st, truncated_vector(x, c[0]))) ** 2 for x in R1b])
        circs = [approx_overlap_circuit(x, sn, *c) for x in np.vstack([R0a, R1a])]
        isa_a = pm_def.run(circs)
        cnt = [p.data.meas.get_counts() for p in sampler.run(isa_a, shots=CFG["shots"]).result()]
        nq = int(np.log2(Nn))
        mit.cals_from_system(sorted({q for ic in isa_a for q in mthree.utils.final_measurement_mapping(ic).values()}), shots=CFG["shots"])
        p_raw = np.array([d.get("0" * nq, 0) / CFG["shots"] for d in cnt])
        p_m3 = np.array([mit.apply_correction(d, mthree.utils.final_measurement_mapping(ic)).get("0" * nq, 0.0) for d, ic in zip(cnt, isa_a)])
        au_ex = auc(ex0, ex1)                                            # exact NMF on the circuit trials
        apx_rows.append(dict(N=Nn, config=cfg_name(c), ecr=np.mean([two_qubit_count(x) for x in isa_a]),
                             loss_truncation_db=loss_auc_db(auc(cl0, cl1), au_ex_big, auc_c),
                             loss_fake_raw_db=loss_auc_db(auc(p_raw[:Ma], p_raw[Ma:]), au_ex, auc_c),
                             loss_fake_m3_db=loss_auc_db(auc(p_m3[:Ma], p_m3[Ma:]), au_ex, auc_c)))
APPROX = pd.DataFrame(apx_rows); APPROX.to_csv(RES / "approx_loading.csv", index=False)
print(APPROX.round(2))

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for a, Nn in zip(ax, (16, 32)):
    d = APPROX[APPROX.N == Nn]
    a.plot(d.ecr, d.loss_truncation_db, "o", label="truncation only (exact arithmetic)")
    a.plot(d.ecr, d.loss_fake_raw_db, "s", label=f"{fake.name}, raw")
    a.plot(d.ecr, d.loss_fake_m3_db, "^", label=f"{fake.name}, M3")
    for _, row in d.iterrows():
        a.annotate(row.config, (row.ecr, row.loss_truncation_db), fontsize=7, xytext=(3, 3), textcoords="offset points")
    a.set_xlabel("two-qubit gates per circuit"); a.set_title(f"N = {Nn}, SNR = 4 dB"); a.grid(alpha=0.3)
ax[0].set_ylabel("detection loss [dB]"); ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "approx_loading.png", dpi=200); plt.close(fig)

# %% [markdown]
# ## 5. Hardware campaign analysis (executed only when `results/campaign/*` exists)
# Layout-varied batches are submitted by `hw_campaign.py submit`, with M3 calibration and a live-calibration noise-model
# prediction for each batch, and the results are downloaded by `hw_campaign.py collect`. Every session is analysed here
# with the same functions as in section 1b.

# %%
CAMP = ROOT / "results" / "campaign"
camp_rows = []
for sess in sorted(CAMP.glob("*/session.json")) if CAMP.exists() else []:
    info = json.load(open(sess))
    for b in info["batches"]:
        f_npz = sess.parent / f"{b['name']}_data.npz"
        if not f_npz.exists():
            continue
        d = np.load(f_npz, allow_pickle=True)
        meta_b = [tuple(m) for m in d["meta"]]; sets_b = {k: d[f"R_{k}"] for k in b["sets"]}
        for tag in ("raw", "M3", "live_model"):
            if f"P_{tag}" not in d:
                continue
            rr, fl = analyse_layout_run(d[f"P_{tag}"], meta_b, sets_b, d["s"], int(b["N"]), len(b["layouts"]))
            camp_rows += [dict(session=sess.parent.name, backend=info["backend"], batch=b["name"], N=b["N"], readout=tag, **x) for x in rr]
CAMPAIGN = pd.DataFrame(camp_rows)
if len(CAMPAIGN):
    CAMPAIGN.to_csv(RES / "campaign_summary.csv", index=False)
print("hardware sessions analysed:", CAMPAIGN.session.nunique() if len(CAMPAIGN) else 0)
print(CAMPAIGN.round(3) if len(CAMPAIGN) else "no hardware campaign results yet")

# %%
# ---- summary numbers ------------------------------------------------------------------------------------
lay = LAYOUT[LAYOUT.device == fake.name].set_index(["readout", "calibration", "set"])
lay_s = LAYOUT[LAYOUT.device == STRESS.name].set_index(["readout", "calibration", "set"])
FLs = {tag: FLS[(STRESS.name, tag)] for tag in ("raw", "M3")}
SUMMARY.update(
    layout_f_raw_min=float(FL["raw"].min()), layout_f_raw_max=float(FL["raw"].max()),
    layout_f_raw_relsd=float(FL["raw"].std() / FL["raw"].mean()),
    layout_f_m3_min=float(FL["M3"].min()), layout_f_m3_max=float(FL["M3"].max()),
    layout_rho2_raw_global=float(lay.loc[("raw", "global", "H1@8dB"), "rho2"]),
    layout_rho2_raw_perlayout=float(lay.loc[("raw", "per-layout", "H1@8dB"), "rho2"]),
    layout_rho2_m3=float(lay.loc[("M3", "global", "H1@8dB"), "rho2"]),
    layout_loss8_raw_global=float(lay.loc[("raw", "global", "H1@8dB"), "measured_loss_db"]),
    layout_loss8_raw_perlayout=float(lay.loc[("raw", "per-layout", "H1@8dB"), "measured_loss_db"]),
    layout_loss8_m3=float(lay.loc[("M3", "global", "H1@8dB"), "measured_loss_db"]),
    stress_f_raw_min=float(FLs["raw"].min()), stress_f_raw_max=float(FLs["raw"].max()),
    stress_f_raw_relsd=float(FLs["raw"].std() / FLs["raw"].mean()),
    stress_f_m3_min=float(FLs["M3"].min()), stress_f_m3_max=float(FLs["M3"].max()),
    stress_rho2_raw_global=float(lay_s.loc[("raw", "global", "H1@8dB"), "rho2"]),
    stress_rho2_raw_perlayout=float(lay_s.loc[("raw", "per-layout", "H1@8dB"), "rho2"]),
    stress_rho2_m3=float(lay_s.loc[("M3", "global", "H1@8dB"), "rho2"]),
    stress_loss8_raw_global=float(lay_s.loc[("raw", "global", "H1@8dB"), "measured_loss_db"]),
    stress_loss8_m3=float(lay_s.loc[("M3", "global", "H1@8dB"), "measured_loss_db"]),
    stress_dauc8_raw=[float(lay_s.loc[("raw", "global", "H1@8dB"), "dauc_lo"]), float(lay_s.loc[("raw", "global", "H1@8dB"), "dauc_hi"])],
    stress_dauc8_m3=[float(lay_s.loc[("M3", "global", "H1@8dB"), "dauc_lo"]), float(lay_s.loc[("M3", "global", "H1@8dB"), "dauc_hi"])],
    target_device=fake.name, stress_device=STRESS.name,
    outlier=LAYOUT_ALL[(LAYOUT_ALL.selection == "incl. outliers") & (LAYOUT_ALL.set == "H1@8dB")][
        ["device", "readout", "calibration", "rho2", "measured_loss_db", "dauc_lo", "dauc_hi", "f_mean", "f_rel_sd"]].to_dict("records"),
    outlier_fmin={k[0] + "|" + k[1]: float(v.min()) for k, v in FL_OUT.items()},
    sheath_energy_rank1_N8=float(E8[0]), sheath_energy_rank2_N8=float(E8[1]),
    sheath_energy_rank1_N16=float(E16[0]),
)
best_sprt = SPRT[(SPRT.rule == "SPRT") & (SPRT.loss_db < 0.1) & ((SPRT.pfa - CFG["pfa"]).abs() < 0.01)]
for snr in (4.0, 8.0):
    b = best_sprt[best_sprt.snr_db == snr].assign(mean=lambda x: 0.5 * (x.shots_h0 + x.shots_h1)).sort_values("mean").iloc[0]
    fx = SPRT[(SPRT.snr_db == snr) & (SPRT.rule == "fixed") & (SPRT.loss_db < 0.1)].sort_values("shots_h0").iloc[0]
    SUMMARY[f"sprt_shots_{snr:g}"] = float(b["mean"]); SUMMARY[f"sprt_cfg_{snr:g}"] = str(b.param)
    SUMMARY[f"fixed_shots_{snr:g}"] = float(fx.shots_h0)
json.dump(SUMMARY, open(RES / "summary.json", "w"), indent=2, default=float)
print(pd.Series(SUMMARY))
