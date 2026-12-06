# %% [markdown]
# # Quantum matched filtering through a plasma sheath: baseline simulation
#
# **Objective.** A radar target whose return passes twice through a re-entry plasma sheath is detected with the
# *normalized matched filter* (NMF) statistic
# $T(\mathbf r)=\dfrac{|\mathbf s^\dagger \mathbf r|^2}{\|\mathbf s\|^2\|\mathbf r\|^2}$,
# and four ways of computing it are compared:
#
# | Tier | What runs | Error sources |
# |---|---|---|
# | 1. Classical | exact NumPy | none |
# | 2. Ideal quantum simulation | Eagle-transpiled circuits on noiseless `AerSimulator` | shot noise only |
# | 3. Fake hardware | same circuits on `FakeSherbrooke` (127-qubit Eagle r3 noise model) | shot + gate/readout noise |
# | 4. IBM hardware | `ibm_rensselaer` (120-qubit Nighthawk r1) via Qiskit Runtime `SamplerV2` | real device |
#
# In this baseline, the fake-hardware tier uses an Eagle r3 noise model (FakeSherbrooke); in the robustness study
# (sim_robustness.py), FakeNighthawk, the digital twin of `ibm_rensselaer`, is used.
#
# In the quantum circuit, the received vector $\hat{\mathbf r}$ is loaded into amplitudes, the template $\hat{\mathbf s}$
# is unloaded, and all qubits are measured: $P(0\cdots0)=|\langle \hat s|\hat r\rangle|^2=T$ exactly.
#
# Tier 4 is submitted only when `RUN_HARDWARE = True`; a saved IBM Quantum account is then required.

# %%
# ---- Imports -------------------------------------------------------------
import json, time, pathlib                      # file I/O, timing, paths
import numpy as np                              # numerics
import pandas as pd                             # result tables
import matplotlib.pyplot as plt                 # plots
from scipy.stats import rankdata                # for the AUC (Mann-Whitney) statistic

import qiskit, qiskit_aer, qiskit_ibm_runtime   # imported to print versions
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
from qiskit_ibm_runtime.fake_provider import FakeSherbrooke

print("qiskit", qiskit.__version__, "| aer", qiskit_aer.__version__,
      "| ibm-runtime", qiskit_ibm_runtime.__version__)

# %%
# ---- Configuration -------------------------------------------------------
CFG = dict(
    seed=2026,                    # master random seed (data, transpiler, simulators)
    n_qubits=3,                   # 2**3 = 8 frequency steps per radar dwell
    f_start=8e9, f_stop=12e9,     # X-band stepped-frequency sweep [Hz]
    sheath_thickness=0.05,        # sheath thickness [m] (5 cm, as in Thota et al.)
    n_layers=100,                 # number of thin layers in the transfer-matrix model
    fp_peak=10e9,                 # peak electron plasma frequency [Hz]
    profile_center=0.015,         # position of the density peak from the vehicle wall [m]
    profile_width=0.012,          # Gaussian width of the density profile [m]
    collision_freq=5e9,           # electron-neutral collision rate nu [1/s]
    target_range=0.10,            # target range inside the unambiguous window [m]
    snr_db=[0.0, 4.0, 8.0],       # matched-filter output SNRs to test [dB]
    pfa=0.1,                      # false-alarm probability for Pd comparisons
    trials_classical=20000,       # Monte-Carlo trials per hypothesis set (tier 1)
    trials_sim=300,               # trials per set run through tiers 2-3
    trials_hw=40,                 # trials per set sent to the real QPU (tier 4)
    n_cal=8,                      # calibration circuits per template (r = s)
    shots=4000,                   # shots per circuit
    opt_level=3,                  # transpiler optimization level
)
RUN_HARDWARE = False              # True: tier 4 is submitted to IBM hardware
HW_BACKEND = "ibm_rensselaer"     # IBM Quantum device used for the hardware tier
HW_INSTANCE = None                # IBM Quantum instance, if one is required by the saved account

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results" / "baseline", ROOT / "figures" / "baseline"
RES.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(CFG["seed"])   # one generator for all random draws
N = 2 ** CFG["n_qubits"]                   # vector length = number of amplitudes
print("Vector length N =", N, "| results ->", RES)

# %% [markdown]
# ## 1. Plasma-sheath channel
# Cold collisional (Drude) plasma, $e^{-i\omega t}$ convention:
# $\varepsilon(\omega)=1-\dfrac{\omega_p^2}{\omega(\omega+i\nu)}$, $\omega_p^2=\dfrac{n_e e^2}{\varepsilon_0 m_e}$.
# The inhomogeneous sheath is cut into thin layers and solved with the characteristic (transfer) matrix
# at normal incidence. The two-way channel is $H(f)=t(f)^2$ (reciprocity, vacuum on both sides).

# %%
C0, Q_E, EPS0, M_E = 299_792_458.0, 1.602176634e-19, 8.8541878128e-12, 9.1093837015e-31

def density_from_fp(fp):
    """Electron density [m^-3] whose plasma frequency equals fp [Hz]."""
    return EPS0 * M_E * (2 * np.pi * fp) ** 2 / Q_E ** 2

def drude_eps(f, ne, nu):
    """Relative permittivity of a cold collisional plasma at frequency f [Hz]."""
    w = 2 * np.pi * f
    wp2 = ne * Q_E ** 2 / (EPS0 * M_E)
    return 1 - wp2 / (w * (w + 1j * nu))

def slab_transmission(f, ne_layers, dz, nu):
    """Complex transmission t and reflection r of a layered slab in vacuum."""
    M = np.eye(2, dtype=complex)
    for ne in ne_layers:
        n = np.sqrt(drude_eps(f, ne, nu) + 0j)   # complex refractive index
        if n.imag < 0:                           # decaying branch
            n = -n
        delta = 2 * np.pi * f / C0 * n * dz      # phase thickness of this layer
        layer = np.array([[np.cos(delta), -1j * np.sin(delta) / n],
                          [-1j * n * np.sin(delta), np.cos(delta)]])
        M = M @ layer
    B, C = M[0, 0] + M[0, 1], M[1, 0] + M[1, 1]  # vacuum admittance = 1 on both sides
    return 2 / (B + C), (B - C) / (B + C)

# Sanity checks: empty slab = pure propagation; lossless plasma conserves energy.
t_vac, r_vac = slab_transmission(10e9, np.zeros(10), 0.005, 0.0)
assert np.isclose(t_vac, np.exp(1j * 2 * np.pi * 10e9 / C0 * 0.05)) and abs(r_vac) < 1e-12
t_ll, r_ll = slab_transmission(10e9, np.full(10, density_from_fp(6e9)), 0.005, 0.0)
assert np.isclose(abs(t_ll) ** 2 + abs(r_ll) ** 2, 1.0)
print("transfer-matrix sanity checks passed")

# %%
L, K = CFG["sheath_thickness"], CFG["n_layers"]
dz = L / K
z = (np.arange(K) + 0.5) * dz                                  # layer mid-points [m]
ne_peak = density_from_fp(CFG["fp_peak"])
ne = ne_peak * np.exp(-((z - CFG["profile_center"]) / CFG["profile_width"]) ** 2)

freqs = np.linspace(CFG["f_start"], CFG["f_stop"], N)          # the N radar frequencies
H = np.array([slab_transmission(f, ne, dz, CFG["collision_freq"])[0] for f in freqs]) ** 2

f_fine = np.linspace(6e9, 14e9, 400)                           # fine grid, for plotting only
H_fine = np.array([slab_transmission(f, ne, dz, CFG["collision_freq"])[0] for f in f_fine]) ** 2

print(f"peak density = {ne_peak:.3e} m^-3")
print("two-way |H| [dB] at radar steps:", np.round(20 * np.log10(np.abs(H)), 1))

fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
ax[0].plot(z * 100, ne / 1e18); ax[0].set_xlabel("distance from wall [cm]"); ax[0].set_ylabel(r"$n_e$ [$10^{18}$ m$^{-3}$]")
ax[0].set_title("Electron density profile")
ax[1].plot(f_fine / 1e9, 20 * np.log10(np.abs(H_fine))); ax[1].plot(freqs / 1e9, 20 * np.log10(np.abs(H)), "o")
ax[1].axvline(CFG["fp_peak"] / 1e9, ls=":", c="gray"); ax[1].set_xlabel("frequency [GHz]"); ax[1].set_ylabel(r"$|H|$ [dB]")
ax[1].set_title("Two-way transmission")
phase_fine = np.unwrap(np.angle(H_fine))                       # phase unwrapped on the fine grid only
ax[2].plot(f_fine / 1e9, phase_fine); ax[2].plot(freqs / 1e9, np.interp(freqs, f_fine, phase_fine), "o")
ax[2].set_xlabel("frequency [GHz]"); ax[2].set_ylabel("phase [rad]"); ax[2].set_title("Two-way phase")
fig.tight_layout(); fig.savefig(FIG / "sheath_channel.png", dpi=200); plt.close(fig)

# %% [markdown]
# ## 2. Templates and signal model
# * **Sheath-aware template** $\mathbf s = H(f_k)\,e^{i4\pi f_k R/c}$ — the true noiseless return shape.
# * **Free-space template** — pure delay $e^{i4\pi f_k \hat R/c}$, with $\hat R$ chosen to best match the
#   true return (an optimistic, range-searched baseline that ignores the sheath).
#
# Hypotheses: $H_0:\ \mathbf r=\mathbf w$; $H_1:\ \mathbf r=e^{i\phi}\mathbf s+\mathbf w$, $\phi\sim U[0,2\pi)$,
# $\mathbf w\sim\mathcal{CN}(0,\sigma^2 I)$, with SNR $=\|\mathbf s\|^2/\sigma^2$ (matched-filter output SNR).

# %%
s_true = H * np.exp(1j * 4 * np.pi * freqs * CFG["target_range"] / C0)

R_grid = np.linspace(0, C0 / (2 * (freqs[1] - freqs[0])), 20000, endpoint=False)  # unambiguous window
D = np.exp(1j * 4 * np.pi * np.outer(R_grid, freqs) / C0)                       # candidate delay vectors
cos2 = np.abs(D.conj() @ s_true) ** 2 / (N * np.vdot(s_true, s_true).real)      # normalized match
R_best = R_grid[np.argmax(cos2)]
TEMPLATES = {"aware": s_true.copy(),
             "free": np.exp(1j * 4 * np.pi * freqs * R_best / C0)}
mismatch_db = 10 * np.log10(cos2.max())
print(f"best free-space delay R = {R_best*100:.2f} cm; template mismatch loss = {mismatch_db:.2f} dB")

def draw_returns(n_trials, snr_db, present, rng):
    """n_trials received vectors (rows) under H1 (present=True) or H0."""
    sigma2 = np.vdot(s_true, s_true).real / 10 ** (snr_db / 10)        # noise power per sample
    w = np.sqrt(sigma2 / 2) * (rng.normal(size=(n_trials, N)) + 1j * rng.normal(size=(n_trials, N)))
    if not present:
        return w
    phase = np.exp(1j * rng.uniform(0, 2 * np.pi, size=(n_trials, 1)))  # unknown carrier phase
    return phase * s_true + w

DATA = {"H0": draw_returns(CFG["trials_classical"], 0.0, False, rng)}   # NMF is scale-free under H0
for snr in CFG["snr_db"]:
    DATA[f"H1@{snr:g}dB"] = draw_returns(CFG["trials_classical"], snr, True, rng)
print({k: v.shape for k, v in DATA.items()})

# %% [markdown]
# ## 3. Tier 1 — classical NMF (exact)
# Under $H_0$ the NMF statistic is $\mathrm{Beta}(1,N-1)$, so $P_{FA}(\eta)=(1-\eta)^{N-1}$ — an analytic check.

# %%
def nmf(R, s):
    """Normalized matched filter |s^H r|^2 / (|s|^2 |r|^2) for each row r of R."""
    R = np.atleast_2d(R)
    return np.abs(R @ s.conj()) ** 2 / (np.vdot(s, s).real * np.sum(np.abs(R) ** 2, axis=1))

def auc(t0, t1):
    """Area under the ROC curve (Mann-Whitney U / (n0 n1)), ties counted as 1/2."""
    ranks = rankdata(np.concatenate([t0, t1]))
    return (ranks[len(t0):].sum() - len(t1) * (len(t1) + 1) / 2) / (len(t0) * len(t1))

def pd_at_pfa(t0, t1, pfa):
    """Detection probability with the threshold set empirically from the H0 samples."""
    return float(np.mean(t1 > np.quantile(t0, 1 - pfa)))

def roc_curve(t0, t1):
    thr = np.sort(np.unique(np.concatenate([t0, t1])))[::-1]
    return (np.r_[0, [(t0 >= x).mean() for x in thr]], np.r_[0, [(t1 >= x).mean() for x in thr]])

T_EXACT = {tn: {k: nmf(R, s) for k, R in DATA.items()} for tn, s in TEMPLATES.items()}

eta = 1 - CFG["pfa"] ** (1 / (N - 1))                       # analytic CFAR threshold
print(f"analytic threshold eta = {eta:.4f}; empirical Pfa = {(T_EXACT['aware']['H0'] > eta).mean():.4f} "
      f"(target {CFG['pfa']})")

# Classical Pd-vs-SNR curves on a fine grid: the reference for the conversion of Pd into an equivalent SNR loss.
snr_grid = np.arange(-6, 16.01, 0.25)
PD_CURVE = {tn: np.array([np.mean(nmf(draw_returns(20000, x, True, rng), s) > eta) for x in snr_grid])
            for tn, s in TEMPLATES.items()}
for tn in TEMPLATES:
    print(tn, {f"{x:g} dB": round(np.interp(x, snr_grid, PD_CURVE[tn]), 3) for x in CFG["snr_db"]})

# %% [markdown]
# ## 4. The quantum matched-filter circuit
# $U_{\hat r}$ prepares $|\hat r\rangle$ from $|0\rangle^{\otimes n}$; $U_{\hat s}^\dagger$ maps $|\hat s\rangle$ back to $|0\rangle^{\otimes n}$.
# Hence $P(0^n)=|\langle 0|U_{\hat s}^\dagger U_{\hat r}|0\rangle|^2=|\langle\hat s|\hat r\rangle|^2=T(\mathbf r)$.
# The barrier prevents the transpiler from fusing the two halves, so that every circuit has the same load/unload structure.

# %%
def overlap_circuit(r, s):
    n = int(np.log2(len(r)))
    qc = QuantumCircuit(n, name="qmf")
    qc.append(StatePreparation(r / np.linalg.norm(r)), range(n))           # received data loaded
    qc.barrier()
    qc.append(StatePreparation(s / np.linalg.norm(s)).inverse(), range(n)) # template unloaded
    qc.measure_all()                                                       # classical register "meas"
    return qc

# Check: the noiseless all-zeros probability equals the classical NMF for a few random trials.
for i in range(5):
    r = DATA["H1@4dB"][i]
    qc = overlap_circuit(r, TEMPLATES["aware"]).remove_final_measurements(inplace=False)
    assert np.isclose(Statevector(qc).probabilities()[0], nmf(r, TEMPLATES["aware"])[0])
print("P(0...0) == NMF statistic: verified")

demo = overlap_circuit(DATA["H1@4dB"][0], TEMPLATES["aware"])
demo.draw("mpl", fold=-1, filename=str(FIG / "logical_circuit.png"))
fake = FakeSherbrooke()
pm_fake = generate_preset_pass_manager(optimization_level=CFG["opt_level"], backend=fake,
                                       seed_transpiler=CFG["seed"])
demo_isa = pm_fake.run(demo)
print("Eagle-transpiled demo:", dict(demo_isa.count_ops()), "| depth", demo_isa.depth())
plt.close("all")

# %% [markdown]
# ## 5. Build circuit batches, run tiers 2 and 3
# Each batch holds, for every hypothesis set and the first `n` trials, one circuit per template, plus
# `n_cal` calibration circuits per template with $\mathbf r=\mathbf s$ (ideal $P(0^n)=1$). The same received vectors
# are used in every tier, so differences between tiers come from execution only.

# %%
def build_batch(n_per_set):
    circuits, meta = [], []
    for set_name, R in DATA.items():
        for i in range(n_per_set):
            for tn, s in TEMPLATES.items():
                circuits.append(overlap_circuit(R[i], s))
                meta.append((set_name, i, tn))
    for tn, s in TEMPLATES.items():
        for j in range(CFG["n_cal"]):
            circuits.append(overlap_circuit(s, s))
            meta.append(("CAL", j, tn))
    return circuits, meta

def two_qubit_count(qc):
    return sum(1 for ins in qc.data if ins.operation.num_qubits == 2)

def circuit_stats(isa):
    return dict(two_q_mean=float(np.mean([two_qubit_count(c) for c in isa])),
                depth_mean=float(np.mean([c.depth() for c in isa])),
                layouts=len({tuple(c.layout.final_index_layout()) for c in isa}))

def p_zero(result, n):
    """Fraction of shots giving 0...0 for every PUB in a SamplerV2 result."""
    out = []
    for pub in result:
        counts = pub.data.meas.get_counts()
        out.append(counts.get("0" * n, 0) / sum(counts.values()))
    return np.array(out)

def run_sampler(mode, isa, shots, seed=None):
    sampler = SamplerV2(mode=mode)
    if seed is not None:
        sampler.options.simulator.seed_simulator = seed
    t0 = time.time()
    res = sampler.run(isa, shots=shots).result()
    return p_zero(res, CFG["n_qubits"]), time.time() - t0

circ_sim, meta_sim = build_batch(CFG["trials_sim"])
t0 = time.time(); isa_sim = pm_fake.run(circ_sim); t_tr = time.time() - t0
STATS = {"eagle_fake": circuit_stats(isa_sim)}
print(f"{len(isa_sim)} circuits transpiled for Eagle in {t_tr:.1f}s:", STATS["eagle_fake"])

P0 = {}
P0["ideal"], t_ideal = run_sampler(AerSimulator(seed_simulator=CFG["seed"]), isa_sim, CFG["shots"])
print(f"tier 2 (ideal sim) done in {t_ideal:.1f}s")
P0["fake"], t_fake = run_sampler(fake, isa_sim, CFG["shots"], seed=CFG["seed"])
print(f"tier 3 (FakeSherbrooke) done in {t_fake:.1f}s")
META = {"ideal": meta_sim, "fake": meta_sim}

# %% [markdown]
# ## 6. Tier 4 — IBM hardware (`ibm_rensselaer`)
# The smaller `trials_hw` batch is submitted with a saved account (`QiskitRuntimeService.save_account(...)`), and a noise
# model built from the *live* device calibration is also simulated. The job ID is stored, so that the result can be
# collected in a later run without resubmission.

# %%
HW_JOB, HW_P0 = RES / "hw_job.json", RES / "hw_p0.json"

def get_service():
    return QiskitRuntimeService() if HW_INSTANCE is None else QiskitRuntimeService(instance=HW_INSTANCE)

if RUN_HARDWARE and not HW_JOB.exists():
    service = get_service()
    hw = service.backend(HW_BACKEND)
    circ_hw, meta_hw = build_batch(CFG["trials_hw"])
    pm_hw = generate_preset_pass_manager(optimization_level=CFG["opt_level"], backend=hw,
                                         seed_transpiler=CFG["seed"])
    isa_hw = pm_hw.run(circ_hw)
    job = SamplerV2(mode=hw).run(isa_hw, shots=CFG["shots"])
    json.dump(dict(job_id=job.job_id(), backend=HW_BACKEND, submitted=time.ctime(),
                   meta=meta_hw, stats=circuit_stats(isa_hw)), open(HW_JOB, "w"))
    print("submitted job", job.job_id(), "| circuits:", len(isa_hw))
    # live-calibration noise model of the same device (tier 3b)
    p_live, _ = run_sampler(AerSimulator.from_backend(hw), isa_hw, CFG["shots"], seed=None)
    json.dump(dict(p0=p_live.tolist(), meta=meta_hw), open(RES / "live_noise_p0.json", "w"))

if HW_JOB.exists() and not HW_P0.exists():          # a finished job is collected
    info = json.load(open(HW_JOB))
    job = get_service().job(info["job_id"])
    status = job.status()
    status = getattr(status, "name", str(status))   # Runtime returns "DONE"; some job types return an enum
    print("job", info["job_id"], "status:", status)
    if status == "DONE":
        json.dump(dict(p0=p_zero(job.result(), CFG["n_qubits"]).tolist(), meta=info["meta"],
                       stats=info["stats"], backend=info["backend"]), open(HW_P0, "w"))

for name, path in [("hardware", HW_P0), ("live_noise", RES / "live_noise_p0.json")]:
    if path.exists():
        d = json.load(open(path))
        P0[name], META[name] = np.array(d["p0"]), [tuple(m) for m in d["meta"]]
        if "stats" in d:
            STATS[name] = d["stats"]
print("tiers available:", list(P0))

# %% [markdown]
# ## 7. Calibration and metrics
# A global-depolarizing model gives $P_0 = fT + (1-f)/N$. $f$ is estimated from the calibration circuits ($T=1$), and the
# bias is corrected by $\tilde T=(P_0-(1-f)/N)/f$. This map is monotone, so the **RMSE is changed but not the ROC**.

# %%
def organize(p0, meta):
    """T_hat[template][set] arrays (trial order) and the depolarizing fidelity per template are returned."""
    out = {tn: {} for tn in TEMPLATES}
    cal = {tn: [] for tn in TEMPLATES}
    for p, (set_name, i, tn) in zip(p0, meta):
        if set_name == "CAL":
            cal[tn].append(p)
        else:
            out[tn].setdefault(set_name, []).append(p)
    fid = {tn: (np.mean(cal[tn]) - 1 / N) / (1 - 1 / N) for tn in TEMPLATES}
    out = {tn: {k: np.array(v) for k, v in d.items()} for tn, d in out.items()}
    return out, fid

def snr_equivalent(pd, tn):
    """SNR (dB) at which the exact classical NMF reaches detection probability pd."""
    return np.interp(pd, PD_CURVE[tn], snr_grid)          # PD_CURVE is increasing in SNR

def auc_diff_ci(t0q, t1q, t0c, t1c, n_boot=500, seed=0):
    """Paired bootstrap 95% CI of AUC(quantum) - AUC(classical) over the same trials."""
    b = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        i0 = b.integers(0, len(t0q), len(t0q)); i1 = b.integers(0, len(t1q), len(t1q))
        diffs.append(auc(t0q[i0], t1q[i1]) - auc(t0c[i0], t1c[i1]))
    return np.percentile(diffs, [2.5, 97.5])

rows, T_HAT = [], {}
for tier in P0:
    est, fid = organize(P0[tier], META[tier])
    T_HAT[tier] = est
    for tn in TEMPLATES:
        n = len(est[tn]["H0"])
        exact = np.concatenate([T_EXACT[tn][k][:n] for k in est[tn]])
        raw = np.concatenate(list(est[tn].values()))
        corr = np.clip((raw - (1 - fid[tn]) / N) / fid[tn], 0, 1)
        for snr in CFG["snr_db"]:
            key = f"H1@{snr:g}dB"
            t0q, t1q = est[tn]["H0"], est[tn][key]
            t0c, t1c = T_EXACT[tn]["H0"][:n], T_EXACT[tn][key][:n]
            pd_q, pd_c = pd_at_pfa(t0q, t1q, CFG["pfa"]), pd_at_pfa(t0c, t1c, CFG["pfa"])
            lo, hi = auc_diff_ci(t0q, t1q, t0c, t1c)
            rows.append(dict(tier=tier, template=tn, snr_db=snr, n_trials=n, fidelity=fid[tn],
                             rmse_raw=np.sqrt(np.mean((raw - exact) ** 2)),
                             rmse_corr=np.sqrt(np.mean((corr - exact) ** 2)),
                             auc_q=auc(t0q, t1q), auc_classical_same=auc(t0c, t1c),
                             dauc_lo=lo, dauc_hi=hi, pd_q=pd_q, pd_classical_same=pd_c,
                             loss_paired_db=snr_equivalent(pd_c, tn) - snr_equivalent(pd_q, tn)))
for tn in TEMPLATES:  # tier-1 reference rows on the full classical data set
    for snr in CFG["snr_db"]:
        t0c, t1c = T_EXACT[tn]["H0"], T_EXACT[tn][f"H1@{snr:g}dB"]
        pd_c = pd_at_pfa(t0c, t1c, CFG["pfa"])
        rows.append(dict(tier="classical", template=tn, snr_db=snr, n_trials=len(t0c), fidelity=1.0,
                         rmse_raw=0.0, rmse_corr=0.0, auc_q=auc(t0c, t1c), auc_classical_same=auc(t0c, t1c),
                         dauc_lo=0.0, dauc_hi=0.0, pd_q=pd_c, pd_classical_same=pd_c, loss_paired_db=0.0))
SUMMARY = pd.DataFrame(rows)
pd.set_option("display.precision", 3)
print(SUMMARY)

# %%
# Shot-noise theory for the ideal tier: Var(T_hat) = T(1-T)/shots.
n = CFG["trials_sim"]
exact_all = np.concatenate([T_EXACT["aware"][k][:n] for k in DATA])
rmse_theory = np.sqrt(np.mean(exact_all * (1 - exact_all)) / CFG["shots"])
rmse_meas = SUMMARY.query("tier == 'ideal' and template == 'aware'").rmse_raw.iloc[0]
print(f"ideal-sim RMSE: theory {rmse_theory:.4f}, measured {rmse_meas:.4f}")
print("Eagle circuit statistics:", STATS)

# %% [markdown]
# ## 8. Figures

# %%
tiers_q = [t for t in ["ideal", "fake", "live_noise", "hardware"] if t in T_HAT]
labels = {"ideal": "Ideal sim (shots)", "fake": "FakeSherbrooke", "live_noise": "Live noise model",
          "hardware": "ibm_rensselaer", "classical": "Classical exact"}

fig, ax = plt.subplots(1, len(tiers_q), figsize=(4 * len(tiers_q), 3.6), squeeze=False)
for a, tier in zip(ax[0], tiers_q):
    est = T_HAT[tier]["aware"]
    for k, v in est.items():
        a.plot(T_EXACT["aware"][k][:len(v)], v, ".", ms=3, label=k)
    a.plot([0, 1], [0, 1], "k--", lw=0.8); a.set_xlabel("exact NMF  T"); a.set_ylabel(r"measured $P(0^n)$")
    a.set_title(labels[tier]); a.set_xlim(0, 1); a.set_ylim(0, 1)
ax[0][0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "estimate_vs_exact.png", dpi=200); plt.close(fig)

snr_show = CFG["snr_db"][1]
fig, ax = plt.subplots(figsize=(4.6, 4))
key = f"H1@{snr_show:g}dB"
x, y = roc_curve(T_EXACT["aware"]["H0"], T_EXACT["aware"][key]); ax.plot(x, y, "k", label="Classical exact")
x, y = roc_curve(T_EXACT["free"]["H0"], T_EXACT["free"][key]); ax.plot(x, y, "k:", label="Classical, free-space template")
for tier in tiers_q:
    x, y = roc_curve(T_HAT[tier]["aware"]["H0"], T_HAT[tier]["aware"][key]); ax.plot(x, y, label=labels[tier])
ax.plot([0, 1], [0, 1], c="0.8", lw=0.8)
ax.set_xlabel(r"$P_{FA}$"); ax.set_ylabel(r"$P_D$"); ax.set_title(f"ROC, SNR = {snr_show:g} dB"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "roc.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.2, 4))
ax.plot(snr_grid, PD_CURVE["aware"], "k", label="Classical, sheath-aware")
ax.plot(snr_grid, PD_CURVE["free"], "k:", label="Classical, free-space")
mk = {"ideal": "o", "fake": "s", "live_noise": "^", "hardware": "D"}
for tier in tiers_q:
    d = SUMMARY.query("tier==@tier and template=='aware'")
    ax.plot(d.snr_db, d.pd_q, mk[tier], label=labels[tier])
ax.set_xlabel("SNR [dB]"); ax.set_ylabel(rf"$P_D$ at $P_{{FA}}$={CFG['pfa']}"); ax.set_xlim(-6, 14)
ax.legend(fontsize=7); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "pd_vs_snr.png", dpi=200); plt.close(fig)

# %% [markdown]
# ## 9. Resource scaling of the data-loading "oracle"
# Amplitude loading of an arbitrary $N=2^n$ vector costs $O(N)$ two-qubit gates. This loading cost is the bottleneck in the
# fault-tolerant budget analysis; detection fidelity, not speed-up, is therefore the subject of the study.

# %%
scale = []
for nq in range(2, 7):
    v = rng.normal(size=2**nq) + 1j * rng.normal(size=2**nq)
    u = rng.normal(size=2**nq) + 1j * rng.normal(size=2**nq)
    isa = pm_fake.run(overlap_circuit(v, u))
    scale.append(dict(n_qubits=nq, N=2**nq, two_q=two_qubit_count(isa), depth=isa.depth()))
SCALE = pd.DataFrame(scale); print(SCALE.to_string(index=False))
fig, ax = plt.subplots(figsize=(4.6, 3.6))
ax.semilogy(SCALE.N, SCALE.two_q, "o-", label="2-qubit gates (ECR)")
ax.semilogy(SCALE.N, SCALE.depth, "s-", label="depth")
ax.set_xscale("log", base=2); ax.set_xlabel("vector length N"); ax.legend(); ax.grid(alpha=0.3)
ax.set_title("Load + unload cost on Eagle")
fig.tight_layout(); fig.savefig(FIG / "scaling.png", dpi=200); plt.close(fig)

# %% [markdown]
# ## 10. Depth stress test on the noise model
# The sheath-aware experiment is repeated at $N=8,16,32$ (3, 4, 5 qubits) on FakeSherbrooke only, to determine where
# circuit depth begins to degrade detection performance (SNR fixed at the middle value).

# %%
def stress_test(nq, n_trials, snr_db, rng):
    Nn = 2 ** nq
    f_n = np.linspace(CFG["f_start"], CFG["f_stop"], Nn)
    s_n = np.array([slab_transmission(f, ne, dz, CFG["collision_freq"])[0] for f in f_n]) ** 2 \
          * np.exp(1j * 4 * np.pi * f_n * CFG["target_range"] / C0)
    sig = np.sqrt(np.vdot(s_n, s_n).real / 10 ** (snr_db / 10) / 2)
    noise = lambda: sig * (rng.normal(size=(n_trials, Nn)) + 1j * rng.normal(size=(n_trials, Nn)))
    R0 = noise()
    R1 = np.exp(1j * rng.uniform(0, 2 * np.pi, (n_trials, 1))) * s_n + noise()
    circs = [overlap_circuit(r, s_n) for r in np.vstack([R0, R1])] + \
            [overlap_circuit(s_n, s_n) for _ in range(CFG["n_cal"])]
    isa = pm_fake.run(circs)
    sampler = SamplerV2(mode=fake); sampler.options.simulator.seed_simulator = CFG["seed"]
    res = sampler.run(isa, shots=CFG["shots"]).result()
    p0 = np.array([pub.data.meas.get_counts().get("0" * nq, 0) / CFG["shots"] for pub in res])
    t0q, t1q, cal = p0[:n_trials], p0[n_trials:2 * n_trials], p0[2 * n_trials:]
    t0c, t1c = nmf(R0, s_n), nmf(R1, s_n)
    lo, hi = auc_diff_ci(t0q, t1q, t0c, t1c)
    return dict(n_qubits=nq, N=Nn, two_q=float(np.mean([two_qubit_count(c) for c in isa[:-CFG["n_cal"]]])),
                fidelity=(cal.mean() - 1 / Nn) / (1 - 1 / Nn),
                auc_classical=auc(t0c, t1c), auc_fake=auc(t0q, t1q), dauc_lo=lo, dauc_hi=hi,
                pd_classical=pd_at_pfa(t0c, t1c, CFG["pfa"]), pd_fake=pd_at_pfa(t0q, t1q, CFG["pfa"]))

STRESS = pd.DataFrame([stress_test(nq, 200, CFG["snr_db"][1], rng) for nq in (3, 4, 5)])
print(STRESS)

# %%
# ---- Results are saved -----------------------------------------------------------------
SUMMARY.to_csv(RES / "summary.csv", index=False)
SCALE.to_csv(RES / "scaling.csv", index=False)
STRESS.to_csv(RES / "stress.csv", index=False)
json.dump(dict(config=CFG, mismatch_db=mismatch_db, R_best=R_best, ne_peak=ne_peak, eta=eta, rmse_theory=rmse_theory,
               H_db=(20 * np.log10(np.abs(H))).tolist(), stats=STATS,
               versions=dict(qiskit=qiskit.__version__, aer=qiskit_aer.__version__,
                             runtime=qiskit_ibm_runtime.__version__)),
          open(RES / "run_info.json", "w"), indent=2, default=float)
print("saved:", sorted(p.name for p in RES.iterdir()))
