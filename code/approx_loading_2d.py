"""Schmidt-truncated state preparation with the two-dimensional template.

The experiment of sim_robustness.py (Schmidt-truncated loading) is repeated with the sheathed two-dimensional
(volume-integral) template of results/vie/templates_2d.npz, which was used in Campaign 2 and in the control runs. For
N = 16 and 32, 300 H0 and 300 H1 (4 dB) returns are drawn, and four loading configurations are compared (data exact or of
rank 2 or 1; template exact or of rank 1): the exact-arithmetic loss of each configuration is obtained from 10^4 classical
trials, and the device loss from the FakeNighthawk noise model (digital twin of ibm_rensselaer; free layout, optimization
level 3, 4000 shots, raw counts and M3). Losses are AUC-equivalent SNR differences against the exact NMF on the same
trials. Results are written to results/simulation/approx_loading_2d.csv.
"""
import sys, pathlib, warnings
import numpy as np, pandas as pd, mthree
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import SamplerV2
from qiskit_ibm_runtime.fake_provider import FakeNighthawk

warnings.filterwarnings("ignore", category=DeprecationWarning)
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qmf_lib import draw_returns, nmf, auc, snr_equivalent, truncated_vector, approx_overlap_circuit, two_qubit_count  # noqa: E402

ROOT = HERE.parent
RES = ROOT / "results" / "simulation"
CFG = dict(seed=2027, shots=4000, n_approx=300)
rng = np.random.default_rng(CFG["seed"] + 4)
grid = np.arange(-6, 16.01, 0.25)


def auc_curve(sv, stat, n=10000):
    """The AUC of a statistic is evaluated on the SNR grid from n classical trials per hypothesis."""
    t0 = stat(draw_returns(sv, n, 0, False, rng))
    return np.array([auc(t0, stat(draw_returns(sv, n, x, True, rng))) for x in grid])


def loss_auc_db(auc_tier, auc_exact, curve):
    """The AUC-equivalent SNR loss of a detector relative to the exact NMF is returned in dB."""
    return float(snr_equivalent(auc_exact, curve, grid) - snr_equivalent(auc_tier, curve, grid))


T2 = np.load(ROOT / "results" / "vie" / "templates_2d.npz")
fake = FakeNighthawk()
sampler = SamplerV2(mode=fake); sampler.options.simulator.seed_simulator = CFG["seed"]
mit = mthree.M3Mitigation(fake)
pm_def = generate_preset_pass_manager(optimization_level=3, backend=fake, seed_transpiler=CFG["seed"])
CONFIGS = [(None, None), (None, 1), (2, 1), (1, 1)]
cfg_name = lambda c: f"r:{'exact' if c[0] is None else c[0]} / s:{'exact' if c[1] is None else c[1]}"

rows = []
for Nn in (16, 32):
    sn = T2[f"s{Nn}"].astype(complex); sn = sn / np.linalg.norm(sn); Ma = CFG["n_approx"]
    R0a, R1a = draw_returns(sn, Ma, 0, False, rng), draw_returns(sn, Ma, 4.0, True, rng)
    ex0, ex1 = nmf(R0a, sn), nmf(R1a, sn)
    curve = auc_curve(sn, lambda R: nmf(R, sn))
    R0b, R1b = draw_returns(sn, 10000, 0, False, rng), draw_returns(sn, 10000, 4.0, True, rng)
    au_ex_big = auc(nmf(R0b, sn), nmf(R1b, sn))
    for c in CONFIGS:
        st = truncated_vector(sn, c[1])
        cl0 = np.array([abs(np.vdot(st, truncated_vector(x, c[0]))) ** 2 for x in R0b])
        cl1 = np.array([abs(np.vdot(st, truncated_vector(x, c[0]))) ** 2 for x in R1b])
        isa = pm_def.run([approx_overlap_circuit(x, sn, *c) for x in np.vstack([R0a, R1a])])
        cnt = [p.data.meas.get_counts() for p in sampler.run(isa, shots=CFG["shots"]).result()]
        nq = int(np.log2(Nn))
        maps = [mthree.utils.final_measurement_mapping(ic) for ic in isa]
        mit.cals_from_system(sorted({q for m in maps for q in m.values()}), shots=CFG["shots"])
        p_raw = np.array([d.get("0" * nq, 0) / CFG["shots"] for d in cnt])
        p_m3 = np.array([mit.apply_correction(d, m).get("0" * nq, 0.0) for d, m in zip(cnt, maps)])
        au_ex = auc(ex0, ex1)
        rows.append(dict(N=Nn, config=cfg_name(c), ecr=float(np.mean([two_qubit_count(x) for x in isa])),
                         loss_truncation_db=loss_auc_db(auc(cl0, cl1), au_ex_big, curve),
                         loss_fake_raw_db=loss_auc_db(auc(p_raw[:Ma], p_raw[Ma:]), au_ex, curve),
                         loss_fake_m3_db=loss_auc_db(auc(p_m3[:Ma], p_m3[Ma:]), au_ex, curve)))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(RES / "approx_loading_2d.csv", index=False)
