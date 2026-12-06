"""Two-qubit gate counts of the hardware N = 32 circuits compared with the digital-twin estimate.

Circuits of the 14 Nov. 2026 ibm_boston exact-loading batch are recompiled (same data, chains, transpiler seed and preset
pass manager as in that session) against the Heron r3 digital twin (FakeBoston), and the result is compared with the batch
mean recorded on the run day, when the same circuits were compiled against the live ibm_boston target. Results are written
to results/paired_tests/gate_twin_vs_live.json.
"""
import json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from qiskit_ibm_runtime.fake_provider import FakeBoston                      # noqa: E402
from qiskit.transpiler import generate_preset_pass_manager                    # noqa: E402
from qmf_lib import overlap_circuit, linear_chains, two_qubit_count          # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
sd = ROOT / "results" / "campaign" / "20261114-1520_ibm_boston_n32exact"
info = json.load(open(sd / "session.json")); b = info["batches"][0]
d = np.load(sd / "N32_inputs.npz", allow_pickle=True); s, meta = d["s"], d["meta"]
be = FakeBoston()
pick = np.random.default_rng(0).choice(len(meta), 48, replace=False)
pms, own, best = {}, [], []
pm_best = generate_preset_pass_manager(optimization_level=3, backend=be, initial_layout=list(linear_chains(be, 5)[0][1]),
                                       seed_transpiler=info["seed"])
for j in pick:
    k, i, l = meta[j]; l = int(l)
    c = overlap_circuit(s if k == "CAL" else d[f"R_{k}"][int(i)], s)
    if l not in pms:
        pms[l] = generate_preset_pass_manager(optimization_level=3, backend=be, initial_layout=list(b["layouts"][l]),
                                              seed_transpiler=info["seed"])
    own.append(two_qubit_count(pms[l].run(c))); best.append(two_qubit_count(pm_best.run(c)))
out = dict(session=sd.name, n_circuits=len(pick), twin_own_chains_mean=float(np.mean(own)), twin_own_chains_min=int(min(own)),
           twin_own_chains_max=int(max(own)), twin_best_chain_mean=float(np.mean(best)), live_batch_mean=float(b["ecr_mean"]))
(ROOT / "results" / "paired_tests").mkdir(exist_ok=True)
json.dump(out, open(ROOT / "results" / "paired_tests" / "gate_twin_vs_live.json", "w"), indent=1)
print(out)
