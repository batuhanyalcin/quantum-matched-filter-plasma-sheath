"""Two-qubit gate counts of the N = 32 overlap circuits for a free layout and for a forced linear five-qubit chain.

The comparison accounts for the difference between the gate counts of the hardware campaigns (forced linear chains; about 94
and 61 gates for exact and rank-one template loading) and those of the Schmidt-loading study (Nighthawk model, free layout;
about 60 and 40 gates): routing a five-qubit state preparation onto a line requires SWAP gates that are avoided on a
two-dimensional lattice. Results are written to results/simulation/gate_counts_layout.csv.
"""
import pathlib, numpy as np, pandas as pd
from qiskit_ibm_runtime.fake_provider import FakeNighthawk, FakeBoston, FakePittsburgh
from qiskit.transpiler import generate_preset_pass_manager
from qmf_lib import overlap_circuit, approx_overlap_circuit, linear_chains, two_qubit_count
ROOT = pathlib.Path(__file__).resolve().parent.parent
d = np.load(ROOT / "results/campaign/20261114-1520_ibm_boston_n32exact/N32_inputs.npz", allow_pickle=True)
s, R = d["s"], d["R_H1@8dB"][:6]
rows = []
for be in (FakeNighthawk(), FakePittsburgh(), FakeBoston()):
    chain = list(linear_chains(be, 5)[0][1])
    for lay_name, lay in (("free layout", None), ("forced linear chain", chain)):
        pm = generate_preset_pass_manager(optimization_level=3, backend=be, initial_layout=lay, seed_transpiler=2028)
        ex = np.mean([two_qubit_count(pm.run(overlap_circuit(r, s))) for r in R])
        r1 = np.mean([two_qubit_count(pm.run(approx_overlap_circuit(r, s, None, 1))) for r in R])
        rows.append(dict(device=be.name, layout=lay_name, exact=ex, rank1=r1, saving=1 - r1 / ex))
df = pd.DataFrame(rows); df.to_csv(ROOT / "results/simulation/gate_counts_layout.csv", index=False); print(df.round(2).to_string())
