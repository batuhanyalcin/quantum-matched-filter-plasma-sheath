"""Far-field projection efficiency of the volume-integral solution.

eta = ||s|| / (sum_k |c_k|^2 ||chi_k||^2 ||E_k||^2)^(1/2) is the largest amplitude that remains after a single normalized
QLSA output over all frequency blocks is projected onto the backscatter directions (block weights beta_k proportional to
g_k = |c_k| ||chi_k|| ||E_k||, for which the bound A <= ||s|| / ||g||_2 is attained). Amplitude estimation requires 1/eta
times more solver calls. Results are written to results/vie/farfield_projection.json.
"""
import sys, time, json, numpy as np
import pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vie_lib import grid, sheathed_body, VIE2D, plane_wave, far_field
C0 = 299792458.0
CFG = dict(band=(8e9, 12e9), n_rx=16, cells_per_lambda=20, body_radius=0.05, sheath=0.05, fp_peak=10e9, nu=5e9, eps_body=4.0 + 0.4j)
out = {}
for scale in (0.5, 1.0, 1.5):
    Rt = scale * (CFG["body_radius"] + CFG["sheath"]); h = C0 / CFG["band"][1] / CFG["cells_per_lambda"]
    m = int(np.ceil(2 * Rt * 1.02 / h)); X, Y, h = grid(m, m * h)
    s, g = [], []
    t = time.time()
    for f in np.linspace(*CFG["band"], CFG["n_rx"]):
        chi = sheathed_body(X, Y, f, body_radius=scale * CFG["body_radius"], sheath=scale * CFG["sheath"],
                            fp_peak=CFG["fp_peak"], nu=CFG["nu"], eps_body=CFG["eps_body"])
        k0 = 2 * np.pi * f / C0; op = VIE2D(k0, h, m, chi)
        E, it, info = op.solve(plane_wave(X, Y, k0), tol=1e-6)
        F = far_field(E, chi, X, Y, h, k0, [np.pi])[0]
        c = 0.25 * k0 ** 2 * h ** 2
        s.append(F); g.append(c * np.linalg.norm(chi) * np.linalg.norm(E))
    s, g = np.array(s), np.array(g)
    eta = np.linalg.norm(s) / np.linalg.norm(g)
    out[scale] = dict(m=m, k0R=float(2 * np.pi * 10e9 / C0 * Rt), eta=float(eta), ae_factor=float(1 / eta),
                      cs_ratio_min=float((np.abs(s) / g).min()), cs_ratio_max=float((np.abs(s) / g).max()), secs=time.time() - t)
    print(scale, out[scale], flush=True)
json.dump(out, open(HERE.parent / "results" / "vie" / "farfield_projection.json", "w"), indent=2)
