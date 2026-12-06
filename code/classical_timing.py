"""Measured wall-clock time of the classical comparator: FFT-GMRES on the sheathed-cylinder volume-integral problem
(vie_feasibility.py), 16 frequencies from 8 to 12 GHz, at the three computed sizes (scale 0.5, 1 and 1.5; k0R = 10, 21 and
31 at 10 GHz), with restart length 1500 and relative tolerance 1e-6.

Each frequency is solved from a cold start (operator assembly and GMRES) and timed with time.perf_counter. A detection
decision requires all 16 solves, so the per-decision time is their sum. Results are written to
results/vie/classical_timing.csv and results/vie/classical_timing.json (with a description of the machine).
"""
import json, os, pathlib, platform, sys, time
import numpy as np, pandas as pd, scipy

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vie_lib import grid, sheathed_body, VIE2D, plane_wave  # noqa: E402

C0 = 299792458.0
CFG = dict(f_c=10e9, band=(8e9, 12e9), n_rx=16, cells_per_lambda=20, body_radius=0.05, sheath=0.05,
           fp_peak=10e9, nu=5e9, eps_body=4.0 + 0.4j)
RES = HERE.parent / "results" / "vie"
freqs = np.linspace(*CFG["band"], CFG["n_rx"])


def solve_timed(f, scale):
    """One frequency is solved at the given size; the matrix size, iteration count and wall-clock time are returned."""
    t0 = time.perf_counter()
    Rt = scale * (CFG["body_radius"] + CFG["sheath"])
    h = C0 / CFG["band"][1] / CFG["cells_per_lambda"]
    m = int(np.ceil(2 * Rt * 1.02 / h))
    X, Y, h = grid(m, m * h)
    chi = sheathed_body(X, Y, f, body_radius=scale * CFG["body_radius"], sheath=scale * CFG["sheath"],
                        fp_peak=CFG["fp_peak"], nu=CFG["nu"], eps_body=CFG["eps_body"])
    k0 = 2 * np.pi * f / C0
    op = VIE2D(k0, h, m, chi)
    E, it, info = op.solve(plane_wave(X, Y, k0), tol=1e-6)
    return dict(m=m, iters=int(it), seconds=time.perf_counter() - t0)


def cpu_name():
    """The processor model is read from /proc/cpuinfo where available."""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


rows = []
for scale in (0.5, 1.0, 1.5):
    for f in freqs:
        r = solve_timed(f, scale)
        rows.append(dict(scale=scale, f_GHz=f / 1e9, kR_fc=2 * np.pi * CFG["f_c"] / C0 * scale * (CFG["body_radius"] + CFG["sheath"]), **r))
        print(f"scale {scale}: {f / 1e9:5.2f} GHz, m {r['m']}, {r['iters']} iterations, {r['seconds']:.2f} s", flush=True)
D = pd.DataFrame(rows); D.to_csv(RES / "classical_timing.csv", index=False)
per = D.groupby("scale").agg(kR_fc=("kR_fc", "first"), m=("m", "first"), seconds=("seconds", "sum"), iters_max=("iters", "max")).reset_index()
machine = dict(cpu=cpu_name(), logical_cpus=os.cpu_count(), python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
json.dump(dict(machine=machine, per_decision=per.to_dict(orient="records")), open(RES / "classical_timing.json", "w"), indent=1)
print(machine); print(per.to_string())
