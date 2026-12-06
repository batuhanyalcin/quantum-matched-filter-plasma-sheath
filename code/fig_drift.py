"""Campaign-1 chain figure, drawn from results/campaign_drift.csv and campaign_layouts.csv (written by hw_analysis.py),
so that it can be redrawn without the bootstrap being repeated.

Left:  calibrated fidelity f of the chains re-measured on Days 2-4 (the same chains on each day); grey band: dead chains
       (f < 0.15).
Right: f predicted by the live-calibration noise model (an Aer model built from the reported calibration of the session and
       run on the executed, transpiled circuits) against the measured f, for every Campaign-1 chain measurement. Unlike the
       reported error score, the prediction refers to the qubits that were actually used; on ibm_rensselaer some circuits
       were routed off their requested chain (chain [10, 11, 12, 22] was measured on qubit 21 instead of 22).
"""
import pathlib, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plot_style as ps  # noqa: E402

RES = HERE.parent / "results"; FIG = HERE.parent / "figures" / "hw"; FIG.mkdir(parents=True, exist_ok=True)
SUM = pd.read_csv(RES / "campaign_summary.csv"); LAYS = pd.read_csv(RES / "campaign_layouts.csv")
DR = pd.read_csv(RES / "campaign_drift.csv")
L1 = LAYS[LAYS.session.isin(SUM.loc[SUM.template != "2d", "session"])]      # Campaign 1 (one-dimensional template)

# one colour and marker per device (as in fig_campaign2.py)
COL = {"ibm_rensselaer": "C3", "ibm_fez": "C0", "ibm_pittsburgh": "C4", "ibm_boston": "C2"}
MK = {"ibm_rensselaer": "o", "ibm_fez": "^", "ibm_pittsburgh": "s", "ibm_boston": "v"}
STY = {8: dict(fillstyle="full"), 16: dict(fillstyle="full", mfc="white"), 32: dict(fillstyle="bottom", mfcalt="white")}
DEAD, GAP, DAYS = 0.15, 0.25, (2, 3, 4)

with ps.context():
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.25), sharey=True, gridspec_kw=dict(width_ratios=[1.0, 1.08]))

    # left panel: day-to-day drift of the same chains
    a = ax[0]
    a.axhspan(-0.05, DEAD, color="0.88", lw=0, zorder=0)
    a.text(3.0, 0.112, f"dead ($f<{DEAD}$)", ha="center", va="center", fontsize=10.5, color="0.35")
    for _, r in DR.iterrows():
        bk, N = r.backend, int(r.N)
        x = np.array(DAYS) + (0.09 if N == 16 else -0.09)
        y = [r[f"f_raw_day{d}"] for d in DAYS]
        a.plot(x, y, "-", color=COL[bk], alpha=0.45, lw=1.0, zorder=1)
        a.plot(x, y, MK[bk], color=COL[bk], ms=5.5, mew=1.1, zorder=2, **STY[N])
    a.set_xticks(DAYS); a.set_xticklabels([f"Day {d}" for d in DAYS]); a.set_xlim(1.6, 4.4)
    a.set_ylim(-0.03, 1.0); a.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    a.set_ylabel("calibrated fidelity $f$"); a.grid(alpha=0.3)

    # right panel: live-calibration noise model against hardware, for every Campaign-1 chain measurement
    b = ax[1]
    xx = np.linspace(0, 1, 2)
    b.fill_between(xx, -0.05, xx - GAP, color="C3", alpha=0.08, lw=0, zorder=0)
    b.plot(xx, xx, "k--", lw=0.9, zorder=1)
    b.plot(xx, xx - GAP, ":", color="0.4", lw=0.9, zorder=1)
    for (bk, N), g in L1.groupby(["backend", "N"]):
        b.plot(g.f_live_model, g.f_raw, MK[bk], color=COL[bk], ms=5.5, mew=1.0, alpha=0.85, zorder=2, **STY[int(N)])
    gap = L1.f_live_model - L1.f_raw
    b.text(0.03, 0.97, f"{int((gap > GAP).sum())} of {len(L1)} overrated\nby $>{GAP}$", transform=b.transAxes,
           ha="left", va="top", fontsize=11)
    # the dead chain with the best reported error score (ibm_rensselaer, N = 16) on Days 2-4 is marked
    best = DR[(DR.backend == "ibm_rensselaer") & (DR.N == 16)].sort_values("score_day2").iloc[0]
    sel = L1[(L1.backend == "ibm_rensselaer") & (L1.qubits == best.qubits) & L1.session.str.contains("day[234]")]
    b.annotate("best-scored\nchain", xy=(sel.f_live_model.mean(), sel.f_raw.mean() + 0.03), xytext=(0.80, 0.235),
               fontsize=11, ha="center", va="center",
               arrowprops=dict(arrowstyle="->", lw=0.9, color="0.2", shrinkA=2, shrinkB=3))
    b.set_xlim(0, 1); b.set_xlabel("$f$ predicted by vendor noise model"); b.grid(alpha=0.3)

    handles = [Line2D([], [], ls="", marker=MK[k], color=COL[k], ms=6, label=k.replace("ibm_", ""))
               for k in ("ibm_rensselaer", "ibm_fez", "ibm_pittsburgh", "ibm_boston")]
    handles += [Line2D([], [], ls="", marker="o", color="0.3", ms=6, label="$N=8$"),
                Line2D([], [], ls="", marker="o", color="0.3", mfc="white", mew=1.1, ms=6, label="16"),
                Line2D([], [], ls="", marker="o", color="0.3", fillstyle="bottom", mfc="0.3", mfcalt="white",
                       mew=1.1, ms=6, label="32")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.965), ncol=7, frameon=False,
               columnspacing=0.8, handletextpad=0.15, fontsize=12)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(FIG / "chain_drift.png")
print("saved", FIG / "chain_drift.png", f"({int((gap > GAP).sum())} of {len(L1)} chain measurements overrated by > {GAP};"
      f" best-scored chain {best.qubits})")
