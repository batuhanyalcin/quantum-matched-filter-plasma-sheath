"""Campaign-2 figure: the detection loss at 8 dB per batch (screened chains, 95% intervals) and the calibrated fidelity
of every chain. The figure is drawn from results/campaign_summary.csv and campaign_layouts.csv (written by hw_analysis.py),
so that it can be redrawn without the bootstrap being repeated.
"""
import pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE.parent / "results"; FIG = HERE.parent / "figures" / "hw"; FIG.mkdir(parents=True, exist_ok=True)
SUM = pd.read_csv(RES / "campaign_summary.csv"); LAYS = pd.read_csv(RES / "campaign_layouts.csv")
plt.rcParams.update({"font.size": 13, "axes.labelsize": 13, "axes.titlesize": 13, "xtick.labelsize": 12,
                     "ytick.labelsize": 12, "legend.fontsize": 11})
C2_MASK = SUM.template == "2d"
SUM2 = SUM[C2_MASK].reset_index(drop=True)
LAYS2 = LAYS[LAYS.session.isin(SUM2.session)].reset_index(drop=True)
if len(SUM2):
    s2 = SUM2[(SUM2.readout == "raw") & (SUM2.selection == "screened")].reset_index(drop=True)
    s2 = s2.sort_values(["N", "backend", "session", "loading"]).reset_index(drop=True)
    if "loss_clo_8" in s2:          # the wider of the trial and the chain (cluster) bootstrap intervals is used
        s2["loss_lo_8"] = np.fmin(s2.loss_lo_8, s2.loss_clo_8.fillna(np.inf))
        s2["loss_hi_8"] = np.fmax(s2.loss_hi_8, s2.loss_chi_8.fillna(-np.inf))
    # one colour per device, as in fig_drift.py
    colb = {"ibm_rensselaer": "C3", "ibm_marrakesh": "C1", "ibm_boston": "C2", "ibm_kingston": "C5", "ibm_fez": "C0",
            "ibm_pittsburgh": "C4"}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw=dict(width_ratios=[1.15, 1]))
    y = np.arange(len(s2))[::-1]
    labs = [f"{b.replace('ibm_', '')} {se[4:6]}/{se[6:8]} N={n}" + (" rank-1" if lo == "rank1" else "")
            for b, se, n, lo in zip(s2.backend, s2.session, s2.N, s2.loading)]
    ax[0].errorbar(s2.loss_db_8, y, xerr=[s2.loss_db_8 - s2.loss_lo_8, s2.loss_hi_8 - s2.loss_db_8], fmt="none",
                   ecolor="gray", lw=1)
    ax[0].scatter(s2.loss_db_8, y, c=[colb.get(b, "k") for b in s2.backend],
                  marker="o", s=[40 if lo == "exact" else 60 for lo in s2.loading], zorder=3)
    ax[0].axvline(0, c="k", lw=0.8); ax[0].set_yticks(y); ax[0].set_yticklabels(labs, fontsize=11)
    ax[0].set_xlabel("loss at 8 dB [dB] (screened chains, 95% CI)"); ax[0].grid(alpha=0.3, axis="x")
    ax[0].set_title("Campaign 2: 2-D template")
    L2 = LAYS2.merge(s2[["session", "N", "loading"]].assign(row=y), on=["session", "N", "loading"])
    for kept, mfc in ((True, None), (False, "none")):
        g = L2[L2.kept == kept]
        ax[1].scatter(g.f_raw, g.row, c=[colb.get(b, "k") for b in g.backend] if kept else "none",
                      edgecolors=[colb.get(b, "k") for b in g.backend], s=22)
    ax[1].scatter([], [], c="gray", s=22, label="kept")
    ax[1].scatter([], [], c="none", edgecolors="gray", s=22, label="removed")
    ax[1].set_yticks(y); ax[1].set_yticklabels([]); ax[1].set_xlabel("calibrated fidelity $f$ (raw counts)")
    ax[1].set_xlim(0, 1.55); ax[1].set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax[1].axvline(1.0, c="k", lw=0.6)
    ax[1].grid(alpha=0.3); ax[1].legend(fontsize=11, loc="lower right", handletextpad=0.1, borderpad=0.3)
    ax[1].set_title("Per-chain fidelity")
    fig.tight_layout(); fig.savefig(FIG / "campaign2_losses.png", dpi=200)
    print("saved", FIG / "campaign2_losses.png")
