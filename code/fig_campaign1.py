"""Campaign-1 batch figure: the detection loss at 8 dB per batch for the screened chains (bars) and for all chains
(crosses). The figure is drawn from results/campaign_summary.csv (written by hw_analysis.py), so that it can be redrawn
without the bootstrap being repeated. Per-chain fidelities are shown by fig_drift.py.
"""
import pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE.parent / "results"; FIG = HERE.parent / "figures" / "hw"; FIG.mkdir(parents=True, exist_ok=True)
SUM = pd.read_csv(RES / "campaign_summary.csv")
plt.rcParams.update({"font.size": 13, "axes.labelsize": 13, "axes.titlesize": 13, "xtick.labelsize": 12,
                     "ytick.labelsize": 12, "legend.fontsize": 11})
SUM = SUM[SUM.template != "2d"].reset_index(drop=True)                     # Campaign 1 (one-dimensional template)

fig, ax = plt.subplots(figsize=(7.2, 6.2))
hw = SUM[SUM.readout == "raw"]
scr = hw[hw.selection == "screened"].reset_index(drop=True)
alc = hw[hw.selection == "all chains"].reset_index(drop=True)
date = scr.session.str[4:6] + "/" + scr.session.str[6:8]
lab = [f"{b.replace('ibm_', '')} {d}  N={n}" + (" rank-1" if lo == "rank1" else "")
       for b, d, n, lo in zip(scr.backend, date, scr.N, scr.loading)]
y = np.arange(len(scr))[::-1]
XMAX = 1.6
ax.barh(y, scr.loss_db_8.clip(upper=XMAX), color="C0", height=0.6, label="screened chains")
ax.plot(alc.loss_db_8.clip(upper=XMAX), y, "x", color="C3", ms=6, label="all chains (clipped at 1.6 dB)")
for yi, v in zip(y, alc.loss_db_8):
    if v > XMAX:
        ax.text(XMAX + 0.02, yi, f"{v:.1f}", va="center", fontsize=11, color="C3")
ax.axvline(0, color="k", lw=0.6)
ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=11)
ax.set_xlim(-0.4, XMAX + 0.25)
ax.set_xlabel("detection loss at 8 dB [dB], raw counts"); ax.grid(alpha=0.3, axis="x")
ax.set_title("Campaign 1: loss per batch"); ax.legend(fontsize=11, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "campaign1_losses.png", dpi=200, bbox_inches="tight")
print("saved", FIG / "campaign1_losses.png")
