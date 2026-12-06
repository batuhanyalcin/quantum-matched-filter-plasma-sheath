"""Single-column figures of the article, drawn from saved results in a print-legible style (plot_style.py).

Figures are written to figures/paper/{noise_law,sprt,loading,signatures,conditioning}.png. The chain-drift and feasibility
figures are drawn in the same style by fig_drift.py and vie_cost_projection.py.
"""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plot_style as ps

ps.apply()
ROOT = pathlib.Path(__file__).resolve().parent.parent
SIM, VIE, OUT = ROOT / "results" / "simulation", ROOT / "results" / "vie", ROOT / "figures" / "paper"
OUT.mkdir(parents=True, exist_ok=True)
law = lambda r: 5 * np.log10(1 + np.asarray(r))

# ---- loss law for signal-independent error
S = pd.read_csv(SIM / "synthetic_injection.csv")
fig, ax = plt.subplots(1, 2, figsize=ps.COL, sharey=True)
r = np.logspace(-2.5, 0.8, 100)
for a, snr in zip(ax, (4.0, 8.0)):
    a.plot(r, law(r), "k-", lw=1.2, label=r"$5\log_{10}(1+\rho^2)$")
    for mech, mk in [("shot", "o"), ("additive", "s"), ("dispersion", "^")]:
        d = S[(S.snr_db == snr) & (S.mechanism == mech)]
        a.plot(d.rho2, d.measured_loss_db, mk, mfc="none", label=mech)
    a.set_xscale("log"); a.set_xlabel(r"$\rho^2$"); a.set_title(f"SNR {snr:g} dB"); a.grid(alpha=0.3)
ax[0].set_ylabel("loss [dB]")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=12, columnspacing=0.8, handletextpad=0.3)
fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.88)); fig.savefig(OUT / "noise_law.png"); plt.close(fig)

# ---- sequential test against fixed shot budgets
SP = pd.read_csv(SIM / "sprt_ideal.csv"); N = 8          # the sequential-test study uses N = 8
fig, ax = plt.subplots(1, 2, figsize=ps.COL, sharey=True)
s_min = (N + 1) / (10 ** (0.1 / 5) - 1)
for a, snr in zip(ax, (4.0, 8.0)):
    d = SP[(SP.snr_db == snr) & (SP.rule == "fixed")]
    a.plot(d.shots_h0, d.loss_db, "o-", mfc="none", label="fixed")
    d = SP[(SP.snr_db == snr) & (SP.rule == "SPRT")]
    a.plot(0.5 * (d.shots_h0 + d.shots_h1), d.loss_db, "s", label="SPRT")
    a.axvline(s_min, ls=":", c="gray")
    a.set_xscale("log"); a.set_xlabel("shots per decision"); a.set_title(f"SNR {snr:g} dB"); a.grid(alpha=0.3)
    a.set_ylim(-0.3, 1.2)
ax[0].text(s_min * 1.15, 0.95, r"$S_{\min}$", color="gray")
ax[0].set_ylabel("loss [dB]"); ax[0].legend(loc="upper right")
fig.tight_layout(w_pad=0.6); fig.savefig(OUT / "sprt.png"); plt.close(fig)

# ---- Schmidt-truncated loading with the two-dimensional template (approx_loading_2d.py)
A = pd.read_csv(SIM / "approx_loading_2d.csv") if (SIM / "approx_loading_2d.csv").exists() else pd.read_csv(SIM / "approx_loading.csv")
fig, ax = plt.subplots(1, 2, figsize=ps.COL, sharey=True)
short = {"r:exact / s:exact": "exact", "r:exact / s:1": "template\nrank 1", "r:2 / s:1": "data 2,\ntempl. 1",
         "r:1 / s:1": "both\nrank 1"}
for a, Nn in zip(ax, (16, 32)):
    d = A[A.N == Nn]
    a.plot(d.ecr, d.loss_truncation_db, "o", mfc="none", ms=6, label="truncation only", zorder=3)
    a.plot(d.ecr, d.loss_fake_raw_db, "s", ms=4, label="device model", zorder=3)
    for _, row in d.iterrows():
        low = max(row.loss_truncation_db, row.loss_fake_raw_db) < 0.5
        a.annotate(short.get(row.config, row.config), (row.ecr, max(row.loss_truncation_db, row.loss_fake_raw_db)),
                   fontsize=10, xytext=(0, 9) if low else (-9, 0), textcoords="offset points",
                   ha="center" if low else "right", va="bottom" if low else "center", linespacing=0.85, zorder=4,
                   bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    span = d.ecr.max() - d.ecr.min()
    a.set_xlim(d.ecr.min() - 0.75 * span, d.ecr.max() + 0.2 * span); a.set_ylim(-0.3, 4.4)
    a.set_xticks([t for t in a.get_xticks() if 0 <= t <= d.ecr.max() + 0.2 * span])   # only non-negative gate counts are labelled
    a.set_xlabel("two-qubit gates"); a.set_title(f"N = {Nn}"); a.grid(alpha=0.3)
ax[0].set_ylabel("loss [dB]"); ax[1].legend(loc="upper right", fontsize=10, handletextpad=0.3, borderaxespad=0.3)
fig.tight_layout(w_pad=0.6); fig.savefig(OUT / "loading.png"); plt.close(fig)

# ---- two-dimensional backscatter signatures, sheathed and bare body, N = 32
T = np.load(VIE / "templates_2d.npz"); f = np.linspace(8, 12, 32)
fig, ax = plt.subplots(1, 2, figsize=ps.COL)
for key, lab, mk in (("s32", "sheathed", "o"), ("bare32", "bare body", "s")):
    ax[0].plot(f, 20 * np.log10(np.abs(T[key])), mk + "-", ms=4, mfc="none" if mk == "s" else None, label=lab)
    ax[1].plot(f, np.unwrap(np.angle(T[key])), mk + "-", ms=4, mfc="none" if mk == "s" else None, label=lab)
ax[0].set_ylabel(r"$|F(\pi)|$ [dB]"); ax[1].set_ylabel("phase [rad]")
for a in ax:
    a.set_xlabel("frequency [GHz]"); a.grid(alpha=0.3)
ax[0].legend(loc="lower left")
fig.tight_layout(w_pad=0.6); fig.savefig(OUT / "signatures.png"); plt.close(fig)

# ---- operator conditioning
D = pd.read_csv(VIE / "conditioning_dense.csv"); M = pd.read_csv(VIE / "conditioning_scaling.csv")
inv_lossless = float(D[D.eps_body == "(4+0j)"].inv_norm.iloc[0])
fig, ax = plt.subplots(1, 2, figsize=ps.COL)
d = D[np.isfinite(D.bound)]
ax[0].loglog(d.gamma, d.inv_norm, "o", label=r"$\|A^{-1}\|$")
ax[0].loglog(d.gamma, d.bound, "s", mfc="none", label="bound")
ax[0].axhline(inv_lossless, ls=":", c="C3")
ax[0].text(d.gamma.min() * 1.6, inv_lossless * 1.3, "lossless body", color="C3", ha="left", fontsize=12)
ax[0].set_xlabel(r"$\gamma$"); ax[0].grid(alpha=0.3)
g = M[M.f_GHz == 10.0] if (M.f_GHz == 10.0).any() else M
for fq, gg in g.groupby("f_GHz"):
    ax[1].loglog(gg.kR, gg.kappa_eff, "o-", label=r"$\kappa_{\rm eff}$")
    ax[1].loglog(gg.kR, gg.gmres_iters, "s--", mfc="none", label="GMRES iters")
ax[1].set_xlabel(r"$k_0R$"); ax[1].grid(alpha=0.3)
h, l = ax[0].get_legend_handles_labels(); h2, l2 = ax[1].get_legend_handles_labels()
fig.legend(h + h2, l + l2, loc="upper center", ncol=4, frameon=False, fontsize=12, columnspacing=0.8, handletextpad=0.3)
fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.88)); fig.savefig(OUT / "conditioning.png"); plt.close(fig)
print("saved", sorted(p.name for p in OUT.glob("*.png")))
