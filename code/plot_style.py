"""Matplotlib style for single-column IEEE figures.

A two-panel figure drawn COL = 7.0 in wide is printed at the 3.5-in column width (scale 0.5), so that labels, tick labels and
legends are printed at about 7.5 pt, 7 pt and 6 pt, respectively.
"""
import matplotlib as mpl

COL = (7.0, 3.0)          # two panels side by side, one column wide in print
COL1 = (4.6, 3.0)         # single panel, one column wide in print

RC = {"font.size": 15, "axes.labelsize": 15, "axes.titlesize": 14, "xtick.labelsize": 14, "ytick.labelsize": 14,
      "legend.fontsize": 12, "legend.handlelength": 1.5, "legend.borderpad": 0.3, "legend.labelspacing": 0.25,
      "lines.markersize": 6, "lines.linewidth": 1.6, "axes.linewidth": 1.0, "savefig.dpi": 300,
      "savefig.bbox": "tight", "savefig.pad_inches": 0.03}


def apply():
    """The style is applied globally."""
    mpl.rcParams.update(RC)


def context():
    """A context manager is returned in which the style is applied."""
    return mpl.rc_context(RC)
