"""
analytics_utils.py
------------------
Small helper functions shared by both assignment topics.
I kept these here so the two main scripts stay readable and so the
same definitions (IQR fences, Haar transform, ECDF, etc.) are used
consistently in both studies.

Author : Roll No. 12413028
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier

ROLL_NO = 12413028


# ---------------------------------------------------------------------------
# Plot style - loosely following Tufte: no top/right spines, light grid only
# on the value axis, muted colours, one accent colour for the thing that
# matters in each chart.
# ---------------------------------------------------------------------------
GREY = "#7f7f7f"
DARK = "#333333"
ACCENT = "#c0392b"      # used sparingly, only to highlight
BLUE = "#2c6e9b"
PALETTE = ["#2c6e9b", "#d98c2b", "#4f9a6b", "#8e5ba8", "#b5523b", "#6b7b8c", "#c9a227"]


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,           # high-res for the printed report
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "axes.edgecolor": GREY,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "xtick.color": DARK,
        "ytick.color": DARK,
        "legend.frameon": False,
    })


def section(title):
    """Prints a clear header in the console log so the printed output is easy to follow."""
    line = "=" * 78
    print(f"\n{line}\n{title}\n{line}")


# ---------------------------------------------------------------------------
# Outlier detection
# ---------------------------------------------------------------------------
def zscore_flags(s, thr=3.0):
    z = (s - s.mean()) / s.std(ddof=0)
    return z.abs() > thr


def iqr_fences(s, k=1.5):
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def tukey_flags(s, k=1.5):
    lo, hi = iqr_fences(s, k)
    return (s < lo) | (s > hi)


# ---------------------------------------------------------------------------
# Smoothing by binning (equal-frequency bins, smoothing by bin means / medians
# / boundaries)  - textbook "noise smoothing"
# ---------------------------------------------------------------------------
def smooth_by_binning(s, n_bins=10, method="mean"):
    bins = pd.qcut(s.rank(method="first"), q=n_bins, labels=False)
    out = s.copy().astype(float)
    for b in np.unique(bins):
        idx = bins == b
        vals = s[idx]
        if method == "mean":
            out[idx] = vals.mean()
        elif method == "median":
            out[idx] = vals.median()
        elif method == "boundary":
            lo, hi = vals.min(), vals.max()
            out[idx] = np.where((vals - lo) <= (hi - vals), lo, hi)
    return out, bins


# ---------------------------------------------------------------------------
# ECDF
# ---------------------------------------------------------------------------
def ecdf(x):
    x = np.sort(np.asarray(x))
    y = np.arange(1, len(x) + 1) / len(x)
    return x, y


# ---------------------------------------------------------------------------
# Haar wavelet transform (written by hand so no extra library is needed).
# Length of the signal must be a power of 2.
# ---------------------------------------------------------------------------
def haar_dwt(x):
    x = np.asarray(x, dtype=float).copy()
    n = len(x)
    assert n & (n - 1) == 0, "length must be a power of 2"
    out = x.copy()
    length = n
    while length > 1:
        half = length // 2
        a = (out[0:length:2] + out[1:length:2]) / np.sqrt(2)   # averages
        d = (out[0:length:2] - out[1:length:2]) / np.sqrt(2)   # details
        out[:half], out[half:length] = a, d
        length = half
    return out


def haar_idwt(c):
    c = np.asarray(c, dtype=float).copy()
    n = len(c)
    length = 2
    while length <= n:
        half = length // 2
        a, d = c[:half].copy(), c[half:length].copy()
        c[0:length:2] = (a + d) / np.sqrt(2)
        c[1:length:2] = (a - d) / np.sqrt(2)
        length *= 2
    return c


def haar_compress(x, keep):
    """Keeps the `keep` largest-magnitude Haar coefficients and reconstructs."""
    c = haar_dwt(x)
    idx = np.argsort(np.abs(c))[::-1]
    c_kept = np.zeros_like(c)
    c_kept[idx[:keep]] = c[idx[:keep]]
    return haar_idwt(c_kept), c


# ---------------------------------------------------------------------------
# Supervised (entropy-based) discretisation.
# A shallow decision tree with the entropy criterion picks the cut points that
# give the largest information gain w.r.t. the class label.
# ---------------------------------------------------------------------------
def entropy_cutpoints(x, y, max_bins=4, min_leaf=0.05, seed=ROLL_NO):
    x = np.asarray(x).reshape(-1, 1)
    tree = DecisionTreeClassifier(criterion="entropy", max_leaf_nodes=max_bins,
                                  min_samples_leaf=min_leaf, random_state=seed)
    tree.fit(x, y)
    thr = tree.tree_.threshold[tree.tree_.feature >= 0]
    return np.sort(thr)


def entropy(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return -(p * np.log2(p)).sum()


def info_gain(x_binned, y):
    base = entropy(pd.Series(y).value_counts(normalize=True))
    cond = 0.0
    for b, grp in pd.DataFrame({"b": x_binned, "y": y}).groupby("b", observed=True):
        cond += len(grp) / len(y) * entropy(grp["y"].value_counts(normalize=True))
    return base - cond


# ---------------------------------------------------------------------------
# Small helpers for the Tufte-style dashboard
# ---------------------------------------------------------------------------
def direct_label(ax, x, y, text, color=DARK, **kw):
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=8, color=color, **kw)


def eta_squared(groups):
    allv = np.concatenate(groups)
    grand = allv.mean()
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_total = ((allv - grand) ** 2).sum()
    return ss_between / ss_total
