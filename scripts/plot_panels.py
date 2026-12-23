"""Shared layout for a compact row of dataset plots."""

import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, MaxNLocator, NullLocator


# Keep the same marker, line and color for each codec across all figures.
CODEC_STYLES = {
    "ZFP": ("#3C4248", "s", "-."),
    "PFPL": ("#FB9700", "v", "--"),
    "SPERR": ("#93999F", "o", ":"),
    "SZ3": ("#1F77B4", "^", "--"),
    "Falcons": ("#D62728", "D", "-"),
    "HPEZ": ("#168268", "P", "-."),
    "MGARD-X": ("#a8437b", "X", ":"),
    "TTHRESH v2 RR1": ("#80602d", "h", "--"),
    "DCTZ RR1": ("#5f5598", "p", "-"),
}
COLORS = {name: style[0] for name, style in CODEC_STYLES.items()}
MARKERS = {name: style[1] for name, style in CODEC_STYLES.items()}
LINESTYLES = {name: style[2] for name, style in CODEC_STYLES.items()}


def panel_row(count, *, sharey=False):
    width = 2.4 * count + 0.6
    fig, axes = plt.subplots(1, count, figsize=(width, 3.05), squeeze=False, sharey=sharey)
    fig.subplots_adjust(left=0.85 / width, right=1 - 0.16 / width,
                        bottom=0.2, top=0.76, wspace=0.35)
    return fig, axes[0]


def compact_axis(ax, title):
    ax.set(xlabel="", ylabel="")
    ax.set_title(title, fontsize=10, pad=6)
    ax.tick_params(axis="both", labelsize=8, pad=2)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
    if ax.get_yscale() == "log":
        ax.yaxis.set_major_locator(LogLocator(numticks=5))
        ax.yaxis.set_minor_locator(NullLocator())
    elif ax.get_yscale() == "symlog":
        ax.yaxis.get_major_locator().set_params(numticks=5)
        ax.yaxis.set_minor_locator(NullLocator())
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))


def label_row(fig, xlabel, ylabel):
    fig.supxlabel(xlabel, y=0.035, fontsize=9.5)
    fig.supylabel(ylabel, x=0.015, y=0.48, fontsize=9.5)
