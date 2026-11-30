"""Draw the evaluation-share / competing-density figure.

Usage: python fig_density.py <fixed_eval.csv> <out.pdf>

fixed_eval.csv comes from fixed_eval_density.py.  Every row scores the first e
held-out sources (queries fixed) when the first n sources compete for the
gallery of m targets.  Best match does not depend on n, so only assignment
changes with n.

(a), (b): gain of assignment over best match in identifier-answer and in
row-answer F1 against the share e/m of gallery targets owned by the evaluated
sources, with all held-out sources competing (n = all).  Stars at x = 1 are the
closed galleries of Table I.
(c): row-answer gain with the evaluated sources fixed at 512 while the number of
competing sources grows, against the competing density n/m.
Bands: percentile bootstrap over seeds (10,000 resamples, RNG seed 0).
"""
import csv
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from paths import reference

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ORDER = ["FB--DB", "FB--YG", "ZH--EN", "FR--EN"]
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#8e5bd6"]
MARK = ["o", "s", "^", "D"]
# closed-gallery gains of Table I (identifier F1, row F1), points
CLOSED = reference("closed_gallery_plot")


def main():
    rows = list(csv.DictReader(open(sys.argv[1], newline="", encoding="utf-8")))
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 7.5,
                         "axes.linewidth": 0.6, "axes.edgecolor": "#6b6b6b",
                         "xtick.color": "#4a4a4a", "ytick.color": "#4a4a4a",
                         "axes.labelcolor": "#2b2b2b", "legend.frameon": False,
                         "legend.fontsize": 7})
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.55), constrained_layout=True)
    for i, g in enumerate(ORDER):
        mine = [r for r in rows if r["graph"] == g]
        top_n = max(int(r["competing_sources"]) for r in mine)
        full_n = sorted((r for r in mine if int(r["competing_sources"]) == top_n),
                        key=lambda r: float(r["eval_share"]))
        fixed_e = sorted((r for r in mine if int(r["eval_sources"]) == 512),
                         key=lambda r: float(r["density"]))
        for ax, key, pts, xk in ((axes[0], "d_id", full_n, "eval_share"),
                                 (axes[1], "d_row", full_n, "eval_share"),
                                 (axes[2], "d_row", fixed_e, "density")):
            xs = [float(r[xk]) for r in pts]
            ax.plot(xs, [float(r[key]) for r in pts], "-", marker=MARK[i], color=PAL[i],
                    lw=1.1, ms=3.4)
            ax.fill_between(xs, [float(r[key + "_lo"]) for r in pts],
                            [float(r[key + "_hi"]) for r in pts], color=PAL[i], alpha=0.14, lw=0)
        axes[0].plot([1.0], [CLOSED[g][0]], marker="*", color=PAL[i], ms=7, ls="none",
                     markerfacecolor="white", markeredgewidth=0.9)
        axes[1].plot([1.0], [CLOSED[g][1]], marker="*", color=PAL[i], ms=7, ls="none",
                     markerfacecolor="white", markeredgewidth=0.9)
    titles = ("(a) identifier answers", "(b) row answers", "(c) row answers, 512 evaluated")
    xlabels = ("evaluated sources / gallery targets",) * 2 + ("competing sources / gallery targets",)
    for ax, title, xl in zip(axes, titles, xlabels):
        ax.set_xscale("log")
        ax.set_xticks([0.03, 0.1, 0.3, 1.0])
        ax.set_xticklabels(["0.03", "0.1", "0.3", "1"])
        ax.set_xlabel(xl)
        ax.set_title(title, fontsize=7.5)
        ax.axhline(0, color="#9a9a9a", lw=0.6, ls=":")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_ylabel("gain over best match (points)")
    handles = [Line2D([0], [0], color=PAL[i], marker=MARK[i], lw=1.1, ms=3.4, label=g)
               for i, g in enumerate(ORDER)]
    handles.append(Line2D([0], [0], color="#555555", marker="*", ls="none", ms=7,
                          markerfacecolor="white", markeredgewidth=0.9, label="closed gallery"))
    axes[0].legend(handles=handles, loc="upper left", handlelength=1.4, labelspacing=0.3)
    fig.savefig(sys.argv[2], bbox_inches="tight")
    print("rows", len(rows))


if __name__ == "__main__":
    main()
