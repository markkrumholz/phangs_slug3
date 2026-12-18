"""
Plot the distribution, over young clusters, of the CDF of the ionizing
photon rate per unit mass predicted by phangs_cluster_slug_nb.py.

The clusters used are those whose median age (logT_50 in the text
summary) is below --max-log-age (default 6.5, i.e. 10^6.5 yr). For each
such cluster, each of the 1st, ..., 99th percentiles of its marginal
posterior of log Q(H0) (from the percentile HDF5 file) is divided by its
median mass, M_50 (logM_50 in the summary), giving log10(Q(H0) / M_50) at
each percentile: the inverse of that cluster's CDF of Q(H0) / M_50. At
each percentile, the median and the 16th and 84th percentiles of these
values over all the young clusters are computed. The plot shows the
median as a solid line, with the CDF from 0 to 1 on the y axis and
log10(Q(H0) / M_50) in photon/s/Msun on the x axis, and the 16th to 84th
percentile range as a shaded band around it (horizontal, i.e. in
log10(Q(H0) / M_50) at fixed CDF).
"""

import argparse
import os.path as osp

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from compare_thilker import read_summary  # noqa: E402

HERE = osp.dirname(osp.abspath(__file__))
SUMMARY_SUFFIX = "_summary.txt"


def default_name(summary, suffix):
    """The summary's name with a final _summary.txt replaced by suffix."""
    if summary.endswith(SUMMARY_SUFFIX):
        return summary[:-len(SUMMARY_SUFFIX)] + suffix
    return osp.splitext(summary)[0] + suffix


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("summary", nargs="?",
                        default=osp.join(HERE, "phangs_cluster_slug_nblib_summary.txt"),
                        help="text summary from phangs_cluster_slug_nb.py (default: "
                        "phangs_cluster_slug_nblib_summary.txt next to this script)")
    parser.add_argument("--pcts", default=None,
                        help="percentile HDF5 file (default: the summary's name with "
                        "_summary.txt replaced by _percentiles.h5)")
    parser.add_argument("--max-log-age", type=float, default=6.5,
                        help="use clusters with log10(age_50 / yr) below this (default 6.5)")
    parser.add_argument("--out", default=None,
                        help="output file (default: the summary's name with _summary.txt "
                        "replaced by _QM_cdf.pdf)")
    args = parser.parse_args()
    pcts_file = args.pcts or default_name(args.summary, "_percentiles.h5")
    out = args.out or default_name(args.summary, "_QM_cdf.pdf")

    s = read_summary(args.summary)
    with h5py.File(pcts_file, "r") as f:
        index = f["index"][()]
        logq = f["logQ"][()]
        levels = np.asarray(f.attrs["percentiles"], dtype=float)
    pos = {idx: k for k, idx in enumerate(index)}
    rows = np.array([pos[i] for i in s["index"]])

    young = (s["logT_50"] < args.max_log_age) & np.isfinite(s["logM_50"])
    qm = logq[rows[young]] - s["logM_50"][young, None]
    qm = qm[np.all(np.isfinite(qm), axis=1)]
    lo, med, hi = np.percentile(qm, [16, 50, 84], axis=0)
    cdf = levels / 100
    print(f"{len(qm)} clusters with log age_50 < {args.max_log_age:g} (of {len(s)}); "
          f"median log10(Q/M_50) at CDF 0.16, 0.5, 0.84: "
          + ", ".join(f"{med[np.argmin(abs(levels - p))]:.2f}" for p in (16, 50, 84)))

    plt.rc("text", usetex=True)
    plt.rc("font", family="serif", size=12)
    fig, ax = plt.subplots()
    ax.fill_betweenx(cdf, lo, hi, color="C0", alpha=0.3, lw=0,
                     label=r"16th--84th percentile")
    ax.plot(med, cdf, "C0-", label="median")
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"$\log_{10}[Q(\mathrm{H}^0)/M_{50}]$ "
                  r"[photons s$^{-1}$ $M_\odot^{-1}$]")
    ax.set_ylabel("CDF")
    ax.set_title(f"{len(qm)} clusters with $T_{{50}} < 10^{{{args.max_log_age:g}}}$ yr",
                 fontsize=11)
    ax.legend(loc="upper left")
    fig.savefig(out, bbox_inches="tight")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
