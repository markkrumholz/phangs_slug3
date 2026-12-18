"""
Infer star cluster masses, ages, extinctions, and metallicities for the
PHANGS-HST DR5 machine-classified class 1+2 cluster catalog with
cluster_slug.

For each cluster this script

1. converts the catalog's apparent Vega magnitudes to absolute magnitudes
   using the catalog's distance modulus;
2. finds the 5 nearest neighbors of its photometry in the cluster_slug
   default library twice: with distances in units of the photometric
   errors ("errors" norm), and in mag ("Euclidean" norm);
3. draws the sample points and weights of its posterior with
   conditional_sample;
4. builds a KDE from those points, marginalizes it down to each physical
   quantity in turn, and computes percentiles of each marginal PDF.

Outputs, written to the directory holding this script:

- a plain text summary, one line per cluster: index, galaxy, distance to
  the 5th nearest neighbor in each of the two norms, and the
  5/16/50/84/95th percentiles of log
  mass, log age, A_V, and [Fe/H];
- an HDF5 file with one group per cluster, named by its catalog index,
  holding the "points" and "weights" returned by conditional_sample, and
  the distances to its 5 nearest neighbors in each norm ("dist_err" and
  "dist_euc").

The prior in mass and age is d^2N / dM dT ~ M^alpha_M max(T, T_break)^alpha_T,
with alpha_M = -1.5, T_break = 10^6.5 yr, and alpha_T = -0.5 by default
(all three can be set on the command line); it is flat in A_V and [Fe/H]
(i.e. the library's own uniform distributions of these are kept).

The cluster_slug default library is used unless another is given with
--library.

Each band's library filter is chosen per cluster from the instrument
PHANGS_OBS_SUMMARY gives for it (WFC3/UVIS or ACS/WFC). Clusters with
photometry missing (NaN) in some bands are fit using only the bands they
have. Each distinct combination of filters gets its own filter set.
"""

import argparse
import os.path as osp
import sys
import time

import astropy.units as u
import h5py
import numpy as np
from astropy.io import fits

# Make slugpy importable from the slug3 checkout
SLUG_DIR = osp.expanduser("~/Dropbox/Projects/slug3")
sys.path.insert(0, SLUG_DIR)
from slugpy import cluster_slug  # noqa: E402
from slugpy.kde import KDE  # noqa: E402

# Paths
HERE = osp.dirname(osp.abspath(__file__))
CATALOG = osp.join(HERE, "hlsp_phangs-cat_hst_acs-uvis_dr5-targets_v1_machine-class1+2-primary.fits")

# Map from the catalog's band names, and the instrument each band was
# observed with, to the library's filter names. The instrument comes from
# the first five fields of PHANGS_OBS_SUMMARY ("UVIS" for WFC3/UVIS,
# "WFC" for ACS/WFC), in the order of BANDS. B is WFC3 F438W or ACS
# F435W; V and I are F555W and F814W on either instrument (despite the
# README, some galaxies have V and I from ACS); NUV and U are always WFC3.
BANDS = {"NUV": {"UVIS": "HST.WFC3_UVIS1.F275W"},
         "U": {"UVIS": "HST.WFC3_UVIS1.F336W"},
         "B": {"UVIS": "HST.WFC3_UVIS1.F438W", "WFC": "HST.ACS_WFC.F435W"},
         "V": {"UVIS": "HST.WFC3_UVIS1.F555W", "WFC": "HST.ACS_WFC.F555W"},
         "I": {"UVIS": "HST.WFC3_UVIS1.F814W", "WFC": "HST.ACS_WFC.F814W"}}

# Number of nearest neighbors to find
N_NEIGHBOR = 5

# Library PDFs giving the range of each inference quantity, and the
# transformation to the variable cluster_slug uses for it
LIBRARY_PDFS = {"mass": ("cmf", np.log10), "age": ("outTimeDist", np.log10),
                "A_V": ("avDist", float), "metallicity": ("fehDist", float)}

# Percentiles to compute, and the inference quantities with the labels
# used for them in the text output
PERCENTILES = [5, 16, 50, 84, 95]
QUANTITY_LABELS = {"mass": "logM", "age": "logT", "A_V": "AV", "metallicity": "FeH"}

# Default prior parameters: d^2N / dM dT ~ M^ALPHA_M max(T, T_BREAK)^ALPHA_T
ALPHA_M = -1.5
ALPHA_T = -0.5
LOG_T_BREAK = 6.5  # log10(T_break / yr)


def make_prior(alpha_m=ALPHA_M, alpha_t=ALPHA_T, t_break=10.0**LOG_T_BREAK):
    """
    Make the prior function to pass to cluster_slug.

    Parameters
    ----------
    alpha_m : float
        Index of the mass distribution, dN/dM ~ M^alpha_m.
    alpha_t : float
        Index of the age distribution above t_break.
    t_break : float
        Age in yr below which the age distribution is flat.

    Returns
    -------
    callable
        prior(mass, age, ...), returning the prior probability density
        of library clusters per unit (linear) mass and age, up to a
        normalization: M^alpha_m (max(T, t_break) / t_break)^alpha_t. It is
        flat in A_V, [Fe/H], and (for libraries with nebular emission) the
        covering factor, so it ignores the remaining arguments cluster_slug
        passes (A_V, [Fe/H], and the covering factor).
    """
    def prior(mass, age, *_):
        m = mass.to_value(u.Msun)
        t = age.to_value(u.yr)
        return m**alpha_m * (np.maximum(t, t_break) / t_break)**alpha_t
    return prior


def read_catalog(filename, ncluster=None, skip=1, indices=None):
    """
    Read the PHANGS catalog, converting photometry to absolute magnitudes.

    Parameters
    ----------
    filename : str
        The catalog FITS file.
    ncluster : int, optional
        Read only the first ncluster clusters (default: all), after
        applying skip.
    skip : int, optional
        Read only every skip-th cluster: the 1st, (skip+1)th, (2 skip+1)th,
        and so on (default 1, every cluster).
    indices : list of int, optional
        Read only the clusters with these catalog INDEX values, in catalog
        order (default: no selection by index). Applied before skip and
        ncluster.

    Returns
    -------
    index : numpy.ndarray of int, shape (N,)
        Each cluster's catalog index.
    galaxy : numpy.ndarray of str, shape (N,)
        Each cluster's galaxy.
    phot : numpy.ndarray of float, shape (N, 5)
        Absolute Vega magnitudes in the bands of BANDS, NaN where
        missing.
    phot_err : numpy.ndarray of float, shape (N, 5)
        Their errors, in mag.
    filters : numpy.ndarray of str, shape (N, 5)
        The library filter name of each band for each cluster, chosen
        from the instrument PHANGS_OBS_SUMMARY gives for it.

    Raises
    ------
    ValueError
        If PHANGS_OBS_SUMMARY gives an instrument for a band that BANDS
        has no filter for, or if some of indices are not in the catalog.
    """
    with fits.open(filename) as hdul:
        data = hdul[1].data
        if indices is not None:
            cat_index = np.asarray(data["INDEX"]).astype(int)
            missing = sorted(set(indices) - set(cat_index))
            if missing:
                raise ValueError(f"indices not in the catalog: {missing}")
            data = data[np.isin(cat_index, indices)]
        data = data[::skip]
        if ncluster is not None:
            data = data[:ncluster]
        index = np.asarray(data["INDEX"]).astype(int)
        galaxy = np.char.strip(np.asarray(data["PHANGS_GALAXY"]).astype(str))
        dist_mod = np.asarray(data["PHANGS_DM"], dtype=float)
        phot = np.column_stack([data[f"PHANGS_{b}_VEGA"] for b in BANDS]).astype(float) \
            - dist_mod[:, None]
        phot_err = np.column_stack([data[f"PHANGS_{b}_VEGA_ERR"] for b in BANDS]).astype(float)
        obs_summary = np.asarray(data["PHANGS_OBS_SUMMARY"]).astype(str)
    filters = np.empty(phot.shape, dtype=object)
    for i, summary in enumerate(obs_summary):
        instruments = [field.strip() for field in summary.split(";")[:len(BANDS)]]
        for j, (band, inst) in enumerate(zip(BANDS, instruments)):
            if inst not in BANDS[band]:
                raise ValueError(f"cluster {index[i]}: no library filter for band {band} "
                                 f"observed with instrument '{inst}'")
            filters[i, j] = BANDS[band][inst]
    return index, galaxy, phot, phot_err, filters


def marginal_percentiles(pts, wgts, h2inv, names, percentiles=None):
    """
    Percentiles of each one-dimensional marginal of a posterior sample.

    Parameters
    ----------
    pts : numpy.ndarray of float, shape (K, nqty)
        Posterior sample points from conditional_sample.
    wgts : numpy.ndarray of float, shape (K,)
        Their weights.
    h2inv : numpy.ndarray of float, shape (nqty, nqty)
        The posterior kernel's inverse squared bandwidth matrix.
    names : list of str
        The names of the nqty quantities.
    percentiles : dict, optional
        The percentiles to compute for each quantity, keyed by name;
        quantities not in it get PERCENTILES (default: PERCENTILES for
        every quantity).

    Returns
    -------
    numpy.ndarray of float, shape (nqty, len(PERCENTILES)), or list
        The percentiles of each quantity's marginal PDF; NaN if the
        sample is empty. If percentiles is given, a list with one array
        per quantity instead, each as long as that quantity's list of
        percentiles.
    """
    plists = [PERCENTILES if percentiles is None else percentiles.get(n, PERCENTILES)
              for n in names]
    out = [np.full(len(pl), np.nan) for pl in plists]
    if len(wgts) > 0 and np.any(wgts > 0):
        # The KDE reorders its data set and weights in place, so give it copies
        kde = KDE(np.ascontiguousarray(pts, dtype=np.float64).copy(), h2Inv=h2inv,
                  w=np.ascontiguousarray(wgts, dtype=np.float64).copy(), names=list(names))
        for i, name in enumerate(names):
            marginal_kde = kde.marginalize([n for n in names if n != name])
            out[i] = np.asarray(marginal_kde.percentile(0, plists[i]), dtype=float)
    return out if percentiles is not None else np.array(out)


def write_text(filename, index, galaxy, d5_err, d5_euc, pcts, names, prior_desc, library,
               labels=None, label_desc=None):
    """
    Write the plain text summary.

    Parameters
    ----------
    filename : str
        Output file name.
    index : numpy.ndarray of int, shape (N,)
        Catalog indices.
    galaxy : numpy.ndarray of str, shape (N,)
        Galaxy names.
    d5_err : numpy.ndarray of float, shape (N,)
        Distance to each cluster's 5th nearest neighbor with the "errors"
        norm, in units of the photometric errors.
    d5_euc : numpy.ndarray of float, shape (N,)
        Distance to each cluster's 5th nearest neighbor with the
        Euclidean norm, in mag.
    pcts : numpy.ndarray of float, shape (N, nqty, len(PERCENTILES))
        Marginal percentiles of each quantity.
    names : list of str
        The inference quantities, in the order of pcts' second axis.
    prior_desc : str
        Description of the prior, for the header.
    library : str
        The library used, for the header.
    labels : dict, optional
        Column label of each quantity (default QUANTITY_LABELS).
    label_desc : str, optional
        Header text defining the labels (default: that of
        QUANTITY_LABELS' labels).
    """
    labels = QUANTITY_LABELS if labels is None else labels
    if label_desc is None:
        label_desc = "logM = log10(M / Msun), logT = log10(age / yr), AV = A_V [mag], FeH = [Fe/H]"
    cols = ["index", "galaxy", "d5_err", "d5_euc"] + [f"{labels[n]}_{p:02d}"
                                                       for n in names for p in PERCENTILES]
    # Each column is at least 8 wide, and wider than its name
    widths = [7, 9, 8, 8] + [max(8, len(c) + 1) for c in cols[4:]]
    with open(filename, "w") as f:
        f.write("# cluster_slug posteriors for PHANGS-HST DR5 machine-classified class 1+2 clusters\n")
        f.write(f"# Library: {library}\n")
        f.write(f"# Prior: {prior_desc}\n")
        f.write("# Columns: index = PHANGS catalog INDEX; galaxy = PHANGS_GALAXY;\n")
        f.write(f"#   d5_err = distance to the {N_NEIGHBOR}th nearest library neighbor with the errors\n")
        f.write("#        norm, in units of the photometric errors (RMS over bands of difference / error);\n")
        f.write(f"#   d5_euc = distance to the {N_NEIGHBOR}th nearest library neighbor with the Euclidean\n")
        f.write("#        norm, in mag (RMS over bands of the magnitude difference);\n")
        f.write("#   X_PP = PPth percentile of the marginal posterior of X, where\n")
        f.write(f"#        {label_desc}\n")
        f.write("#" + "".join(f"{c:>{w}s}" for c, w in zip(cols, widths))[1:] + "\n")
        for i in range(len(index)):
            line = (f"{index[i]:{widths[0]}d}{galaxy[i]:>{widths[1]}s}"
                    f"{d5_err[i]:{widths[2]}.3f}{d5_euc[i]:{widths[3]}.3f}")
            line += "".join(f"{v:{w}.3f}" for v, w in zip(pcts[i].ravel(), widths[4:]))
            f.write(line + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--library", default=None,
                        help="cluster_slug library HDF5 file (default: cluster_slug's default "
                        "library)")
    parser.add_argument("--catalog", default=CATALOG,
                        help="input PHANGS FITS catalog (default: the DR5 class 1+2 catalog next "
                        "to this script)")
    parser.add_argument("--ncluster", type=int, default=None,
                        help="process only the first NCLUSTER clusters, after applying --skip; "
                        "0 for all (default 20, or all of those given by --index)")
    parser.add_argument("--skip", type=int, default=1,
                        help="process only every SKIP-th cluster of the catalog (default 1, all)")
    parser.add_argument("--index", type=int, nargs="+", default=None,
                        help="process only the clusters with these catalog INDEX values "
                        "(default: all); cannot be combined with --skip or --ncluster")
    parser.add_argument("--alpha-m", type=float, default=ALPHA_M,
                        help=f"mass prior index alpha_M, dN/dM ~ M^alpha_M (default {ALPHA_M})")
    parser.add_argument("--alpha-t", type=float, default=ALPHA_T,
                        help=f"age prior index alpha_T, dN/dT ~ max(T, T_break)^alpha_T "
                        f"(default {ALPHA_T})")
    parser.add_argument("--log-t-break", type=float, default=LOG_T_BREAK,
                        help=f"log10(T_break / yr), below which the age prior is flat "
                        f"(default {LOG_T_BREAK})")
    parser.add_argument("--mass-tol", type=float, default=1e-3,
                        help="massTol for conditional_sample (default 1e-3)")
    parser.add_argument("--out-text", default=osp.join(HERE, "phangs_cluster_slug_summary.txt"),
                        help="plain text summary output file")
    parser.add_argument("--out-hdf5", default=osp.join(HERE, "phangs_cluster_slug_samples.h5"),
                        help="HDF5 conditional sample output file")
    parser.add_argument("--chunk", type=int, default=500,
                        help="number of clusters to process and write at a time (default 500)")
    args = parser.parse_args()
    if args.skip < 1:
        parser.error("--skip must be at least 1")
    if args.index is not None:
        if args.skip != 1:
            parser.error("--index and --skip cannot be used together")
        if args.ncluster is not None:
            parser.error("--index and --ncluster cannot be used together")
        args.ncluster = 0
    elif args.ncluster is None:
        args.ncluster = 20
    prior_desc = (f"d^2N/dM dT ~ M^alpha_M max(T, T_break)^alpha_T, alpha_M = {args.alpha_m:g}, "
                  f"alpha_T = {args.alpha_t:g}, T_break = 10^{args.log_t_break:g} yr")

    # Read the data
    t0 = time.time()
    index, galaxy, phot, phot_err, band_filters = read_catalog(
        args.catalog, args.ncluster or None, args.skip, args.index)
    ncl = len(index)
    print(f"Read {ncl} clusters from {osp.basename(args.catalog)}"
          + (f" (every {args.skip}th)" if args.skip > 1 else ""), flush=True)
    print(f"Prior: {prior_desc}", flush=True)

    # Load the library, with our prior
    cs = cluster_slug(args.library,
                      priors=make_prior(args.alpha_m, args.alpha_t, 10.0**args.log_t_break))
    names = list(cs.inference_quantities)
    library = osp.abspath(args.library) if args.library else "cluster_slug default library"
    # Range of each inference quantity the library covers
    lib_range = np.array([[fn(cs.pdfs[pdf].getMin()), fn(cs.pdfs[pdf].getMax())]
                          for pdf, fn in (LIBRARY_PDFS[n] for n in names)])
    print(f"Loaded {library} ({cs.size} clusters) in {time.time() - t0:.1f} s; "
          f"inference quantities {names}, ranges {lib_range.tolist()}", flush=True)

    # Group clusters by their filter set: the filters of the bands they
    # have photometry in. Since every band's filters are distinct, the
    # filter set also fixes which bands those are.
    have = np.isfinite(phot) & np.isfinite(phot_err) & (phot_err > 0)
    groups = {}
    for j in range(ncl):
        groups.setdefault(tuple(band_filters[j, have[j]]), []).append(j)

    # Outputs kept in memory: the small per-cluster results for the text
    # summary. The posterior samples are written to the HDF5 file a chunk
    # of clusters at a time, since for the whole catalog they would not
    # fit in memory.
    dist_err = np.full((ncl, N_NEIGHBOR), np.nan)
    dist_euc = np.full((ncl, N_NEIGHBOR), np.nan)
    pcts = np.full((ncl, len(names), len(PERCENTILES)), np.nan)
    ndone = 0

    with h5py.File(args.out_hdf5, "w") as f:
        f.attrs["catalog"] = osp.basename(args.catalog)
        f.attrs["library"] = library
        f.attrs["library_range"] = lib_range
        f.attrs["quantities"] = names
        f.attrs["description"] = (
            "One group per cluster, named by its PHANGS catalog INDEX. 'points' (K x nqty) and "
            "'weights' (K) are the output of cluster_slug.conditional_sample; the columns of "
            "'points' are the quantities in the 'quantities' attribute (log10 M/Msun, "
            "log10 age/yr, A_V [mag], [Fe/H]). Both are stored as gzip-compressed float32. "
            "Weights are not normalized. A KDE of the posterior is "
            "KDE(points[()].astype(np.float64), h2Inv=h2Inv, w=weights[()].astype(np.float64)), "
            "with h2Inv the group attribute (KDE requires float64 inputs). 'dist_err' and "
            "'dist_euc' are the distances to the cluster's nearest library neighbors, nearest "
            "first, from cluster_slug.neighbors with the 'errors' norm (in units of the "
            "photometric errors) and the 'Euclidean' norm (in mag), respectively.")
        f.attrs["mass_tol"] = args.mass_tol
        f.attrs["skip"] = args.skip
        f.attrs["prior"] = prior_desc
        f.attrs["alpha_M"] = args.alpha_m
        f.attrs["alpha_T"] = args.alpha_t
        f.attrs["log_T_break"] = args.log_t_break

        for key, member_list in groups.items():
            members_all = np.array(member_list)
            pattern = have[members_all[0]]
            filters = [str(flt) for flt in key]
            if len(filters) == 0:
                print(f"  {len(members_all)} clusters have no usable photometry; skipping them",
                      flush=True)
                continue
            t1 = time.time()
            cs.add_filterset(filters)
            kde = cs.kdes[tuple(filters)]
            # Inverse squared bandwidth of the posterior: the default
            # bandwidth is diagonal and the errors only affect the
            # photometric dimensions, so it is the physical block of the
            # joint one
            phys = [kde.names.index(n) for n in names]
            h2inv = np.ascontiguousarray(kde.h2Inv[np.ix_(phys, phys)])
            print(f"  Filter set {filters}: {len(members_all)} clusters "
                  f"(KDE built in {time.time() - t1:.1f} s)", flush=True)

            for c0 in range(0, len(members_all), args.chunk):
                members = members_all[c0:c0 + args.chunk]
                t1 = time.time()
                p = np.ascontiguousarray(phot[np.ix_(members, pattern)])
                e = np.ascontiguousarray(phot_err[np.ix_(members, pattern)])

                # Nearest neighbors, in units of the photometric errors
                # and, with the Euclidean norm, in mag
                dist, _ = cs.neighbors(p, N_NEIGHBOR, filterset=filters, errors=e, norm="errors")
                dist_err[members] = np.asarray(dist)
                dist, _ = cs.neighbors(p, N_NEIGHBOR, filterset=filters, norm="Euclidean")
                dist = dist.to_value(u.mag) if isinstance(dist, u.Quantity) else np.asarray(dist)
                dist_euc[members] = dist

                # Posterior samples
                res = cs.conditional_sample(p, massTol=args.mass_tol, filterset=filters, errors=e)

                # Marginal percentiles, and write the samples
                for j, (pts, wgts, _rows) in zip(members, res):
                    pcts[j] = marginal_percentiles(pts, wgts, h2inv, names)
                    grp = f.create_group(str(index[j]))
                    # Stored as float32, gzip-compressed (with the shuffle
                    # filter, which improves gzip's compression of
                    # floating-point data); HDF5 cannot chunk, and so
                    # cannot compress, an empty dataset
                    comp = dict(compression="gzip", compression_opts=4, shuffle=True) \
                        if len(wgts) > 0 else {}
                    grp.create_dataset("points", data=pts.astype(np.float32), **comp)
                    grp.create_dataset("weights", data=wgts.astype(np.float32), **comp)
                    grp.create_dataset("dist_err", data=dist_err[j])
                    grp.create_dataset("dist_euc", data=dist_euc[j])
                    grp.attrs["galaxy"] = str(galaxy[j])
                    grp.attrs["filters"] = filters
                    grp.attrs["h2Inv"] = h2inv
                del res
                f.flush()

                ndone += len(members)
                elapsed = time.time() - t0
                print(f"    {ndone}/{ncl} clusters done; chunk took {time.time() - t1:.1f} s, "
                      f"elapsed {elapsed / 60:.1f} min", flush=True)

            # Drop this filter set's KDE, which spans the whole library, so
            # that only one is held in memory at a time
            cs.remove_filterset(filters)
    print(f"Wrote {args.out_hdf5}", flush=True)

    # Write the plain text summary
    write_text(args.out_text, index, galaxy, dist_err[:, N_NEIGHBOR - 1],
               dist_euc[:, N_NEIGHBOR - 1], pcts, names, prior_desc, library)
    print(f"Wrote {args.out_text}", flush=True)
    print(f"Total time {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
