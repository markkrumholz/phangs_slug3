"""
Infer star cluster masses, ages, extinctions, and metallicities, and
predict ionizing luminosities and narrowband (F658N) magnitudes, for the
PHANGS-HST DR5 machine-classified class 1+2 cluster catalog with
cluster_slug and the narrowband PHANGS library.

This does everything phangs_cluster_slug.py does, with the library
phangs_hst_nb_lib.h5 (which adds narrowband filters and the ionizing photon
rate Q(HI) to the PHANGS broadband filters) by default, and in addition
predicts two quantities that are not observed: the ionizing photon
luminosity Q(H0), cluster_slug's "Q(HI)", and the absolute Vega magnitude
in WFC3/UVIS F658N. Both are added to cluster_slug's inference_quantities,
so that the posterior is over log mass, log age, A_V, [Fe/H], log Q(H0),
and M_F658N, conditioned on the broadband photometry.

For each cluster this script

1. converts the catalog's apparent Vega magnitudes to absolute magnitudes
   using the catalog's distance modulus;
2. finds the 5 nearest neighbors of its photometry in the library with
   the "errors" and "Euclidean" norms;
3. draws the sample points and weights of its posterior with
   conditional_sample;
4. builds a KDE from those points, marginalizes it down to each quantity
   in turn, and computes percentiles of each marginal PDF: the
   5/16/50/84/95th for every quantity, and in addition every integer
   percentile from the 1st to the 99th for log Q(H0) and M_F658N.

Outputs, written to the directory holding this script unless given on the
command line:

- a plain text summary, as from phangs_cluster_slug.py, with columns for
  the 5/16/50/84/95th percentiles of log Q(H0) (logQ) and M_F658N
  (MF658N) added;
- an HDF5 file of posterior samples, as from phangs_cluster_slug.py, whose
  points have the two predicted quantities as extra columns;
- an HDF5 file of the dense percentiles of the predicted quantities: a
  dataset "index" giving each cluster's catalog index, and for each
  quantity a dataset (N x 99) of its 1st to 99th percentiles, in the same
  order as "index".

The library's photometry includes nebular emission and extinction, which
cluster_slug uses by default, so the broadband fit and the predicted
F658N magnitudes include both. The library's nebular and extincted Q(HI)
are zero (no ionizing photons escape), and cluster_slug falls back to the
intrinsic Q(HI) in that case, so the predicted Q(H0) is the cluster's
intrinsic ionizing photon production rate. The library also varies the
nebular covering factor; this is not an inference quantity, so the
posterior is marginalized over it. The prior is as in
phangs_cluster_slug.py, flat in the covering factor.
"""

import argparse
import os.path as osp
import time

import astropy.units as u
import h5py
import numpy as np

from phangs_cluster_slug import (ALPHA_M, ALPHA_T, CATALOG, LIBRARY_PDFS, LOG_T_BREAK,
                                 N_NEIGHBOR, PERCENTILES, QUANTITY_LABELS, cluster_slug,
                                 make_prior, marginal_percentiles, read_catalog, write_text)

HERE = osp.dirname(osp.abspath(__file__))
LIBRARY = osp.join(HERE, "phangs_hst_nb_lib.h5")
OUT_PREFIX = osp.join(HERE, "phangs_cluster_slug_nblib")

# The predicted quantities: the ionizing photon rate, and the narrowband
# filter (by default; see --nb-filter)
Q_ION = "Q(HI)"
NB_FILTER = "HST.WFC3_UVIS1.F658N"

# Percentiles computed for the predicted quantities
DENSE_PERCENTILES = list(range(1, 100))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--library", default=LIBRARY,
                        help="cluster_slug library HDF5 file (default: phangs_hst_nb_lib.h5 next "
                        "to this script)")
    parser.add_argument("--nb-filter", default=NB_FILTER,
                        help=f"library narrowband filter to predict (default {NB_FILTER})")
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
    parser.add_argument("--out-text", default=OUT_PREFIX + "_summary.txt",
                        help="plain text summary output file")
    parser.add_argument("--out-hdf5", default=OUT_PREFIX + "_samples.h5",
                        help="HDF5 conditional sample output file")
    parser.add_argument("--out-pcts", default=OUT_PREFIX + "_percentiles.h5",
                        help="HDF5 output file for the dense percentiles of the predicted "
                        "quantities")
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
    nb = args.nb_filter
    nb_short = nb.split(".")[-1]
    predicted = [Q_ION, nb]
    labels = dict(QUANTITY_LABELS, **{Q_ION: "logQ", nb: f"M{nb_short}"})
    label_desc = ("logM = log10(M / Msun), logT = log10(age / yr), AV = A_V [mag], FeH = [Fe/H],\n"
                  "#        logQ = log10(Q(H0) / (photon/s)), the intrinsic ionizing photon rate,\n"
                  f"#        M{nb_short} = absolute Vega magnitude in {nb}")
    dense_names = {Q_ION: "logQ", nb: f"M_{nb_short}"}

    # Read the data
    t0 = time.time()
    index, galaxy, phot, phot_err, band_filters = read_catalog(
        args.catalog, args.ncluster or None, args.skip, args.index)
    ncl = len(index)
    print(f"Read {ncl} clusters from {osp.basename(args.catalog)}"
          + (f" (every {args.skip}th)" if args.skip > 1 else ""), flush=True)
    print(f"Prior: {prior_desc}", flush=True)

    # Load the library, with our prior, inferring the physical quantities
    # and predicting the ionizing photon rate and narrowband magnitude
    cs = cluster_slug(args.library,
                      priors=make_prior(args.alpha_m, args.alpha_t, 10.0**args.log_t_break),
                      inference_quantities=list(LIBRARY_PDFS) + predicted)
    names = list(cs.inference_quantities)
    library = osp.abspath(args.library)
    print(f"Loaded {library} ({cs.size} clusters) in {time.time() - t0:.1f} s; "
          f"inference quantities {names}; nebular {cs.use_nebular}, extinction "
          f"{cs.use_extinct}", flush=True)

    # Group clusters by their filter set, as in phangs_cluster_slug.py
    have = np.isfinite(phot) & np.isfinite(phot_err) & (phot_err > 0)
    groups = {}
    for j in range(ncl):
        groups.setdefault(tuple(band_filters[j, have[j]]), []).append(j)

    dist_err = np.full((ncl, N_NEIGHBOR), np.nan)
    dist_euc = np.full((ncl, N_NEIGHBOR), np.nan)
    pcts = np.full((ncl, len(names), len(PERCENTILES)), np.nan)
    std = [DENSE_PERCENTILES.index(p) for p in PERCENTILES]
    plists = {n: DENSE_PERCENTILES for n in predicted}
    lib_range = None
    ndone = 0

    with h5py.File(args.out_hdf5, "w") as f, h5py.File(args.out_pcts, "w") as fp:
        f.attrs["catalog"] = osp.basename(args.catalog)
        f.attrs["library"] = library
        f.attrs["quantities"] = names
        f.attrs["description"] = (
            "One group per cluster, named by its PHANGS catalog INDEX. 'points' (K x nqty) and "
            "'weights' (K) are the output of cluster_slug.conditional_sample; the columns of "
            "'points' are the quantities in the 'quantities' attribute (log10 M/Msun, "
            "log10 age/yr, A_V [mag], [Fe/H], log10 Q(H0)/(photon/s), and the absolute Vega "
            f"magnitude in {nb}). Both are stored as gzip-compressed float32. "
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

        # The dense percentiles: the clusters' indices, and one N x 99
        # array per predicted quantity, filled in as clusters are done
        # (NaN for clusters with no usable photometry or empty posteriors)
        fp.attrs["catalog"] = osp.basename(args.catalog)
        fp.attrs["library"] = library
        fp.attrs["prior"] = prior_desc
        fp.attrs["percentiles"] = DENSE_PERCENTILES
        fp.attrs["description"] = (
            "Percentiles of the marginal posterior PDFs of quantities predicted by cluster_slug "
            "from each cluster's broadband photometry. 'index' (N) is each cluster's PHANGS "
            "catalog INDEX. Each other dataset (N x 99) gives, for the cluster in the same row "
            "of 'index', the 1st, 2nd, ..., 99th percentiles (the 'percentiles' attribute) of "
            "one quantity: 'logQ' is log10 of the intrinsic ionizing photon rate Q(H0) in "
            f"photon/s, and 'M_{nb_short}' the absolute Vega magnitude in {nb}, including "
            "nebular emission and extinction. NaN marks clusters without a posterior.")
        fp.create_dataset("index", data=index)
        dense = {}
        for n in predicted:
            dense[n] = fp.create_dataset(dense_names[n], shape=(ncl, len(DENSE_PERCENTILES)),
                                         dtype=np.float64, fillvalue=np.nan)
            dense[n].attrs["quantity"] = n
        dense[Q_ION].attrs["units"] = "log10(photon/s)"
        dense[nb].attrs["units"] = "mag (absolute, Vega)"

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
            phys = [kde.names.index(n) for n in names]
            h2inv = np.ascontiguousarray(kde.h2Inv[np.ix_(phys, phys)])
            if lib_range is None:
                # Range of each quantity the library covers: from the
                # library's PDFs for the physical quantities, and from the
                # estimate's data for the predicted ones
                lib_range = np.array(
                    [[fn(cs.pdfs[LIBRARY_PDFS[n][0]].getMin()),
                      fn(cs.pdfs[LIBRARY_PDFS[n][0]].getMax())]
                     if n in LIBRARY_PDFS else
                     [np.min(kde.dataset[:, kde.names.index(n)]),
                      np.max(kde.dataset[:, kde.names.index(n)])]
                     for n, fn in ((n, LIBRARY_PDFS.get(n, (None, None))[1]) for n in names)])
                f.attrs["library_range"] = lib_range
                print(f"  Library ranges {dict(zip(names, lib_range.round(3).tolist()))}",
                      flush=True)
            print(f"  Filter set {filters}: {len(members_all)} clusters "
                  f"(KDE built in {time.time() - t1:.1f} s)", flush=True)

            for c0 in range(0, len(members_all), args.chunk):
                members = members_all[c0:c0 + args.chunk]
                t1 = time.time()
                p = np.ascontiguousarray(phot[np.ix_(members, pattern)])
                e = np.ascontiguousarray(phot_err[np.ix_(members, pattern)])

                dist, _ = cs.neighbors(p, N_NEIGHBOR, filterset=filters, errors=e, norm="errors")
                dist_err[members] = np.asarray(dist)
                dist, _ = cs.neighbors(p, N_NEIGHBOR, filterset=filters, norm="Euclidean")
                dist = dist.to_value(u.mag) if isinstance(dist, u.Quantity) else np.asarray(dist)
                dist_euc[members] = dist

                res = cs.conditional_sample(p, massTol=args.mass_tol, filterset=filters, errors=e)

                dense_chunk = {n: np.full((len(members), len(DENSE_PERCENTILES)), np.nan)
                               for n in predicted}
                for k, (j, (pts, wgts, _rows)) in enumerate(zip(members, res)):
                    out = marginal_percentiles(pts, wgts, h2inv, names, plists)
                    for i, n in enumerate(names):
                        if n in plists:
                            dense_chunk[n][k] = out[i]
                            pcts[j, i] = out[i][std]
                        else:
                            pcts[j, i] = out[i]
                    grp = f.create_group(str(index[j]))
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

                # Write the chunk's dense percentiles to their rows (HDF5
                # fancy indexing needs increasing indices; members are)
                for n in predicted:
                    dense[n][members, :] = dense_chunk[n]
                f.flush()
                fp.flush()

                ndone += len(members)
                elapsed = time.time() - t0
                print(f"    {ndone}/{ncl} clusters done; chunk took {time.time() - t1:.1f} s, "
                      f"elapsed {elapsed / 60:.1f} min", flush=True)

            cs.remove_filterset(filters)
    print(f"Wrote {args.out_hdf5} and {args.out_pcts}", flush=True)

    write_text(args.out_text, index, galaxy, dist_err[:, N_NEIGHBOR - 1],
               dist_euc[:, N_NEIGHBOR - 1], pcts, names, prior_desc, library,
               labels=labels, label_desc=label_desc)
    print(f"Wrote {args.out_text}", flush=True)
    print(f"Total time {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
