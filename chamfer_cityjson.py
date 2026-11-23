"""
chamfer_cityjson.py: two-sided (chamfer) distance between a point cloud and CityJSON roofs.

Pipeline (CityJSON / raster handling comes from cj_measure.py)
  1. Read the point cloud (already clipped to the extent of interest).
  2. Keep points higher than DTM + --min-hag (default 2 m). The DTM is read with
     load_dsm(like=grid), so only the cloud's window is loaded.
  3. Vegetation filters:
     a. Excess Green: ExG = 2g - r - b on chromatic coordinates (r = R / (R+G+B), ...).
        Points above --max-exg are dropped (needs RGB in the cloud, skipped otherwise).
     b. PCA: for each point, the covariance of its --pca-k nearest neighbours gives
     eigenvalues l1 >= l2 >= l3. Roofs are locally planar (small surface variation
     l3 / (l1 + l2 + l3)), tree crowns are not. Points above --max-variation are dropped.
  4. Rasterise the RoofSurfaces with roof_facets() on a --spacing grid covering the
     cloud: every covered pixel centre becomes a roof sample (x, y, plane z). Where
     roofs overlap the highest wins, i.e. the roof surface as seen from above.
  5. Distances in both directions:
       cloud -> roofs : each point to its nearest roof sample
                        (large = in the cloud, not in the model: new / raised building, noise)
       roofs -> cloud : each roof sample to its nearest point
                        (large = in the model, not in the cloud: demolished / lowered
                         building, or a data gap)
       chamfer = mean(cloud -> roofs) + mean(roofs -> cloud)

Outputs (in --out-dir), both PLY coloured by distance (blue 0 m -> red >= --cmax):
  cloud_to_roofs.ply   kept points:  dist, building, facet, red/green/blue
  roofs_to_cloud.ply   roof samples: dist, building, facet, red/green/blue
  building = index into the sorted building ids, facet = roof facet id
  (-1 in cloud_to_roofs.ply if the point is farther than --max-assign from any roof)

Usage
  python chamfer_cityjson.py cloud_clip_L93_ngf.ply data_t0/DTM.tif data_t0/toulouse.city.json \
      [more.city.json ...] --out-dir chamfer_out [--offset 0 0 0] [--min-hag 2] \
      [--pca-k 20] [--max-variation 0.05] [--spacing 0.25] [--lod 2.2] [--cmax 2]

All inputs must share the same horizontal CRS (e.g. Lambert-93) and height
system (run geoid_correct.py first if needed).
"""
import argparse
import os
import time

import numpy as np
from rasterio.transform import Affine
from rasterio.warp import Resampling
from scipy.spatial import cKDTree

from cj_measure import CityJSON, Raster, _epsg, load_cityjson, load_dsm, roof_facets


# --------------------------------------------------------------------------- I/O

def read_cloud(path, offset=(0.0, 0.0, 0.0)):
    """XYZ (n, 3) float64 with `offset` added, and RGB (n, 3) float64 or None if absent."""
    import pdal
    pipe = pdal.Reader(path).pipeline()     # reader inferred from extension
    pipe.execute()
    a = np.concatenate(pipe.arrays)
    xyz = np.column_stack([a["X"], a["Y"], a["Z"]]).astype(np.float64) + np.asarray(offset)
    names = a.dtype.names or ()
    rgb = (np.column_stack([a["Red"], a["Green"], a["Blue"]]).astype(np.float64)
           if all(c in names for c in ("Red", "Green", "Blue")) else None)
    return xyz, rgb


def excess_green(rgb):
    """ExG = 2g - r - b on chromatic coordinates (r = R / (R + G + B), ...).
    Scale-free, so 8- and 16-bit colours give the same value; in [-1, 2], vegetation > ~0."""
    s = rgb.sum(axis=1, keepdims=True)
    r, g, b = (rgb / np.where(s > 0, s, 1)).T
    return 2 * g - r - b


def write_ply(path, xyz, fields):
    """Binary little-endian PLY. fields: dict name -> 1D array (uint8, int or float)."""
    n = len(xyz)
    dt = [("x", "<f8"), ("y", "<f8"), ("z", "<f8")]
    props = ["property double x", "property double y", "property double z"]
    for name, arr in fields.items():
        if arr.dtype == np.uint8:
            dt.append((name, "u1")); props.append(f"property uchar {name}")
        elif np.issubdtype(arr.dtype, np.integer):
            dt.append((name, "<i4")); props.append(f"property int {name}")
        else:
            dt.append((name, "<f4")); props.append(f"property float {name}")
    rec = np.empty(n, dtype=dt)
    rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    for name, arr in fields.items():
        rec[name] = arr
    header = "ply\nformat binary_little_endian 1.0\n" \
             f"element vertex {n}\n" + "\n".join(props) + "\nend_header\n"
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        rec.tofile(f)


# Blue -> cyan -> green -> yellow -> red
_STOPS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
_COLOURS = np.array([[0, 0, 255], [0, 255, 255], [0, 255, 0], [255, 255, 0], [255, 0, 0]])


def colourise(d, cmax):
    """(n,) distances -> dict of red/green/blue uint8 fields, clamped at cmax."""
    t = np.clip(d / cmax, 0, 1)
    return {c: np.interp(t, _STOPS, _COLOURS[:, i]).round().astype(np.uint8)
            for i, c in enumerate(("red", "green", "blue"))}


# --------------------------------------------------------------------------- PCA filter

def surface_variation(P, k=20, chunk=200_000):
    """l3 / (l1 + l2 + l3) of the covariance of each point's k nearest neighbours.
    ~0 on a plane, up to 1/3 for isotropic scatter (tree crowns)."""
    tree = cKDTree(P)
    out = np.empty(len(P))
    for s in range(0, len(P), chunk):
        _, idx = tree.query(P[s:s + chunk], k=k, workers=-1)
        nb = P[idx]                                     # (m, k, 3)
        nb = nb - nb.mean(axis=1, keepdims=True)
        cov = np.einsum("mki,mkj->mij", nb, nb) / k
        ev = np.linalg.eigvalsh(cov)                    # ascending: l3, l2, l1
        out[s:s + chunk] = ev[:, 0] / np.maximum(ev.sum(axis=1), 1e-12)
    return out


# --------------------------------------------------------------------------- grid / sampling

def grid_over(bounds, res, crs) -> Raster:
    """Empty (NaN) north-up grid covering `bounds`, snapped outward to multiples of res."""
    xmin, ymin = np.floor(np.asarray(bounds[:2]) / res) * res
    xmax, ymax = np.ceil(np.asarray(bounds[2:]) / res) * res
    shape = (round((ymax - ymin) / res), round((xmax - xmin) / res))
    return Raster(np.full(shape, np.nan, np.float32), Affine(res, 0, xmin, 0, -res, ymax), crs)


def lookup(r: Raster, x, y):
    """Value of the pixel containing each (x, y); NaN outside the grid."""
    col, row = ~r.transform * (x, y)
    col, row = np.floor(col).astype(np.int64), np.floor(row).astype(np.int64)
    ok = (row >= 0) & (row < r.shape[0]) & (col >= 0) & (col < r.shape[1])
    out = np.full(len(x), np.nan)
    out[ok] = r.data[row[ok], col[ok]]
    return out


def roof_samples(tiles: list[CityJSON], grid: Raster, lod: str):
    """Roof samples = covered pixel centres of roof_facets() on `grid`.

    Several tiles are merged highest-wins, like roof_facets does within a tile.
    Returns samples (N, 3), building index (N,), facet index (N,), building ids, facets.
    """
    z = np.full(grid.shape, np.nan, np.float32)
    ids = np.full(grid.shape, -1, np.int64)
    facets = []
    for tile in tiles:
        zt, it, ft = roof_facets(tile, grid, lod=lod, semantic="RoofSurface")
        win = (it >= 0) & ~(z >= zt.data)        # NaN compares False: empty cells are taken
        z[win], ids[win] = zt.data[win], it[win] + len(facets)
        facets += ft

    rows, cols = np.nonzero(ids >= 0)
    t = grid.transform
    xs, ys = t.c + (cols + 0.5) * t.a, t.f + (rows + 0.5) * t.e
    S = np.column_stack([xs, ys, z[rows, cols]]).astype(np.float64)
    S_f = ids[rows, cols].astype(np.int32)

    bids = sorted({f.building_id for f in facets})
    bid_to_idx = {b: i for i, b in enumerate(bids)}
    facet_b = np.array([bid_to_idx[f.building_id] for f in facets], np.int32)
    S_b = facet_b[S_f] if len(S_f) else np.empty(0, np.int32)
    return S, S_b, S_f, bids, facets


def describe(d):
    return (f"mean {d.mean():.3f} m, median {np.median(d):.3f} m, "
            f"p90 {np.percentile(d, 90):.3f} m, >1 m {100 * np.mean(d > 1):.1f} %")


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.1f} s] {msg}", flush=True)


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cloud")
    ap.add_argument("dtm")
    ap.add_argument("cityjson", nargs="+")
    ap.add_argument("--out-dir", default="chamfer_out")
    ap.add_argument("--offset", type=float, nargs=3, default=[0, 0, 0],
                    help="added to the cloud's XYZ (e.g. 574000 6276000 0 for a local MicMac cloud)")
    ap.add_argument("--min-hag", type=float, default=2.0, help="keep points above DTM + this (m)")
    ap.add_argument("--max-exg", type=float, default=0.05,
                    help="drop points whose Excess Green index 2g-r-b exceeds this "
                         "(vegetation; >= 2 disables the filter; skipped if the cloud has no RGB)")
    ap.add_argument("--pca-k", type=int, default=40, help="neighbours for the PCA filter")
    ap.add_argument("--max-variation", type=float, default=0.03,
                    help="drop points whose surface variation l3/(l1+l2+l3) exceeds this "
                         "(0 = plane, 1/3 = isotropic; >= 1/3 disables the filter)")
    ap.add_argument("--spacing", type=float, default=0.25, help="roof sampling grid step (m)")
    ap.add_argument("--lod", help="CityJSON LoD to use (default: highest available)")
    ap.add_argument("--max-assign", type=float, default=5.0,
                    help="points farther than this (m) from any roof get building = facet = -1; "
                         "also the margin around the cloud in which roofs are sampled")
    ap.add_argument("--cmax", type=float, default=2.0, help="distance (m) shown as full red")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. cloud
    log(f"reading {args.cloud}")
    P, rgb = read_cloud(args.cloud, args.offset)
    (xmin, ymin), (xmax, ymax) = P[:, :2].min(axis=0), P[:, :2].max(axis=0)
    log(f"  {len(P):,} points, extent x[{xmin:.2f}, {xmax:.2f}] y[{ymin:.2f}, {ymax:.2f}]")

    tiles = []
    for p in args.cityjson:
        tiles.append(load_cityjson(p))
        log(f"loaded {p}: {len(tiles[-1].objects):,} city objects")
    # Grid over the cloud, with a margin so edge points still find roofs just outside it
    m = args.max_assign
    grid = grid_over((xmin - m, ymin - m, xmax + m, ymax + m), args.spacing, _epsg(tiles[0].crs))
    log(f"grid {grid.shape[1]} x {grid.shape[0]} at {args.spacing} m ({grid.crs})")

    # 2. height above DTM (DTM resampled bilinearly onto the grid, only that window is read)
    log("height filter against DTM")
    dtm = load_dsm(args.dtm, like=grid, resampling=Resampling.bilinear)
    hag = P[:, 2] - lookup(dtm, P[:, 0], P[:, 1])
    if np.isfinite(hag).any():
        log(f"  height above DTM: p1 {np.nanpercentile(hag, 1):.2f} m, "
            f"median {np.nanmedian(hag):.2f} m  (p1 should be ~0 if heights match)")
    keep = np.isfinite(hag) & (hag > args.min_hag)
    P, rgb = P[keep], (rgb[keep] if rgb is not None else None)
    log(f"  kept {len(P):,} points above DTM + {args.min_hag} m")
    if len(P) == 0:
        raise SystemExit("No points left: check that cloud and DTM share CRS and height system.")

    # 3a. Excess Green filter against vegetation (needs colours)
    if rgb is None:
        log("no RGB in the cloud: Excess Green filter skipped")
    elif args.max_exg < 2:
        log(f"Excess Green filter (ExG <= {args.max_exg})")
        P = P[excess_green(rgb) <= args.max_exg]
        log(f"  kept {len(P):,} non-green points")
    if len(P) <= args.pca_k:
        raise SystemExit("Too few points left for the PCA filter: relax --min-hag / --max-exg.")

    # 3b. PCA filter against trees / scattered points
    if args.max_variation < 1 / 3:
        log(f"PCA filter (k = {args.pca_k}, surface variation <= {args.max_variation})")
        sv = surface_variation(P, args.pca_k)
        P = P[sv <= args.max_variation]
        log(f"  kept {len(P):,} planar points")
        if len(P) == 0:
            raise SystemExit("No points left after the PCA filter: raise --max-variation.")

    # 4. roof samples
    lod = args.lod
    if lod is None:
        lods = sorted({l for t in tiles for o in t.objects.values() for l in o.geometries
                       if l != "None"}, key=float)
        if not lods:
            raise SystemExit("No geometry with an 'lod' found.")
        lod = lods[-1]
        log(f"LoDs available {lods}, using {lod}")
    log(f"rasterising RoofSurfaces at LoD {lod} every {args.spacing} m")
    S, S_b, S_f, bids, facets = roof_samples(tiles, grid, lod)
    log(f"  {len(facets):,} roof facets, {len(bids):,} buildings, {len(S):,} samples")
    if len(S) == 0:
        raise SystemExit(f"No roof surfaces found at LoD {lod} around the cloud.")

    # 5. distances both ways
    log("cloud -> roofs")
    d_p2m, nn = cKDTree(S).query(P, workers=-1)
    near = d_p2m <= args.max_assign
    P_b = np.where(near, S_b[nn], -1).astype(np.int32)
    P_f = np.where(near, S_f[nn], -1).astype(np.int32)
    log("roofs -> cloud")
    d_m2p, _ = cKDTree(P).query(S, workers=-1)

    out_p = os.path.join(args.out_dir, "cloud_to_roofs.ply")
    out_s = os.path.join(args.out_dir, "roofs_to_cloud.ply")
    write_ply(out_p, P, {"dist": d_p2m.astype(np.float32), "building": P_b, "facet": P_f,
                         **colourise(d_p2m, args.cmax)})
    write_ply(out_s, S, {"dist": d_m2p.astype(np.float32), "building": S_b, "facet": S_f,
                         **colourise(d_m2p, args.cmax)})
    log(f"wrote {out_p} and {out_s}")

    print(f"\n  cloud -> roofs : {describe(d_p2m)}")
    print(f"  roofs -> cloud : {describe(d_m2p)}")
    print(f"  chamfer (mean) : {d_p2m.mean() + d_m2p.mean():.3f} m")
    print(f"  {int(np.sum(~near)):,} points farther than {args.max_assign} m from any roof")
    print(f"  (colours: blue 0 m -> red >= {args.cmax} m; "
          f"includes up to ~{args.spacing / np.sqrt(2):.2f} m sampling error)")


if __name__ == "__main__":
    main()
