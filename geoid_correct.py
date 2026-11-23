"""
geoid_correct.py — convert point-cloud heights with a geoid grid.

    Z_out = Z_in + sign * N(x, y)

N is the geoid undulation (ellipsoid height minus altitude, about +50 m in
France), interpolated bilinearly from the geoid grid at each point.
  sign = -1 (default): ellipsoidal height -> altitude (e.g. NGF-IGN69), H = h - N
  sign = +1          : altitude -> ellipsoidal height,                h = H + N

If --dtm is given, prints the low percentile of (Z - DTM) before and after, as a
sign check: after a correct conversion, ground points sit at ~0 m above the DTM.

Usage:
  python geoid_correct.py cloud_clip.ply cloud_clip_ngf.ply geoid.tif \
      --dtm dtm.tif [--cloud-crs EPSG:2154] [--sign -1]

Needs: numpy, scipy, rasterio, pyproj, python-pdal.
"""
import argparse

import numpy as np
import pdal
import rasterio
from pyproj import CRS, Transformer
from scipy.ndimage import map_coordinates


def sample_bilinear(raster_path, x, y, points_crs):
    """Bilinear sample of band 1 at (x, y), reprojecting the points if needed."""
    with rasterio.open(raster_path) as src:
        band = src.read(1).astype(np.float64)
        nodata = src.nodata
        r_crs = src.crs
        inv = ~src.transform

        if r_crs is not None and CRS.from_user_input(r_crs) != CRS.from_user_input(points_crs):
            t = Transformer.from_crs(points_crs, r_crs, always_xy=True)
            x, y = t.transform(x, y)

        col, row = inv * (x, y)               # fractional pixel coordinates (corner-based)
        coords = np.vstack([row - 0.5, col - 0.5])  # map_coordinates uses pixel centres
        if nodata is not None:
            band[band == nodata] = np.nan
        vals = map_coordinates(band, coords, order=1, mode="nearest")
    return vals


def report(label, dz):
    dz = dz[np.isfinite(dz)]
    print(f"  {label}: Z - DTM  p1 = {np.percentile(dz, 1):8.2f} m   "
          f"p5 = {np.percentile(dz, 5):8.2f} m   median = {np.median(dz):8.2f} m")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("geoid", help="geoid grid (GeoTIFF / GTX / anything GDAL reads)")
    ap.add_argument("--cloud-crs", default="EPSG:2154", help="horizontal CRS of the cloud (default Lambert-93)")
    ap.add_argument("--sign", type=float, default=-1.0, help="-1: ellipsoidal -> altitude (default); +1: reverse")
    ap.add_argument("--dtm", help="optional DTM raster in the target height system, for the sign check")
    args = ap.parse_args()

    print(f"Reading {args.input} ...")
    pipe = pdal.Reader.ply(args.input).pipeline()
    pipe.execute()
    pts = pipe.arrays[0]
    x, y, z = pts["X"], pts["Y"], pts["Z"]
    print(f"  {len(pts):,} points")

    print("Sampling geoid ...")
    n = sample_bilinear(args.geoid, x, y, args.cloud_crs)
    if not np.all(np.isfinite(n)):
        raise SystemExit("Geoid grid has no value for some points: check the grid's CRS / extent.")
    print(f"  N: min {n.min():.3f}  max {n.max():.3f}  mean {n.mean():.3f} m")

    z_new = z + args.sign * n

    if args.dtm:
        dtm = sample_bilinear(args.dtm, x, y, args.cloud_crs)
        print("Sign check (ground points should end up near 0):")
        report("before", z - dtm)
        report("after ", z_new - dtm)

    pts["Z"] = z_new
    print(f"Writing {args.output} ...")
    pdal.Writer.ply(filename=args.output, storage_mode="little endian").pipeline(pts).execute()
    print("Done.")


if __name__ == "__main__":
    main()