"""
Rule-based classification of a point cloud with a DTM and building footprints:
ground (2) near the DTM, building (6) inside a footprint and > 2 m above ground, the rest
unclassified (1). Greenish roof points (if the cloud has RGB) go back to unclassified.

    pixi run python simple_classifier.py     # dim.laz + dtm.tif + footprints.gpkg -> dim_classified.laz
"""
import numpy as np, laspy, rasterio, geopandas as gpd
from shapely import contains_xy


def classify(las, dtm_path, footprints):
    """Set las.classification and return the points with a plausible height above ground.
    footprints: one shapely geometry, in the same CRS as the point cloud."""
    x, y, z = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)

    # height above ground from the DTM
    with rasterio.open(dtm_path) as dtm:
        rows, cols = rasterio.transform.rowcol(dtm.transform, x, y)
        rows, cols = np.asarray(rows), np.asarray(cols)
        ground = dtm.read(1)[np.clip(rows, 0, dtm.height - 1), np.clip(cols, 0, dtm.width - 1)]
    hag = z - ground

    # inside any footprint
    inside = contains_xy(footprints, x, y)

    cls = np.ones(len(x), dtype=np.uint8)              # 1 = unclassified
    cls[np.abs(hag) < 0.5] = 2                         # ground
    cls[inside & (hag > 2.0)] = 6                      # building

    # optional: vegetation on roofs, if the cloud has RGB
    if {"red", "green", "blue"} <= set(las.point_format.dimension_names):
        r, g, b = (np.asarray(las[c], dtype=float) for c in ("red", "green", "blue"))
        exg = (2 * g - r - b) / np.maximum(r + g + b, 1)
        cls[(cls == 6) & (exg > 0.1)] = 1

    keep = (hag > -1.0) & (hag < 100.0)                # crude outlier removal
    las.classification = cls
    return las[keep]


if __name__ == "__main__":
    fp = gpd.read_file("footprints.gpkg").union_all()
    classify(laspy.read("dim.laz"), "dtm.tif", fp).write("dim_classified.laz")
