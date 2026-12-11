"""
Type-C reconstruction: a known-good footprint + a MicMac DIM point cloud -> roofer LoD2.2.

For each BuildingPart in PARTS that exists in CITYJSON (the others are skipped):
  1. take its parent Building's LoD0 footprint (the parts only carry LoD2.2) and write all of
     them to OUT_DIR/footprints.gpkg, with the building id in "cleabs";
  2. densely match the footprint's AABB with MicMac (Malt UrbanMNE, as run_pipeline_roi.sh),
     giving OUT_DIR/dim/<cleabs>.ply (MicMac's own folders go to MICMAC_DIR/ROI-tmp/, which
     is deleted after each run);
  3. classify each cloud (simple_classifier.classify) -> OUT_DIR/dim_classified/<cleabs>.laz, and
     concatenate them into OUT_DIR/merged.laz;
  4. run roofer on merged.laz -> OUT_DIR/roofer/;
  5. convert each roofer output .city.jsonl to .city.json (cjseq collect).

From the repo root:
    pixi run python type-c-reconstruction.py [--force-micmac | --skip-micmac]
"""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import laspy
import numpy as np
import pdal
import rasterio
import shapely
from pyproj import CRS
from shapely.geometry import Polygon

import config
from cj_measure import _epsg, load_cityjson
from simple_classifier import classify


CITYJSON = "data_t0/toulouse-roof.city.json"
PARTS = [
    "BATIMENT0000000347579388-0",
    "BATIMENT0000000347579904-0",
    "BATIMENT0000000347579986-0",
    "BATIMENT0000000347581005-0",
    "BATIMENT0000000347580214-0",
    "BATIMENT0000000347580251-0",
    "BATIMENT0000000347579707-0",
    "BATIMENT0000000338867510-0",
    "BATIMENT0000002001982667-0",
    "BATIMENT0000002206315408-0",
    "BATIMENT0000002340118687-0",
]

# MicMac, as in micmac_scripts/run_pipeline_roi.sh
MICMAC_DIR = Path(config.T1_INPUT_DIR)
PAT = r"20FE.*\.tif"
ORI = "Compense-Figee5-IGN69"
OFFSET = (574000, 6276000, 0)   # Nuage2Ply Offs: the PLY stores coordinates minus this
ZOOMF = 2
ROI_TMP = "ROI-tmp"             # inside MICMAC_DIR: MEC-*/Ortho-MEC-* of one run, deleted after it

DTM = "data_t0/DTM.tif"         # ground for the classifier and the roofer h_ground fallback
OUT_DIR = Path("data_t1/type_c")
PLY_DIR = OUT_DIR / "dim"                       # one <name>.ply per MicMac run
CLASSIFIED_DIR = OUT_DIR / "dim_classified"     # one classified <name>.laz per PLY


# --------------------------------------------------------------------------
# 1. Footprints
# --------------------------------------------------------------------------

def select_footprints(tile, parts):
    """GeoDataFrame (cleabs, part_id, h_ground, geometry) of the parent buildings' LoD0
    footprints, one row per building. h_ground: median DTM height along the footprint."""
    rows = []
    for pid in parts:
        part = tile.objects.get(pid)
        if part is None or not part.parents:
            print(f"{pid}: not in the CityJSON, skipped", file=sys.stderr)
            continue
        building = tile.objects.get(part.parents[0])
        fp = building.footprint() if building is not None else None
        if building is None or fp is None:
            print(f"{pid}: parent building has no LoD0 footprint, skipped", file=sys.stderr)
            continue
        bid = building.id
        rings = [ring[:, :2] for ring in fp.rings]
        geom = Polygon(rings[0], rings[1:])
        rows.append({"cleabs": building.attributes.get("cleabs", bid), "part_id": pid,
                     "geometry": geom})
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=_epsg(tile.crs))
    gdf = gdf.drop_duplicates("cleabs").reset_index(drop=True)
    gdf["h_ground"] = [ring_ground(g) for g in gdf.geometry]
    return gdf


def ring_ground(geom, step=0.5):
    """Median DTM height sampled every `step` m along the exterior ring."""
    xy = shapely.get_coordinates(shapely.segmentize(geom.exterior, step))
    with rasterio.open(DTM) as dtm:
        z = np.array([v[0] for v in dtm.sample(xy)], dtype=float)
        if dtm.nodata is not None:
            z = z[z != dtm.nodata]
    return float(np.median(z)) if len(z) else float("nan")


def aabb(geom):
    """(xmin, ymin, xmax, ymax) of the geometry, mins floored and maxes ceiled."""
    xmin, ymin, xmax, ymax = geom.bounds
    return (int(np.floor(xmin)), int(np.floor(ymin)), int(np.ceil(xmax)), int(np.ceil(ymax)))


# --------------------------------------------------------------------------
# 2. MicMac on the ROI
# --------------------------------------------------------------------------

def _step(project_dir, cmd):
    """Run one mm3d step in project_dir; raise if it fails. mm3d catches Ctrl+C and can still
    exit 0, but Python gets the KeyboardInterrupt too, so the pipeline stops either way."""
    subprocess.run(cmd, cwd=project_dir, check=True)


def run_micmac_roi(name, box, project_dir=MICMAC_DIR, force=False):
    """Malt UrbanMNE + Tawny + Nuage2Ply on a ground box (xmin, ymin, xmax, ymax).
    The matching and ortho folders live in project_dir/ROI-tmp/ and are deleted afterwards
    (also on failure); only the point cloud is kept, as PLY_DIR/<name>.ply (returned).
    Skips the run if that PLY exists, unless force."""
    ply = PLY_DIR / f"{name}.ply"
    if ply.exists() and not force:
        print(f"{name}: {ply} exists, MicMac skipped")
        return ply
    xmin, ymin, xmax, ymax = box
    tmp = project_dir / ROI_TMP
    mec, ortho = f"{ROI_TMP}/MEC-{name}", f"{ROI_TMP}/Ortho-MEC-{name}"
    print(f"=== MicMac {name}  ROI=[{xmin},{ymin},{xmax},{ymax}]")

    tmp.mkdir(exist_ok=True)
    PLY_DIR.mkdir(parents=True, exist_ok=True)
    try:
        # Dense matching in ground geometry, limited to the box (orientation only, no tie points).
        _step(project_dir, ["mm3d", "Malt", "UrbanMNE", PAT, ORI,
                            f"BoxTerrain=[{xmin},{ymin},{xmax},{ymax}]",
                            f"ZoomF={ZOOMF}", f"DirMEC={mec}", f"DirOF={ortho}",
                            "DoOrtho=1", "NbVI=2", "EZA=1"])
        _step(project_dir, ["mm3d", "Tawny", f"{ortho}/", "RadiomEgal=0"])

        # Point cloud from the last matching step (the one at ZoomF).
        nuages = sorted((project_dir / mec).glob("NuageImProf_STD-MALT_Etape_*.xml"),
                        key=lambda p: int(re.search(r"Etape_(\d+)", p.name).group(1)))
        if not nuages:
            raise FileNotFoundError(f"no NuageImProf_STD-MALT_Etape_*.xml in {project_dir / mec}")
        offs = "[" + ",".join(map(str, OFFSET)) + "]"
        _step(project_dir, ["mm3d", "Nuage2Ply", str(nuages[-1].relative_to(project_dir)),
                            f"Attr={ortho}/Orthophotomosaic.tif", f"Offs={offs}",
                            f"Out={ply.resolve()}"])   # absolute: mm3d runs in project_dir
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return ply


# --------------------------------------------------------------------------
# 3. Point clouds
# --------------------------------------------------------------------------

def make_las(x, y, z, rgb, classification=None, crs="EPSG:2154"):
    """LAS 1.4 point format 7 (XYZ + 16-bit RGB), offsets OFFSET, mm precision."""
    header = laspy.LasHeader(point_format=7, version="1.4")
    header.offsets = np.asarray(OFFSET, dtype=float)
    header.scales = np.array([0.001, 0.001, 0.001])
    header.add_crs(CRS(crs))
    las = laspy.LasData(header)
    las.x, las.y, las.z = x, y, z
    las.red, las.green, las.blue = rgb
    if classification is not None:
        las.classification = classification
    return las


def ply_to_las(ply_path):
    """Nuage2Ply output (float32, shifted by OFFSET, 8-bit RGB) -> LasData in real coordinates."""
    p = pdal.Reader.ply(str(ply_path)).pipeline()
    p.execute()
    a = p.arrays[0]
    x, y, z = (a[d].astype(np.float64) + o for d, o in zip("XYZ", OFFSET))
    rgb = [a[c].astype(np.uint16) * 257 for c in ("Red", "Green", "Blue")]
    return make_las(x, y, z, rgb)


def merge_las(clouds):
    """Concatenate LasData objects (same point format)."""
    cat = lambda f: np.concatenate([np.asarray(f(c)) for c in clouds])
    return make_las(cat(lambda c: c.x), cat(lambda c: c.y), cat(lambda c: c.z),
                    [cat(lambda c, k=k: c[k]) for k in ("red", "green", "blue")],
                    cat(lambda c: c.classification))


# --------------------------------------------------------------------------
# 4. roofer
# --------------------------------------------------------------------------

def run_roofer(cloud, gpkg, out_dir):
    """roofer on one LAS/LAZ file and the footprints; raises if it fails."""
    subprocess.run(["roofer", str(cloud), str(gpkg), str(out_dir),
                    "--no-clip-terrain", "--id-attribute", "cleabs",
                    "--h-terrain-attribute", "h_ground"], check=True)


def jsonl_to_json(out_dir):
    """CityJSONSeq -> CityJSON with `cjseq collect`, for every *.city.jsonl under out_dir
    (x.city.jsonl -> x.city.json, next to it). Returns the written paths."""
    written = []
    for src in sorted(Path(out_dir).rglob("*.city.jsonl")):
        dst = src.with_suffix(".json")
        with open(dst, "wb") as f:
            subprocess.run(["cjseq", "collect", str(src)], stdout=f, check=True)
        written.append(dst)
    return written


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--force-micmac", action="store_true", help="rerun MicMac even if the PLY exists")
    g.add_argument("--skip-micmac", action="store_true", help="only use the PLYs already there")
    args = ap.parse_args()

    CLASSIFIED_DIR.mkdir(parents=True, exist_ok=True)

    # 1. footprints
    tile = load_cityjson(CITYJSON)
    fps = select_footprints(tile, PARTS)
    gpkg = OUT_DIR / "footprints.gpkg"
    fps.to_file(gpkg, driver="GPKG")
    print(f"{len(fps)} footprints -> {gpkg}")

    # 2. MicMac, one ROI per building
    plys = {}
    for row in fps.itertuples():
        ply = PLY_DIR / f"{row.cleabs}.ply"
        if not args.skip_micmac:
            try:
                ply = run_micmac_roi(row.cleabs, aabb(row.geometry), force=args.force_micmac)
            except (subprocess.CalledProcessError, FileNotFoundError) as e:
                print(f"{row.cleabs}: MicMac failed ({e})", file=sys.stderr)
                continue
        if ply.exists():
            plys[row.cleabs] = ply
        else:
            print(f"{row.cleabs}: no {ply}", file=sys.stderr)

    # 3. classify each patch, then merge
    union = fps.union_all()
    clouds = []
    for cleabs, ply in plys.items():
        las = classify(ply_to_las(ply), DTM, union)
        las.write(CLASSIFIED_DIR / f"{cleabs}.laz")
        clouds.append(las)
    if not clouds:
        sys.exit("no point clouds")
    merged = OUT_DIR / "merged.laz"
    merge_las(clouds).write(merged)

    # 4. roofer on all the patches at once
    run_roofer(merged, gpkg, OUT_DIR / "roofer")

    # 5. CityJSONSeq -> CityJSON
    jsonl_to_json(OUT_DIR / "roofer")


if __name__ == "__main__":
    main()
