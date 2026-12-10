"""
The ground extent of each BuildingPart in PARTS, from CITYJSON: the XY bounds of the part's
GroundSurface surfaces (all its surfaces if it has none), in the file's CRS, mins floored and
maxes ceiled to whole units. Prints one line per part, sorted by ID:

    <part> <xmin> <ymin> <xmax> <ymax>

From the repo root:
    pixi run python -m viewer.scripts.part_extents
"""
import sys

import numpy as np

from cj_measure import load_cityjson


CITYJSON = "/home/MCHu/Documents/projects/Points2Prints/data/tiles/Toulouse_selected/roof/roofprints-3-roof.city.json"
PARTS = [
    "BATIMENT0000000347579487-0",
    "BATIMENT0000000347579603-0",
    "BATIMENT0000000347579880-0",
    "BATIMENT0000000347580212-0",
    "BATIMENT0000000347580223-0",
    "BATIMENT0000000347580468-0",
    "BATIMENT0000000347580502-0",
    "BATIMENT0000000347580663-0",
    "BATIMENT0000000347580674-0",
    "BATIMENT0000000347580676-0",
    "BATIMENT0000000347580710-0",
    "BATIMENT0000000347580793-0",
    "BATIMENT0000000347580798-0",
    "BATIMENT0000000347580999-0",
    "BATIMENT0000000347581007-0",
    "BATIMENT0000000347581018-0",
    "BATIMENT0000000347581026-0",
    "BATIMENT0000000347581078-0",
    "BATIMENT0000000347581305-0",
    "BATIMENT0000000347581328-0",
    "BATIMENT0000002340118687-0",
    "BATIMENT0000002500199849-0",
]
LOD = "2.2"


def ground_extent(obj):
    """(xmin, ymin, xmax, ymax) of the object's ground surfaces at LOD, widened to whole units
    (mins floored, maxes ceiled), None if no geometry."""
    surfaces = obj.surfaces(LOD, "GroundSurface") or obj.surfaces(LOD)
    if not surfaces:
        return None
    xy = np.vstack([ring[:, :2] for s in surfaces for ring in s.rings])
    (xmin, ymin), (xmax, ymax) = np.floor(xy.min(axis=0)), np.ceil(xy.max(axis=0))
    return int(xmin), int(ymin), int(xmax), int(ymax)


def main():
    tile = load_cityjson(CITYJSON)
    for pid in sorted(PARTS):
        obj = tile.objects.get(pid)
        extent = ground_extent(obj) if obj is not None else None
        if extent is None:
            print(f"{pid} not found" if obj is None else f"{pid} no LoD {LOD} geometry",
                  file=sys.stderr)
            continue
        print(pid, *extent)


if __name__ == "__main__":
    main()
