"""
A table of BuildingParts. For each part in PARTS this script saves three screenshots of the
part in IMAGE_PATH and writes one CSV row. The screenshots are drawn as the viewer draws them,
with the photo underneath:

  <part>_surfaces.png        the part isolated: surfaces + edges
  <part>_points_height.png   the LiDAR points around the part, coloured by height (over the
                             min..max z of the whole cloud, from its header), with the part's
                             edges in front
  <part>_points.png          the same points, coloured by class, with the part's edges in front

Each row holds the part ID, the paths of those 3 images (absolute), and
ATTRIBUTES of the part's Building. Images and table go to viewer/make_table/.

Edit the constants below, then from the repo root:
    pixi run python -m viewer.scripts.make_table
"""
import csv
import os
import time

from camera import load_camera
from cj_measure import load_cityjson
from config import (EXTERNAL_XML, IMAGE, INTERNAL_XML, PC_COPC, SURFACES, TEST_LAYERS_DIR)
from viewer.layers import (MIN_PART_MARGIN, LayerStack, Viewport, building_attributes,
                           compose_isolated, draw_points, paste_isolated,
                           paste_isolated_layers, square_around)
from viewer.part_render import render_part
from viewer.point_cloud import cloud_info, load_region, project_cloud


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


# The image, its layers (render-overlay.py, needs the ids layer) and its orientation.
# Another image, e.g.:
#   IMAGE_PATH = f"{T1_INPUT_DIR}/<name>.tif"
#   LAYERS = LAYERS_DIR
#   ORIENTATION = T1_INTERNAL, f"{T1_EXTERNAL}/Orientation-<name>.tif.xml"
IMAGE_PATH = IMAGE
LAYERS = TEST_LAYERS_DIR
ORIENTATION = INTERNAL_XML, EXTERNAL_XML        # internal, external

ATTRIBUTES = ("construction_legere", "origine_du_batiment", "rf_pointcloud_unusable")
SIZE = 800                                      # screenshot side (pixels)
SURFACES_EDGES = {SURFACES: 0.45, "edges": 1.0}     # layer: opacity, as in the viewer
POINT_OPACITY = 1.0
POINT_EDGES = {"edges": 1.0}                    # the part's edges, drawn over the points
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "made_table", "after_p2p")
TABLE = "0_table.csv"


def part_view(box):
    """The SIZE x SIZE view of a part's box (photo pixels): the square the viewer loads the
    point cloud for (the box's longer axis + margins)."""
    x0, y0, x1, y1 = square_around(box)
    return Viewport(x0, y0, SIZE / (x1 - x0), SIZE, SIZE)


def isolated_shot(stack, view, rendered, image_size, opacities):
    """The photo, with the part's own layers (opacities) pasted over it -> PIL image."""
    image = stack.compose(view, {})
    paste_isolated(image, compose_isolated(rendered, opacities), rendered, image_size,
                   stack.size, view)
    return image


def points_shot(stack, view, cloud, colouring, rendered, image_size):
    """The photo, the projected points (point_cloud.Cloud) in `colouring` over it, and the
    part's edges in front if it rendered -> PIL image."""
    image = draw_points(stack.compose(view, {}), cloud.u, cloud.v, cloud.colours[colouring],
                        view, POINT_OPACITY)
    if not isinstance(rendered, str):           # which building: its edges in front
        paste_isolated_layers(image, rendered, POINT_EDGES, image_size, stack.size, view)
    return image


def save(image, pid, kind):
    path = os.path.join(OUT_DIR, f"{pid}_{kind}.png")
    image.save(path)
    return os.path.abspath(path)


def main():
    stack = LayerStack(LAYERS, IMAGE_PATH)
    if stack.ids_info is None:
        raise SystemExit(f"{IMAGE_PATH} has no ids layer in {LAYERS}: render-overlay.py -k ids")
    cam = load_camera(*ORIENTATION, image=IMAGE_PATH)
    image_size = tuple(int(v) for v in cam.size)
    k = stack.size[0] / stack.ids_info["size"][0]      # photo px per full-image px
    print("loading the CityJSON and the point cloud header…")
    tile = load_cityjson(CITYJSON)
    origin = tile.local_origin()
    attributes = building_attributes(CITYJSON, ATTRIBUTES)
    cloud = cloud_info(PC_COPC)
    z_range = cloud.bounds[2], cloud.bounds[5]          # whole-tile z range
    os.makedirs(OUT_DIR, exist_ok=True)

    rows = []
    for i, pid in enumerate(PARTS, 1):
        start = time.perf_counter()
        surfaces = points_height = points = ""
        notes = []
        objects = stack.ids_info["objects"]
        full_box = stack.ids_info["boxes"][objects.index(pid)] if pid in objects else None
        if full_box is None:
            notes.append(f"not in {os.path.basename(IMAGE_PATH)}")
        else:
            view = part_view(stack.box(objects.index(pid) + 1))
            rendered = render_part(tile, origin, cam, pid)
            if isinstance(rendered, str):
                notes.append(rendered.replace("\n", " "))
            else:
                surfaces = save(isolated_shot(stack, view, rendered, image_size, SURFACES_EDGES),
                                pid, "surfaces")
            found = load_region(cloud, cam, square_around(full_box, MIN_PART_MARGIN / k))
            if found is None:
                notes.append("no point cloud here")
            else:
                c = project_cloud(pid, found, cam, stack.size, z_range)
                points_height = save(points_shot(stack, view, c, "height", rendered, image_size),
                                     pid, "points_height")
                points = save(points_shot(stack, view, c, "class", rendered, image_size),
                              pid, "points")
                notes.append(f"{len(c):,} points" + (" (thinned)" if c.thinned else ""))
        if pid not in attributes:
            notes.append(f"not in {os.path.basename(CITYJSON)}")
        values = attributes.get(pid, (None, {}))[1]
        rows.append([pid, surfaces, points_height, points, *(values.get(a, "") for a in ATTRIBUTES)])
        print(f"[{i}/{len(PARTS)}] {pid}  {time.perf_counter() - start:.1f}s  " + ", ".join(notes))
    stack.close()

    path = os.path.join(OUT_DIR, TABLE)
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["building_part", "surfaces_edges", "points_height", "points_class", *ATTRIBUTES])
        writer.writerows(sorted(rows))          # by part ID (zero-padded: string order works)
    print(f"-> {os.path.relpath(path)}")


if __name__ == "__main__":
    main()
