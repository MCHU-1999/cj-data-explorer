"""
A table of BuildingParts. For each part in PARTS this script saves four screenshots of the
part in IMAGE_PATH and writes one CSV row. The screenshots are drawn as the viewer draws them,
with the photo underneath:

  <part>_original.png        the part in the original model (CITYJSON_ORIGINAL) isolated:
                             surfaces + edges
  <part>_surfaces.png        the part in the type-C model (CITYJSON_TYPE_C) isolated:
                             surfaces + edges
  <part>_points_height.png   the DIM points around the part, coloured by height (over the
                             min..max z of the whole cloud, from its header), with the type-C
                             part's edges in front
  <part>_points.png          the same points, coloured by class, with the type-C part's edges
                             in front

Each row holds the part ID, the paths of those 4 images (absolute), and ATTRIBUTES of the
part's Building in the type-C model. Images and table go to viewer/made_table/type_c/.

Edit the constants below, then from the repo root:
    pixi run python -m viewer.scripts.make_table_c
"""
import csv
import os
import time

from camera import load_camera
from cj_measure import load_cityjson
from config import (EXTERNAL_XML, IMAGE, INTERNAL_XML, CITYJSON, SURFACES, TEST_LAYERS_DIR)
from viewer.layers import (MIN_PART_MARGIN, LayerStack, Viewport, building_attributes,
                           compose_isolated, draw_points, paste_isolated,
                           paste_isolated_layers, square_around)
from viewer.part_render import render_part
from viewer.point_cloud import cloud_info, load_region, project_cloud


CITYJSON_ORIGINAL = "/home/MCHu/Documents/projects/cj-data-explorer/data_t0/toulouse-roof.city.json"
PC_TYPE_C = "data_t1/type_c/merged.laz"
CITYJSON_TYPE_C = "data_t1/type_c/roofer/574204_6276296.city.json"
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
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "made_table", "type_c")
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
    print("loading the CityJSONs and the point cloud header…")
    original = load_cityjson(CITYJSON_ORIGINAL)
    original_origin = original.local_origin()
    tile = load_cityjson(CITYJSON_TYPE_C)
    origin = tile.local_origin()
    attributes = building_attributes(CITYJSON_TYPE_C, ATTRIBUTES)
    cloud = cloud_info(PC_TYPE_C)
    z_range = cloud.bounds[2], cloud.bounds[5]          # whole-tile z range
    os.makedirs(OUT_DIR, exist_ok=True)

    rows = []
    for i, pid in enumerate(PARTS, 1):
        start = time.perf_counter()
        original_surfaces = surfaces = points_height = points = ""
        notes = []
        objects = stack.ids_info["objects"]
        full_box = stack.ids_info["boxes"][objects.index(pid)] if pid in objects else None
        if full_box is None:
            notes.append(f"not in {os.path.basename(IMAGE_PATH)}")
        else:
            view = part_view(stack.box(objects.index(pid) + 1))
            rendered_original = render_part(original, original_origin, cam, pid)
            if isinstance(rendered_original, str):
                notes.append("original: " + rendered_original.replace("\n", " "))
            else:
                original_surfaces = save(isolated_shot(stack, view, rendered_original, image_size,
                                                       SURFACES_EDGES), pid, "original")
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
            notes.append(f"not in {os.path.basename(CITYJSON_TYPE_C)}")
        values = attributes.get(pid, (None, {}))[1]
        rows.append([pid, original_surfaces, surfaces, points_height, points,
                     *(values.get(a, "") for a in ATTRIBUTES)])
        print(f"[{i}/{len(PARTS)}] {pid}  {time.perf_counter() - start:.1f}s  " + ", ".join(notes))
    stack.close()

    path = os.path.join(OUT_DIR, TABLE)
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["building_part", "original_surfaces_edges", "surfaces_edges",
                         "points_height", "points_class", *ATTRIBUTES])
        writer.writerows(sorted(rows))          # by part ID (zero-padded: string order works)
    print(f"-> {os.path.relpath(path)}")


if __name__ == "__main__":
    main()
