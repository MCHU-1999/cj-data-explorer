#!/usr/bin/env python3
"""
Render the LoD2.2 CityJSON buildings from the cameras of oriented images (MicMac), to check
how well model and images line up. Writes the layers shown by viewer/bd_viewer.py (-k, default: all)
-> <layers-dir>/<name>/<kind>.tif

  photo     the image itself, downsampled to the render size
  footprint  ground surfaces at their own height, yellow, never hidden (x-ray)
  surfaces   roofs red, walls cyan
  shaded     white buildings, brightness from the orientation of each surface
  edges      white lines: every visible edge between two surfaces
  ids        not drawn: which object (BuildingPart) each pixel shows, 0 = none; uint32.
             ids.json next to it: object ID of each number, and its box in the image

Except for the footprint, only what the camera sees is drawn (hidden surfaces are occluded).
All drawn layers but the photo are RGBA with premultiplied alpha.

Each image <name>.tif is matched with Orientation-<name>.tif.xml in the external
orientation directory.

Camera conventions: see camera.py.
"""
import argparse
import json
import os
import warnings

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.errors import NotGeoreferencedWarning

from camera import list_images, load_camera, load_cameras
from config import (CITYJSON, EXTERNAL_XML, IDS, IMAGE, INTERNAL_XML, LAYERS, LAYERS_DIR, PHOTO,
                    T1_EXTERNAL, T1_INPUT_DIR, T1_INTERNAL, TEST_LAYERS_DIR, TEST_T1_DIR,
                    ids_info_path, layer_path)
from cj_measure import load_cityjson
from render import COLOURS, building_mesh, render

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)   # raw image: no georef

KINDS = (PHOTO, *LAYERS, IDS)
LOD = "2.2"
SCALE = 0.5                                     # render size relative to the full image
ID_ZNEAR = 100                                  # near plane (m): far enough for a precise depth buffer
FOOTPRINT_COLOUR = {"GroundSurface": (255, 220, 0)}
FOOTPRINT_ALPHA = 0.5                           # footprint fill; its outline is opaque
SHADED_COLOURS = dict.fromkeys(COLOURS, (255, 255, 255))


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

def build_meshes(tile, origin, kinds):
    """The meshes the requested kinds need: {mesh name: mesh}. Same for every image."""
    wanted = {                                  # mesh name: (kinds that need it, options)
        "class": (("surfaces",), {}),
        "id": (("edges", IDS), dict(by_id=True)),
        "shaded": (("shaded",), dict(colours=SHADED_COLOURS, shade=True)),
        "ground": (("footprint",), dict(colours=FOOTPRINT_COLOUR)),
        "ground_id": (("footprint",), dict(colours=FOOTPRINT_COLOUR, by_id=True)),
    }
    return {name: building_mesh(tile, origin, LOD, **options)
            for name, (needed_by, options) in wanted.items() if set(needed_by) & set(kinds)}


def surface_objects(tile):
    """The objects of the "id" mesh, and for each of its surface numbers (0 = empty) the
    object number (1-based, 0 = none). Same surface order as building_mesh(by_id=True)."""
    owners = [o.id for o in tile.objects.values() for s in o.surfaces(LOD) if s.semantic in COLOURS]
    objects = list(dict.fromkeys(owners))       # in file order, without repeats
    number = {oid: i for i, oid in enumerate(objects, 1)}
    return objects, np.array([0] + [number[oid] for oid in owners], np.uint32)


def object_boxes(tile, objects, cam):
    """Box (u0, v0, u1, v1) of each object in full-image pixels; None if it isn't in the image."""
    w, h = cam.size
    boxes = []
    for oid in objects:
        rings = [ring for s in tile.objects[oid].surfaces(LOD) for ring in s.rings]
        uv, depth = cam.project(np.vstack(rings))
        (u0, v0), (u1, v1) = uv.min(axis=0), uv.max(axis=0)
        inside = np.all(depth > 0) and u1 > 0 and v1 > 0 and u0 < w and v0 < h
        boxes.append([round(float(c), 1) for c in (u0, v0, u1, v1)] if inside else None)
    return boxes


def surface_edges(id_mesh, cam, origin, scale):
    """Pixels where the visible surface changes. Triangle edges inside a surface don't show,
    because all triangles of a surface share one ID colour."""
    rgb, _ = render([id_mesh], cam, origin, scale, znear=ID_ZNEAR)
    ids = rgb.astype(np.int32) @ [1 << 16, 1 << 8, 1]
    edge = np.zeros(ids.shape, bool)
    edge[1:] |= ids[1:] != ids[:-1]
    edge[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    return edge


def read_photo(cam, scale):
    """The image downsampled to the render size (h, w, 3)."""
    w, h = round(cam.size[0] * scale), round(cam.size[1] * scale)
    with rasterio.open(cam.image) as src:
        photo = src.read([1, 2, 3], out_shape=(3, h, w), resampling=Resampling.average)
    return np.moveaxis(photo, 0, -1)


def rgba(rgb, alpha):
    """RGB (h, w, 3) or one colour, and alpha (h, w) in 0-1 -> premultiplied RGBA uint8."""
    out = np.empty((*alpha.shape, 4), np.uint8)
    rgb = np.broadcast_to(np.asarray(rgb), (*alpha.shape, 3))
    for band in range(3):
        out[..., band] = np.rint(rgb[..., band] * alpha)
    out[..., 3] = np.rint(255 * alpha)
    return out


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def write_layer(path, pixels):
    """Tiled TIFF with overviews, so the viewer reads only what is on screen.
    The 4th band is not tagged as alpha: GDAL would treat it as a mask when averaging, which
    is wrong for premultiplied colours."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    h, w, bands = pixels.shape
    options = (dict(compress="JPEG", photometric="YCBCR", jpeg_quality=90) if bands == 3
               else dict(compress="DEFLATE", photometric="RGB", alpha="NO"))
    part = path + ".part"
    with rasterio.open(part, "w", driver="GTiff", width=w, height=h, count=bands, dtype="uint8",
                       tiled=True, blockxsize=512, blockysize=512, **options) as dst:
        dst.write(np.moveaxis(pixels, -1, 0))
        dst.build_overviews([2, 4, 8, 16], Resampling.average)
    os.replace(part, path)                      # an interrupted run leaves no broken layer


def write_ids(path, ids, info):
    """Object numbers (h, w) as a lossless tiled TIFF, without overviews (averaging numbers
    makes no sense; the viewer reads single pixels), and their objects in ids.json."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    h, w = ids.shape
    part = path + ".part"
    with rasterio.open(part, "w", driver="GTiff", width=w, height=h, count=1, dtype="uint32",
                       tiled=True, blockxsize=512, blockysize=512, compress="DEFLATE") as dst:
        dst.write(ids, 1)
    info_path = os.path.splitext(path)[0] + ".json"
    with open(info_path + ".part", "w") as fh:
        json.dump(info, fh)
    os.replace(info_path + ".part", info_path)
    os.replace(part, path)


def process(cam, meshes, origin, kinds, layers_dir, scale, tile):
    """Write the requested kinds for one image."""
    def write(layer, pixels):
        path = layer_path(layers_dir, cam.name, layer)
        write_layer(path, pixels)
        print(f"  wrote {path}", flush=True)

    if PHOTO in kinds:
        write(PHOTO, read_photo(cam, scale))
    if "surfaces" in kinds:
        rgb, depth = render([meshes["class"]], cam, origin, scale)
        write("surfaces", rgba(rgb, (depth > 0).astype(np.float32)))
    if "shaded" in kinds:
        rgb, depth = render([meshes["shaded"]], cam, origin, scale)
        write("shaded", rgba(rgb, (depth > 0).astype(np.float32)))
    if "footprint" in kinds:
        _, depth = render([meshes["ground"]], cam, origin, scale)
        alpha = np.where(depth > 0, np.float32(FOOTPRINT_ALPHA), np.float32(0))
        alpha[surface_edges(meshes["ground_id"], cam, origin, scale)] = 1
        write("footprint", rgba(FOOTPRINT_COLOUR["GroundSurface"], alpha))
    if "edges" in kinds:
        edge = surface_edges(meshes["id"], cam, origin, scale)
        write("edges", rgba((255, 255, 255), edge.astype(np.float32)))
    if IDS in kinds:
        objects, number = surface_objects(tile)
        rgb, _ = render([meshes["id"]], cam, origin, scale, znear=ID_ZNEAR)
        surface = rgb.astype(np.int32) @ [1 << 16, 1 << 8, 1]
        path = layer_path(layers_dir, cam.name, IDS)
        write_ids(path, number[surface], {"size": [int(v) for v in cam.size], "objects": objects,
                                          "boxes": object_boxes(tile, objects, cam)})
        print(f"  wrote {path} and {ids_info_path(layers_dir, cam.name)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "images", nargs="*",
        help=f"raw images, or directories holding *.tif (default: {T1_INPUT_DIR})",
        default=[T1_INPUT_DIR]
    )
    parser.add_argument(
        "-k", "--kinds", nargs="+", choices=KINDS, metavar="KIND",
        help=f"what to generate: {', '.join(KINDS)} (default: all)",
        default=KINDS
    )
    parser.add_argument(
        "-i", "--internal",
        help=f"internal calibration XML shared by all images (default: {T1_INTERNAL})",
        default=T1_INTERNAL
    )
    parser.add_argument(
        "-e", "--external-dir",
        help=f"directory holding Orientation-<image>.xml (default: {T1_EXTERNAL})",
        default=T1_EXTERNAL
    )
    parser.add_argument(
        "-l", "--layers-dir",
        help=f"where <image>/<kind>.tif go (default: {LAYERS_DIR})",
        default=LAYERS_DIR
    )
    parser.add_argument(
        "-s", "--scale", type=float,
        help=f"output size relative to the full image (default: {SCALE})",
        default=SCALE
    )
    parser.add_argument(
        "--test", action="store_true",
        help=f"run the single-image test case in {TEST_T1_DIR}/ (ignores other args, except -k)"
    )
    args = parser.parse_args()

    if args.test:
        cams = [load_camera(INTERNAL_XML, EXTERNAL_XML, image=IMAGE, name=os.path.basename(IMAGE))]
    else:
        cams = load_cameras(args.internal, args.external_dir, list_images(args.images))

    # the buildings are the same for every image: build the meshes once
    tile = load_cityjson(CITYJSON)
    origin = tile.local_origin()
    meshes = build_meshes(tile, origin, args.kinds)

    if args.test:
        process(cams[0], meshes, origin, args.kinds, TEST_LAYERS_DIR, SCALE, tile)
        return
    print(f"images = {len(cams)}")
    for i, cam in enumerate(cams, 1):
        print(f"[{i}/{len(cams)}] {cam.name}", flush=True)
        process(cam, meshes, origin, args.kinds, args.layers_dir, args.scale, tile)


if __name__ == "__main__":
    main()
