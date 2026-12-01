#!/usr/bin/env python3
"""
Render the LoD2.2 CityJSON buildings from the cameras of oriented images (MicMac) and blend
each rendering over its image, to check how well model and images line up.
Roofs red, walls cyan; only what the camera sees (hidden surfaces are occluded).
White lines mark every visible edge between two surfaces (roof ridges, eaves, wall corners).

Each image <name>.tif is matched with Orientation-<name>.tif.xml in the external
orientation directory and written to <output-dir>/<name>_overlay.jpg.

Camera conventions: see camera.py.
"""
import argparse
import os
import warnings

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.errors import NotGeoreferencedWarning

from camera import (CITYJSON, EXTERNAL_XML, IMAGE, INTERNAL_XML, T1_EXTERNAL, T1_INPUT_DIR,
                    T1_INTERNAL, T1_OUTPUT_DIR, TEST_T1_DIR, list_images, load_camera, load_cameras)
from cj_measure import load_cityjson
from render import building_mesh, render

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)   # raw image: no georef

TEST_OVERLAY = f"{TEST_T1_DIR}/overlay.jpg"
OVERLAY_DIR = f"{T1_OUTPUT_DIR}/overlay"
LOD = "2.2"
SCALE = 0.5                                     # render size relative to the full image
ALPHA = 0.45                                    # opacity of the rendered colours
ID_ZNEAR = 100                                  # near plane (m): far enough for a precise depth buffer


def surface_edges(id_mesh, cam, origin, scale):
    """Pixels where the visible surface changes. Triangle edges inside a surface don't show,
    because all triangles of a surface share one ID colour."""
    rgb, _ = render([id_mesh], cam, origin, scale, znear=ID_ZNEAR)
    ids = rgb.astype(np.int32) @ [1 << 16, 1 << 8, 1]
    edge = np.zeros(ids.shape, bool)
    edge[1:] |= ids[1:] != ids[:-1]
    edge[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    return edge


def overlay(mesh, id_mesh, cam, origin, out_path, scale=SCALE):
    """Render the buildings from one camera and blend them over the camera's image.
    mesh is coloured by surface class, id_mesh by surface (for the edges)."""
    rgb, depth = render([mesh], cam, origin, scale)
    mask = depth > 0
    if not mask.any():
        print("  skipped: no buildings in view")
        return

    # the photo, downsampled to the render size
    with rasterio.open(cam.image) as src:
        photo = src.read([1, 2, 3], out_shape=(3, *mask.shape), resampling=Resampling.average)
    out = np.moveaxis(photo, 0, -1).astype(np.float32)

    # blend the rendering over the photo, then draw the edges
    out[mask] = (1 - ALPHA) * out[mask] + ALPHA * rgb[mask]
    out[surface_edges(id_mesh, cam, origin, scale)] = 255

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    Image.fromarray(out.astype(np.uint8)).save(out_path, quality=90)
    print(f"  wrote {out_path} ({mask.shape[1]}x{mask.shape[0]}, {mask.mean():.0%} of pixels rendered)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "images", nargs="*",
        help=f"raw images, or directories holding *.tif (default: {T1_INPUT_DIR})",
        default=[T1_INPUT_DIR]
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
        "-o", "--output-dir",
        help=f"where <image>_overlay.jpg go (default: {OVERLAY_DIR})",
        default=OVERLAY_DIR
    )
    parser.add_argument(
        "-s", "--scale", type=float,
        help=f"output size relative to the full image (default: {SCALE})",
        default=SCALE
    )
    parser.add_argument(
        "--test", action="store_true",
        help=f"run the single-image test case in {TEST_T1_DIR}/ (ignores other args)"
    )
    args = parser.parse_args()

    if args.test:
        cams = [load_camera(INTERNAL_XML, EXTERNAL_XML, image=IMAGE)]
    else:
        cams = load_cameras(args.internal, args.external_dir, list_images(args.images))

    # the buildings are the same for every image: build the meshes once
    tile = load_cityjson(CITYJSON)
    origin = tile.local_origin()
    mesh = building_mesh(tile, origin, LOD)
    id_mesh = building_mesh(tile, origin, LOD, by_id=True)

    if args.test:
        overlay(mesh, id_mesh, cams[0], origin, TEST_OVERLAY)
        return
    print(f"images = {len(cams)}")
    for i, cam in enumerate(cams, 1):
        print(f"[{i}/{len(cams)}] {cam.name}", flush=True)
        out_path = os.path.join(args.output_dir, f"{os.path.splitext(cam.name)[0]}_overlay.jpg")
        overlay(mesh, id_mesh, cam, origin, out_path, args.scale)


if __name__ == "__main__":
    main()
