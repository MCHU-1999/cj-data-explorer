"""
Render one BuildingPart on demand from the camera of one oriented image (MicMac), cropped to a
square around it, at the full resolution of the image. The part is rendered alone (x-ray:
neighbours never hide it). Used by bd-viewer-seq.py and bd-viewer.py.

Same layers and colours as render-overlay.py: surfaces, shaded (optional), footprint, edges;
premultiplied RGBA.
"""
import importlib
import time
import warnings
from dataclasses import dataclass, replace

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.errors import NotGeoreferencedWarning
from rasterio.windows import Window

from render import COLOURS, building_mesh, render

overlay = importlib.import_module("render-overlay")     # hyphenated script name
LOD = overlay.LOD

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)   # raw image: no georef

MARGIN = 0.15                                   # around the part, of its larger side
MIN_MARGIN = 30                                 # image pixels
MAX_SIDE = 2000                                 # longest side of a render (pixels)
DEPTH_MARGIN = 50                               # m, before / behind the part (near / far planes)


@dataclass
class Rendered:
    """One part rendered in one image, cropped around it."""
    photo: np.ndarray               # (h, w, 3) float32
    layers: dict                    # name -> premultiplied RGBA (h, w, 4) float32
    scale: float                    # render pixels per image pixel
    crop: tuple                     # (x0, y0, side) of the square crop, full-image pixels
    box: tuple                      # (u0, v0, u1, v1) of the part, full-image pixels
    partial: bool                   # the part sticks out of the image
    seconds: float


def render_part(tile, origin, cam, pid, shaded=False):
    """Rendered, or a message (str) when the part can't be shown in this image.
    shaded: also render the "shaded" layer (white, brightness from the surface orientation)."""
    start = time.perf_counter()
    part = tile.objects[pid]
    surfs = part.surfaces(LOD)
    if not surfs:
        return f"{pid} has no LoD {LOD} geometry"

    # where the part is in the image
    uv, depth = cam.project(np.vstack([ring for s in surfs for ring in s.rings]))
    w, h = cam.size
    (u0, v0), (u1, v1) = uv.min(axis=0), uv.max(axis=0)
    if np.any(depth <= 0) or u1 <= 0 or v1 <= 0 or u0 >= w or v0 >= h:
        return f"{pid}\nis not in\n{cam.name}"
    partial = bool(u0 < 0 or v0 < 0 or u1 > w or v1 > h)

    # crop: a square around the part and a margin, rendered at most MAX_SIDE pixels wide.
    # Near the image border the square is shifted to stay inside, not cut.
    size = max(u1 - u0, v1 - v0)
    side = min(int(np.ceil(size + 2 * max(MARGIN * size, MIN_MARGIN))), w, h)
    x0 = min(max(int(round((u0 + u1 - side) / 2)), 0), w - side)
    y0 = min(max(int(round((v0 + v1 - side) / 2)), 0), h - side)
    cw = ch = side
    scale = min(1.0, MAX_SIDE / max(cw, ch))
    crop = replace(cam, pp=cam.pp - (x0, y0), size=(cw, ch))      # camera of the crop only
    znear, zfar = max(depth.min() - DEPTH_MARGIN, 1.0), depth.max() + DEPTH_MARGIN

    sub = replace(tile, objects={pid: part})

    def mesh(colours, **options):
        """None if the part has no surface of these classes (building_mesh needs one)."""
        if not any(s.semantic in colours for s in surfs):
            return None
        return building_mesh(sub, origin, LOD, colours=colours, **options)

    def draw(m):
        return render([m], crop, origin, scale, znear=znear, zfar=zfar)

    layers = {}
    if (m := mesh(COLOURS)) is not None:
        rgb, d = draw(m)
        layers["surfaces"] = overlay.rgba(rgb, (d > 0).astype(np.float32))
        edge = overlay.surface_edges(mesh(COLOURS, by_id=True), crop, origin, scale)
        layers["edges"] = overlay.rgba((255, 255, 255), edge.astype(np.float32))
        if shaded:
            rgb, d = draw(mesh(overlay.SHADED_COLOURS, shade=True))
            layers["shaded"] = overlay.rgba(rgb, (d > 0).astype(np.float32))
    colours = overlay.FOOTPRINT_COLOUR
    if (m := mesh(colours)) is not None:
        _, d = draw(m)
        alpha = np.where(d > 0, np.float32(overlay.FOOTPRINT_ALPHA), np.float32(0))
        alpha[overlay.surface_edges(mesh(colours, by_id=True), crop, origin, scale)] = 1
        layers["footprint"] = overlay.rgba(colours["GroundSurface"], alpha)

    rh, rw = next(iter(layers.values())).shape[:2] if layers else (round(ch * scale), round(cw * scale))
    with rasterio.open(cam.image) as src:
        photo = src.read([1, 2, 3], window=Window(x0, y0, cw, ch), out_shape=(3, rh, rw),
                         resampling=Resampling.average)
    return Rendered(np.moveaxis(photo, 0, -1).astype(np.float32),
                    {k: v.astype(np.float32) for k, v in layers.items()},
                    scale, (x0, y0, side), (float(u0), float(v0), float(u1), float(v1)),
                    partial, time.perf_counter() - start)
