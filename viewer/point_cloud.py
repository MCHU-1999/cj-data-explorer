"""
The LiDAR point cloud (COPC, or plain LAS/LAZ) around what an oriented image shows: read only the
region that can project into a box of the image, and colour the points. Used by bd_viewer.py.
A plain LAS/LAZ has no spatial index, so it is read whole each time: fine for small clouds.

The cloud is in Lambert-93 with altitudes (NGF), like the CityJSON and the cameras (camera.py
converts the camera heights with the geoid), so no height conversion is needed.
"""
from dataclasses import dataclass

import numpy as np
import pdal

from camera import pixels_to_ground

MAX_POINTS = 2_000_000                          # more expected: read a coarser COPC level

# ASPRS classes -> colour; anything else: OTHER
CLASS_COLOURS = {
    0: (150, 150, 150), 1: (150, 150, 150),     # never classified, unclassified: grey
    2: (190, 150, 100),                         # ground: tan
    3: (150, 220, 110), 4: (70, 180, 60), 5: (20, 120, 40),     # low / medium / high vegetation
    6: (240, 90, 40),                           # building: orange-red
    9: (50, 120, 230),                          # water: blue
}
OTHER = (220, 60, 220)                          # magenta
# height ramp, low to high: blue, cyan, green, yellow, red
HEIGHT_STOPS = np.array([(40, 60, 220), (0, 200, 230), (60, 200, 60), (240, 220, 40),
                         (220, 40, 30)], float)


@dataclass
class CloudInfo:
    path: str
    bounds: tuple                   # (minx, miny, minz, maxx, maxy, maxz)
    density: float                  # points per m² over the whole tile
    copc: bool = True               # False: plain LAS/LAZ, read whole and cropped


@dataclass
class Points:
    xyz: np.ndarray                 # (n, 3) float64, world coordinates
    classification: np.ndarray      # (n,) uint8
    resolution: float | None        # point spacing it was thinned to, None: all points


def cloud_info(path):
    """Bounds and density of a COPC or plain LAS/LAZ file, from its header only."""
    try:
        q, copc = pdal.Reader.copc(filename=path).pipeline().quickinfo["readers.copc"], True
    except RuntimeError:            # not COPC (the first VLR is not 'copc')
        q, copc = pdal.Reader.las(filename=path).pipeline().quickinfo["readers.las"], False
    b = q["bounds"]
    bounds = b["minx"], b["miny"], b["minz"], b["maxx"], b["maxy"], b["maxz"]
    area = (bounds[3] - bounds[0]) * (bounds[4] - bounds[1])
    return CloudInfo(path, bounds, q["num_points"] / area if area > 0 else 0.0, copc)


def load_region(info, cam, box):
    """The points that can project into `box` (u0, v0, u1, v1, full-image pixels of `cam`):
    the box corners are cast onto the lowest and the highest height of the cloud, and the XY
    box of those 8 ground points is read. -> Points, or None if that is outside the cloud."""
    minx, miny, minz, maxx, maxy, maxz = info.bounds
    u0, v0, u1, v1 = box
    corners = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], float)
    try:
        ground = np.vstack([pixels_to_ground(cam.A, cam.R, cam.C, corners, z) for z in (minz, maxz)])
    except ValueError:                          # rays that miss the planes: not an aerial view
        return None
    x0, y0 = np.maximum(ground[:, :2].min(axis=0), (minx, miny))
    x1, y1 = np.minimum(ground[:, :2].max(axis=0), (maxx, maxy))
    if x1 <= x0 or y1 <= y0:
        return None

    bounds = f"([{x0:.3f},{x1:.3f}],[{y0:.3f},{y1:.3f}])"
    expected = (x1 - x0) * (y1 - y0) * info.density
    resolution = None
    if expected > MAX_POINTS:                   # spacing that gives about MAX_POINTS
        resolution = float(np.sqrt((x1 - x0) * (y1 - y0) / MAX_POINTS))
    if info.copc:                               # reads only the octree nodes it needs
        options: dict = dict(filename=info.path, bounds=bounds)
        if resolution is not None:
            options["resolution"] = resolution
        pipeline = pdal.Reader.copc(**options).pipeline()
    else:                                       # plain LAS/LAZ: read it all, then crop / thin
        stages = pdal.Reader.las(filename=info.path) | pdal.Filter.crop(bounds=bounds)
        if resolution is not None:
            stages |= pdal.Filter.voxeldownsize(cell=resolution, mode="first")
        pipeline = stages
    if pipeline.execute() == 0:
        return None
    a = pipeline.arrays[0]
    xyz = np.column_stack([a["X"], a["Y"], a["Z"]]).astype(np.float64)
    uv, depth = cam.project(xyz)                # keep only what lands in the box
    keep = (depth > 0) & (uv[:, 0] >= u0) & (uv[:, 0] <= u1) & (uv[:, 1] >= v0) & (uv[:, 1] <= v1)
    if not keep.any():
        return None
    return Points(xyz[keep], a["Classification"][keep].astype(np.uint8), resolution)


def class_colours(classification):
    """Fixed colour per ASPRS class -> (n, 3) uint8."""
    lut = np.tile(np.array(OTHER, np.uint8), (256, 1))
    for c, rgb in CLASS_COLOURS.items():
        lut[c] = rgb
    return lut[classification]


def height_colours(z, lo, hi):
    """Blue (lo) to red (hi) -> (n, 3) uint8. Give the same lo, hi for every region (e.g. the
    cloud's header min / max z) so a colour means the same height everywhere."""
    t = np.clip((z - lo) / max(hi - lo, 1e-6), 0, 1) * (len(HEIGHT_STOPS) - 1)
    i = np.minimum(t.astype(int), len(HEIGHT_STOPS) - 2)
    f = (t - i)[:, None]
    return np.rint(HEIGHT_STOPS[i] * (1 - f) + HEIGHT_STOPS[i + 1] * f).astype(np.uint8)


@dataclass
class Cloud:
    """Points of one part, projected into an image (photo-layer pixels), far to near."""
    oid: str
    u: np.ndarray                   # photo pixels
    v: np.ndarray
    colours: dict                   # colouring ("class" / "height") -> (n, 3) uint8
    thinned: bool                   # read at a coarser COPC level (too many points)

    def __len__(self):
        return len(self.u)


def project_cloud(oid, points, cam, photo_size, z_range):
    """Points -> Cloud: projected with `cam`, scaled to a photo layer of photo_size, sorted far
    to near, coloured by class and by height over z_range (lo, hi)."""
    uv, depth = cam.project(points.xyz)
    order = np.argsort(-depth)                  # far to near: the nearest is drawn last
    kx, ky = photo_size[0] / cam.size[0], photo_size[1] / cam.size[1]
    colours = {"class": class_colours(points.classification),
               "height": height_colours(points.xyz[:, 2], *z_range)}
    return Cloud(oid, uv[order, 0] * kx, uv[order, 1] * ky,
                 {name: c[order] for name, c in colours.items()}, points.resolution is not None)
