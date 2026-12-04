"""
The layer files that render-overlay.py wrote for one image: read the part of each that is on
screen, and blend them over the photo. Also the attributes of the CityJSON Buildings. No GUI.
"""
import json
import os
import warnings
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.errors import NotGeoreferencedWarning
from rasterio.windows import Window

from config import IDS, LAYERS, PHOTO, SHADE, ids_info_path, layer_path

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)   # raw image: no georef

BACKGROUND = 40                                 # grey outside the image
CACHE_WINDOWS = 24                              # layer windows kept in memory


def building_attributes(path, keys):
    """CityJSON object ID -> (its Building's ID, {key: value} of that Building). The attributes
    are on the Building, not on its BuildingParts: a part gets those of its parent."""
    objects = json.load(open(path))["CityObjects"]
    out = {}
    for oid, o in objects.items():
        bid = o["parents"][0] if o.get("parents") else oid
        attributes = objects.get(bid, {}).get("attributes", {})
        out[oid] = bid, {k: attributes[k] for k in keys if k in attributes}
    return out


def blend(out, pixels, layer, opacity):
    """Blend one layer (premultiplied RGBA) over `out` (RGB float32), in place.
    SHADE multiplies what is below it, at full strength whatever the surfaces' opacity."""
    if layer == SHADE:                          # 1 outside the buildings
        out *= (255 - pixels[..., 3:] + pixels[..., :3]) / 255
    else:
        out *= 1 - pixels[..., 3:] * (opacity / 255)
        out += pixels[..., :3] * opacity


@dataclass(frozen=True)
class Viewport:
    """The part of the image on screen. Image coordinates are pixels of the photo layer."""
    x: float                        # image position of the canvas' top left corner
    y: float
    zoom: float                     # screen pixels per photo pixel
    w: int                          # canvas size
    h: int


class LayerStack:
    """The layer files of one image."""

    def __init__(self, layers_dir, image):
        self.image = image
        self.layers_dir, self.files = layers_dir, {}
        self.ids = self.ids_info = None         # the IDS layer, not drawn
        self.cache = OrderedDict()
        self.find_files()

    def find_files(self):
        """Open the layers that exist by now and aren't open yet."""
        for layer in (PHOTO, *LAYERS):
            path = layer_path(self.layers_dir, self.image, layer)
            if layer not in self.files and os.path.exists(path):
                self.files[layer] = rasterio.open(path)
        path, info = layer_path(self.layers_dir, self.image, IDS), ids_info_path(self.layers_dir, self.image)
        if self.ids is None and os.path.exists(path) and os.path.exists(info):
            with open(info) as fh:
                self.ids_info = json.load(fh)
            self.ids = rasterio.open(path)

    def pick(self, x, y):
        """The object at photo pixel x, y -> (object ID, its box (x0, y0, x1, y1) in photo
        pixels or None); None if there is no object there."""
        src = self.ids
        col, row = int(x * src.width / self.size[0]), int(y * src.height / self.size[1])
        if not (0 <= col < src.width and 0 <= row < src.height):
            return None
        number = int(src.read(1, window=Window(col, row, 1, 1))[0, 0])
        if number == 0:
            return None
        return self.ids_info["objects"][number - 1], self.box(number)

    def box(self, number):
        """Box (x0, y0, x1, y1) in photo pixels of object `number` (1-based), None if it isn't
        in this image."""
        info = self.ids_info
        box = info["boxes"][number - 1]
        if box is None:
            return None
        sx, sy = self.size[0] / info["size"][0], self.size[1] / info["size"][1]   # full -> photo px
        return box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy

    def find(self, text):
        """Object IDs matching `text`: the exact ID, else the IDs containing it."""
        objects = self.ids_info["objects"]
        if text in objects:
            return [text]
        return [oid for oid in objects if text in oid]

    def __contains__(self, layer):
        return layer in self.files

    @property
    def size(self):
        return self.files[PHOTO].width, self.files[PHOTO].height

    def close(self):
        for src in self.files.values():
            src.close()
        if self.ids is not None:
            self.ids.close()

    def window(self, layer, view):
        """The layer resampled to the viewport -> (pixels (h, w, bands) float32, x, y), where
        x, y is its position on the canvas; None if the layer is out of sight."""
        key = layer, view
        if key not in self.cache:
            self.cache[key] = self._read(layer, view)
            if len(self.cache) > CACHE_WINDOWS:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def _read(self, layer, view):
        src = self.files[layer]
        # layers may be rendered at another --scale than the photo: screen pixels per layer pixel
        sx = view.zoom * self.size[0] / src.width
        sy = view.zoom * self.size[1] / src.height
        # canvas position of the layer's top left corner
        left, top = -view.x * view.zoom, -view.y * view.zoom
        # whole layer pixels covering the canvas
        c0, r0 = max(int(-left // sx), 0), max(int(-top // sy), 0)
        c1 = min(int(np.ceil((view.w - left) / sx)), src.width)
        r1 = min(int(np.ceil((view.h - top) / sy)), src.height)
        if c1 <= c0 or r1 <= r0:
            return None
        # where they go on the canvas
        x0, y0 = round(left + c0 * sx), round(top + r0 * sy)
        x1, y1 = round(left + c1 * sx), round(top + r1 * sy)
        shape = max(y1 - y0, 1), max(x1 - x0, 1)
        resampling = Resampling.nearest if sx >= 1 else Resampling.bilinear
        pixels = src.read(window=Window(c0, r0, c1 - c0, r1 - r0),
                          out_shape=(src.count, *shape), resampling=resampling)
        # cut what sticks out of the canvas
        pixels = pixels[:, max(-y0, 0):view.h - y0, max(-x0, 0):view.w - x0]
        return np.moveaxis(pixels, 0, -1).astype(np.float32), max(x0, 0), max(y0, 0)

    def compose(self, view, opacities):
        """Photo with the layers {layer: opacity 0-1} blended over it -> PIL image.
        SHADE multiplies what is below it, at full strength whatever the surfaces' opacity."""
        out = np.full((view.h, view.w, 3), BACKGROUND, np.float32)
        for layer in (PHOTO, *LAYERS):
            opacity = 1 if layer == PHOTO else opacities.get(layer, 0)
            if opacity == 0 or layer not in self:
                continue
            found = self.window(layer, view)
            if found is None:
                continue
            pixels, x, y = found
            h, w = pixels.shape[:2]
            part = out[y:y + h, x:x + w]
            if layer == PHOTO:
                part[:] = pixels
            else:
                blend(part, pixels, layer, opacity)
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def compose_isolated(rendered, opacities):
    """The crop of an isolated part: its full-resolution photo with its layers -> PIL image."""
    out = rendered.photo.copy()
    for layer in LAYERS:
        opacity = opacities.get(layer, 0)
        if opacity and layer in rendered.layers:
            blend(out, rendered.layers[layer], layer, opacity)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


# --------------------------------------------------------------------------
# One part, drawn into a view (used by the viewer and the scripts)
# --------------------------------------------------------------------------

PART_MARGIN = 0.15                              # around a part, of its larger side
MIN_PART_MARGIN = 15                            # photo pixels
POINT_PX = 2                                    # screen pixels per point side, at zoom <= 1
MAX_POINT_PX = 12                               # ... at most, however far zoomed in


def part_margin(box, min_margin=MIN_PART_MARGIN):
    """Margin around a box (x0, y0, x1, y1): PART_MARGIN of its larger side, at least min_margin."""
    x0, y0, x1, y1 = box
    return max(PART_MARGIN * max(x1 - x0, y1 - y0), min_margin)


def square_around(box, min_margin=MIN_PART_MARGIN):
    """A square around the box's centre, its side the longer axis of the box + margins."""
    x0, y0, x1, y1 = box
    half = max(x1 - x0, y1 - y0) / 2 + part_margin(box, min_margin)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return cx - half, cy - half, cx + half, cy + half


def _crop_transform(rendered, image_size, photo_size, view):
    """PIL affine transform from the view's canvas to the pixels of an isolated part's crop
    -> (size, matrix, resample)."""
    # canvas pixel -> crop pixel: canvas / zoom + view.x = photo px; / k = full-image px
    x0, y0, _ = rendered.crop
    kx = photo_size[0] / image_size[0]                       # photo px per full-image px
    ky = photo_size[1] / image_size[1]
    a, e = rendered.scale / (view.zoom * kx), rendered.scale / (view.zoom * ky)
    c, f = (view.x / kx - x0) * rendered.scale, (view.y / ky - y0) * rendered.scale
    resample = Image.Resampling.NEAREST if a <= 1 else Image.Resampling.BILINEAR
    return (view.w, view.h), (a, 0, c, 0, e, f), resample


def paste_isolated(image, crop, rendered, image_size, photo_size, view):
    """Paste `crop` (compose_isolated of `rendered`: a part_render.Rendered in an image of
    image_size full-image pixels) where it is in `view`, over `image` (PIL, in place).
    photo_size: size of the photo layer, whose pixels `view` is in."""
    size, matrix, resample = _crop_transform(rendered, image_size, photo_size, view)
    drawn = crop.transform(size, Image.Transform.AFFINE, matrix, resample=resample)
    inside = Image.new("L", crop.size, 255).transform(size, Image.Transform.AFFINE, matrix,
                                                       resample=Image.Resampling.NEAREST,
                                                       fillcolor=0)
    image.paste(drawn, (0, 0), inside)


def paste_isolated_layers(image, rendered, opacities, image_size, photo_size, view):
    """Like paste_isolated, but only the part's layers {layer: opacity 0-1}, without its photo:
    e.g. its edges over something else. SHADE is ignored. `image`: PIL RGB, in place."""
    h, w = rendered.photo.shape[:2]
    premult, alpha = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    for layer in LAYERS:
        opacity = opacities.get(layer, 0)
        if opacity and layer != SHADE and layer in rendered.layers:
            pixels = rendered.layers[layer]
            a = pixels[..., 3] * (opacity / 255)
            premult = premult * (1 - a[..., None]) + pixels[..., :3] * opacity
            alpha = alpha * (1 - a) + a
    size, matrix, resample = _crop_transform(rendered, image_size, photo_size, view)

    def warp(array):                            # premultiplied: resample, then divide
        return np.asarray(Image.fromarray(np.clip(array, 0, 255).astype(np.uint8)).transform(
            size, Image.Transform.AFFINE, matrix, resample=resample, fillcolor=0), np.float32)
    colour, mask = warp(premult), warp(alpha * 255)
    colour = colour * 255 / np.maximum(mask, 1)[..., None]
    image.paste(Image.fromarray(np.clip(colour, 0, 255).astype(np.uint8)), (0, 0),
                Image.fromarray(mask.astype(np.uint8)))


def point_px(zoom):
    """Side of a point's square in screen pixels: POINT_PX up to zoom 1, then growing with the
    square root of the zoom (x2 per x4 zoom), at most MAX_POINT_PX."""
    return int(np.clip(round(POINT_PX * np.sqrt(max(zoom, 1))), POINT_PX, MAX_POINT_PX))


def draw_points(image, u, v, colours, view, opacity):
    """Points at photo pixels u, v (far to near) with colours (n, 3) uint8 over `image` (PIL)
    -> new PIL image. Squares of point_px(zoom), centred on the points; the nearest point wins
    a pixel."""
    if opacity == 0 or len(u) == 0:
        return image
    size = point_px(view.zoom)
    lo = size // 2                              # square: from -lo to size - lo - 1 around a point
    x = np.floor((u - view.x) * view.zoom).astype(np.int64)
    y = np.floor((v - view.y) * view.zoom).astype(np.int64)
    keep = (x > lo - size) & (x < view.w + lo) & (y > lo - size) & (y < view.h + lo)
    x, y, colours = x[keep], y[keep], colours[keep]
    # per pixel, the index (far to near order) of the nearest point covering it; -1: none.
    # One pass per offset in the square; within a pass the last write (highest index) wins.
    nearest = np.full(view.h * view.w, -1, np.int64)
    rank = np.arange(len(x))
    for dy in range(-lo, size - lo):
        for dx in range(-lo, size - lo):
            xs, ys = x + dx, y + dy
            inside = (xs >= 0) & (xs < view.w) & (ys >= 0) & (ys < view.h)
            flat = ys[inside] * view.w + xs[inside]
            nearest[flat] = np.maximum(nearest[flat], rank[inside])
    nearest = nearest.reshape(view.h, view.w)
    hit = nearest >= 0
    drawn = colours[nearest[hit]]
    out = np.asarray(image).astype(np.float32)
    out[hit] = out[hit] * (1 - opacity) + drawn * opacity
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
