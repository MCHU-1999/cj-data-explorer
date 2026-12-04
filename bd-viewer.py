#!/usr/bin/env python3
"""
Two synchronised views of one oriented image, each with its own layers and opacities.
The layers of all buildings are generated beforehand by render-overlay.py.

  drag            pan                       f                  fit the whole image
  wheel           zoom at the cursor        left / right       previous / next image
  double-click    on a building: select it (show its BuildingPart ID) and zoom on it
  ID box + Enter  type a BuildingPart ID (or a unique piece of one): select and zoom on it in
                  this image; a message if no part matches or it isn't in this image
  i / Isolate     toggle: draw the layers of the selected part only (rendered on demand,
                  x-ray), following the selection; Esc: off, back to all buildings
  c / Point cloud toggle: load the LiDAR points (data_t0/PC.copc.laz) around the selected part,
                  projected with the same camera; follows the selection. Drawn in both views
                  ("points" row), coloured by class on the left, by height on the right (over the
                  min..max z of the whole cloud, from its header)
  s               screenshot of the right view, as shown -> ~/Pictures/bd-viewer-screenshots/
The cross marks where the cursor of the other view is. Double-click needs the ids layer
(render-overlay.py -k ids). Changing image keeps the part (and reloads its points).
"""
import argparse
import json
import os
import shlex
import time
import tkinter as tk
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from tkinter import messagebox, ttk

import numpy as np
import rasterio
from PIL import Image, ImageTk
from rasterio.enums import Resampling
from rasterio.errors import NotGeoreferencedWarning
from rasterio.windows import Window

from camera import (CITYJSON, EXTERNAL_XML, IDS, IMAGE, INTERNAL_XML, LAYERS, LAYERS_DIR, PC_COPC,
                    PHOTO, SHADE, SURFACES, T1_EXTERNAL, T1_INPUT_DIR, T1_INTERNAL, TEST_LAYERS_DIR,
                    TEST_T1_DIR, ids_info_path, layer_path, load_camera, oriented_images)
from cj_measure import load_cityjson
from part_render import render_part
from point_cloud import class_colours, cloud_info, height_colours, load_region

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)   # raw image: no georef

BACKGROUND = 40                                 # grey outside the image
MAX_ZOOM = 16                                   # screen pixels per photo pixel
WHEEL_STEP = 1.25
CACHE_WINDOWS = 24                              # layer windows kept in memory
DEFAULT_LAYERS = (("footprint", SHADE), (SURFACES, SHADE, "edges"))    # ticked at start: left, right
DEFAULT_OPACITY = {SURFACES: 45, "footprint": 100, "edges": 100}    # %
PART_MARGIN = 0.15                              # around a double-clicked part, of its larger side
MIN_PART_MARGIN = 15                            # photo pixels
POINTS = "points"                               # the point cloud row of each view
POINT_COLOURING = ("class", "height")           # left, right view
POINT_PX = 2                                    # screen pixels per point side
SCREENSHOT_DIR = os.path.expanduser("~/Pictures/bd-viewer-screenshots")
NOTE_MS = 4000                                  # how long the "saved" note stays


# --------------------------------------------------------------------------
# Reading and blending
# --------------------------------------------------------------------------

def blend(out, pixels, layer, opacity):
    """Blend one layer (premultiplied RGBA) over `out` (RGB float32), in place.
    SHADE multiplies what is below it, at full strength whatever the surfaces' opacity."""
    if layer == SHADE:                          # 1 outside the buildings
        out *= (255 - pixels[..., 3:] + pixels[..., :3]) / 255
    else:
        out *= 1 - pixels[..., 3:] * (opacity / 255)
        out += pixels[..., :3] * opacity


@dataclass
class Isolated:
    """One part rendered alone in the current image (part_render.render_part)."""
    oid: str
    rendered: object                # part_render.Rendered
    image_size: tuple               # full image (w, h): the units of rendered.crop / .box


@dataclass
class Cloud:
    """Point cloud of the selected part, projected into the current image, far to near."""
    oid: str
    u: np.ndarray                   # photo pixels
    v: np.ndarray
    colours: dict                   # colouring ("class" / "height") -> (n, 3) uint8
    thinned: bool                   # read at a coarser COPC level (too many points)

    def __len__(self):
        return len(self.u)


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
# GUI
# --------------------------------------------------------------------------

class Pane:
    """One view: canvas, and a checkbox + opacity slider per layer. SHADE is a plain on/off
    option of SURFACES."""

    def __init__(self, app, column, ticked):
        self.app = app
        self.canvas = tk.Canvas(app.root, bg=f"#{BACKGROUND:02x}{BACKGROUND:02x}{BACKGROUND:02x}",
                                highlightthickness=0, cursor="crosshair", width=800, height=600)
        self.canvas.grid(row=1, column=column, sticky="nsew", padx=2)
        self.photo = None                       # keeps the Tk image alive
        self.view = None                        # what the canvas shows (PIL), for screenshots
        self.isolated = None                    # (key, composed crop) of the isolated part
        self.item = self.canvas.create_image(0, 0, anchor="nw")
        self.cross = [self.canvas.create_line(0, 0, 0, 0, fill="#00ff00", state="hidden")
                      for _ in range(2)]

        controls = ttk.Frame(app.root, padding=6)
        controls.grid(row=2, column=column, sticky="ew")
        controls.columnconfigure(1, weight=1)
        self.shown, self.opacity = {}, {}
        rows = [layer for layer in reversed(LAYERS) if layer != SHADE] + [SHADE]    # top layer first
        for row, layer in enumerate(rows):
            self.shown[layer] = tk.BooleanVar(value=layer in ticked)
            if layer == SHADE:
                self.shade_box = ttk.Checkbutton(controls, text=layer, variable=self.shown[layer],
                                                 command=app.layers_changed)
                self.shade_box.grid(row=row, column=0, sticky="w", padx=(18, 0))
                continue
            self.opacity[layer] = tk.DoubleVar(value=DEFAULT_OPACITY[layer])
            ttk.Checkbutton(controls, text=layer, variable=self.shown[layer],
                            command=app.layers_changed).grid(row=row, column=0, sticky="w")
            label = ttk.Label(controls, width=5, anchor="e")
            ttk.Scale(controls, from_=0, to=100, variable=self.opacity[layer],
                      command=lambda _: app.redraw()).grid(row=row, column=1, sticky="ew", padx=6)
            label.grid(row=row, column=2)
            self.opacity[layer].trace_add(
                "write", lambda *_, v=self.opacity[layer], label=label: label.config(text=f"{v.get():.0f}%"))
            label.config(text=f"{DEFAULT_OPACITY[layer]}%")

        # the point cloud, when loaded: fixed colouring per view
        self.colouring = POINT_COLOURING[column]
        row = len(rows)
        self.shown[POINTS] = tk.BooleanVar(value=True)
        self.opacity[POINTS] = var = tk.DoubleVar(value=100)
        ttk.Checkbutton(controls, text=f"{POINTS} ({self.colouring})", variable=self.shown[POINTS],
                        command=app.redraw).grid(row=row, column=0, sticky="w")
        ttk.Scale(controls, from_=0, to=100, variable=var,
                  command=lambda _: app.redraw()).grid(row=row, column=1, sticky="ew", padx=6)
        label = ttk.Label(controls, width=5, anchor="e", text="100%")
        label.grid(row=row, column=2)
        var.trace_add("write", lambda *_, v=var, label=label: label.config(text=f"{v.get():.0f}%"))

        c = self.canvas
        c.bind("<Configure>", lambda e: app.redraw())
        c.bind("<ButtonPress-1>", app.drag_start)
        c.bind("<B1-Motion>", lambda e: (app.drag(e), app.point(self, e)))
        c.bind("<Motion>", lambda e: app.point(self, e))
        c.bind("<Leave>", lambda e: app.point(self, None))
        c.bind("<Double-Button-1>", lambda e: app.double_click(self, e))
        c.bind("<MouseWheel>", lambda e: app.wheel(self, e, e.delta > 0))      # Windows, macOS
        c.bind("<Button-4>", lambda e: app.wheel(self, e, True))               # Linux
        c.bind("<Button-5>", lambda e: app.wheel(self, e, False))

    @property
    def size(self):
        return self.canvas.winfo_width(), self.canvas.winfo_height()

    def ticked(self):
        """Layers to draw: SHADE only counts together with SURFACES."""
        return [layer for layer in LAYERS if self.shown[layer].get()
                and (layer != SHADE or self.shown[SURFACES].get())]

    def draw(self):
        if self.app.stack is None or PHOTO not in self.app.stack:
            self.canvas.itemconfig(self.item, image="")
            self.photo = self.view = None
            return
        opacities = {layer: 1 if layer == SHADE else self.opacity[layer].get() / 100
                     for layer in self.ticked()}
        view = self.app.viewport(self)
        if self.app.isolated is None:
            self.view = self.app.stack.compose(view, opacities)
        else:                                   # photo only, then the part's own crop over it
            self.view = self.app.stack.compose(view, {})
            self.paste_isolated(view, opacities)
        if self.app.cloud is not None and self.shown[POINTS].get():
            self.draw_points(view, self.opacity[POINTS].get() / 100)
        self.photo = ImageTk.PhotoImage(self.view)
        self.canvas.itemconfig(self.item, image=self.photo)

    def draw_points(self, view, opacity):
        """The loaded points over the view: POINT_PX squares; the nearest point wins a pixel."""
        cloud = self.app.cloud
        if opacity == 0 or len(cloud) == 0:
            return
        x = np.floor((cloud.u - view.x) * view.zoom).astype(np.int64)
        y = np.floor((cloud.v - view.y) * view.zoom).astype(np.int64)
        keep = (x > -POINT_PX) & (x < view.w) & (y > -POINT_PX) & (y < view.h)
        x, y, colours = x[keep], y[keep], cloud.colours[self.colouring][keep]
        # every pixel of every square, point by point (far to near): the last write wins
        d = np.arange(POINT_PX)
        xs = (x[:, None, None] + d[None, None, :]).repeat(POINT_PX, axis=1).ravel()
        ys = (y[:, None, None] + d[None, :, None]).repeat(POINT_PX, axis=2).ravel()
        rgb = np.repeat(colours, POINT_PX * POINT_PX, axis=0)
        inside = (xs >= 0) & (xs < view.w) & (ys >= 0) & (ys < view.h)
        xs, ys, rgb = xs[inside], ys[inside], rgb[inside]
        drawn = np.zeros((view.h, view.w, 3), np.uint8)
        hit = np.zeros((view.h, view.w), bool)
        drawn[ys, xs] = rgb
        hit[ys, xs] = True
        out = np.asarray(self.view).astype(np.float32)
        out[hit] = out[hit] * (1 - opacity) + drawn[hit] * opacity
        self.view = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))

    def paste_isolated(self, view, opacities):
        """Draw the isolated part's crop (full-resolution photo + its layers) where it is."""
        iso = self.app.isolated
        r = iso.rendered
        key = id(r), tuple(sorted(opacities.items()))
        if self.isolated is None or self.isolated[0] != key:
            self.isolated = key, compose_isolated(r, opacities)
        crop = self.isolated[1]
        # canvas pixel -> crop pixel: canvas / zoom + view.x = photo px; / k = full-image px
        x0, y0, _ = r.crop
        kx = self.app.stack.size[0] / iso.image_size[0]          # photo px per full-image px
        ky = self.app.stack.size[1] / iso.image_size[1]
        a, e = r.scale / (view.zoom * kx), r.scale / (view.zoom * ky)
        c, f = (view.x / kx - x0) * r.scale, (view.y / ky - y0) * r.scale
        size, matrix = (view.w, view.h), (a, 0, c, 0, e, f)
        resample = Image.Resampling.NEAREST if a <= 1 else Image.Resampling.BILINEAR
        drawn = crop.transform(size, Image.Transform.AFFINE, matrix, resample=resample)
        inside = Image.new("L", crop.size, 255).transform(size, Image.Transform.AFFINE, matrix,
                                                           resample=Image.Resampling.NEAREST,
                                                           fillcolor=0)
        self.view.paste(drawn, (0, 0), inside)

    def show_cross(self, xy):
        for line in self.cross:
            self.canvas.itemconfig(line, state="hidden" if xy is None else "normal")
        if xy is not None:
            x, y = xy
            self.canvas.coords(self.cross[0], x - 12, y, x + 13, y)
            self.canvas.coords(self.cross[1], x, y - 12, x, y + 13)


class Viewer:
    def __init__(self, root, images, layers_dir, camera_of, test=False):
        self.root, self.images, self.layers_dir, self.test = root, images, layers_dir, test
        self.camera_of, self.cams = camera_of, {}       # image path -> Camera, loaded when needed
        self.tile = self.origin = None          # the CityJSON, loaded at the first double-click
        self.isolated = None                    # Isolated: only this part is drawn
        self.cloud_meta = None                  # point_cloud.CloudInfo, read when first needed
        self.cloud = None                       # Cloud: the loaded points
        self.stack = None
        self.centre, self.zoom = None, 1.0      # shared by both views; None: fit at next draw
        self.drag_from = None
        self.pending = None
        root.title("Layer viewer")

        bar = ttk.Frame(root, padding=6)
        bar.grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Button(bar, text="<", width=3, command=lambda: self.step(-1)).pack(side="left")
        self.names = [os.path.basename(p) for p in images]
        self.combo = ttk.Combobox(bar, values=self.names, state="readonly", width=36)
        self.combo.pack(side="left", padx=4)
        self.combo.bind("<<ComboboxSelected>>", lambda e: self.open(self.combo.current()))
        ttk.Button(bar, text=">", width=3, command=lambda: self.step(1)).pack(side="left")
        ttk.Button(bar, text="Fit", command=self.fit).pack(side="left", padx=12)
        ttk.Label(bar, text="BuildingPart").pack(side="left")
        self.part = None                        # the selected part ID
        self.part_var = tk.StringVar()          # shows it; type an ID + Enter to find one
        self.entry = ttk.Entry(bar, textvariable=self.part_var, width=40, font=("TkFixedFont", 11))
        self.entry.pack(side="left", padx=4)
        self.entry.bind("<Return>", lambda e: self.query())
        self.entry.bind("<KP_Enter>", lambda e: self.query())
        self.entry.bind("<Escape>", lambda e: self.leave_entry())
        self.isolate_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Isolate part", variable=self.isolate_var, style="Toolbutton",
                        command=self.isolate_toggled).pack(side="left", padx=4)
        self.cloud_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Point cloud", variable=self.cloud_var, style="Toolbutton",
                        command=self.cloud_toggled).pack(side="left", padx=4)
        ttk.Button(bar, text="Screenshot", command=self.screenshot).pack(side="left", padx=4)
        self.note = ttk.Label(bar, foreground="#808080")
        self.note.pack(side="left", padx=4)
        self.note_timer = None
        self.status = ttk.Label(bar)
        self.status.pack(side="right")

        root.rowconfigure(1, weight=1)
        self.panes = [Pane(self, column, ticked) for column, ticked in enumerate(DEFAULT_LAYERS)]
        for column in range(2):
            root.columnconfigure(column, weight=1, uniform="panes")
        for key, action in (("<Key-f>", self.fit),
                            ("<Left>", lambda: self.step(-1)),
                            ("<Right>", lambda: self.step(1)),
                            ("<Key-s>", self.screenshot),
                            ("<Escape>", self.show_all),
                            ("<Key-i>", lambda: (self.isolate_var.set(not self.isolate_var.get()),
                                                 self.isolate_toggled())),
                            ("<Key-c>", lambda: (self.cloud_var.set(not self.cloud_var.get()),
                                                 self.cloud_toggled()))):
            root.bind(key, lambda e, action=action: self.key(e, action))

    # -- images and layers --------------------------------------------------

    def open(self, index):
        if self.stack is not None:
            old_size = self.stack.size if PHOTO in self.stack else None
            self.stack.close()
        else:
            old_size = None
        self.index = index
        self.combo.current(index)
        self.combo.selection_clear()
        self.root.focus_set()                   # arrow keys change image, not the dropdown
        self.stack = LayerStack(self.layers_dir, self.images[index])
        if PHOTO in self.stack and self.stack.size != old_size:
            self.centre = None
        if self.isolate_var.get() and self.selected():      # the same part, in this image
            self.isolate(self.selected(), zoom=True)
        if self.cloud_var.get() and self.selected():        # its points, seen from here
            self.load_cloud()
        elif self.cloud is not None:            # projected for the previous image
            self.cloud_off("point cloud unloaded: no building selected")
        self.redraw()
        self.layers_changed()

    def step(self, d):
        self.open((self.index + d) % len(self.images))

    def key(self, event, action):
        """A window-wide key: not while typing in the ID box, nor on widgets using arrows."""
        if not isinstance(event.widget, (ttk.Entry, ttk.Scale, ttk.Combobox)):
            action()

    def layers_changed(self):
        """Redraw; warn about ticked layers without a file, and untick them."""
        self.stack.find_files()
        wanted = [PHOTO, *(layer for layer in LAYERS
                           if any(layer in pane.ticked() for pane in self.panes))]
        missing = [layer for layer in wanted if layer not in self.stack]
        for pane in self.panes:
            for layer in missing:
                if layer != PHOTO:
                    pane.shown[layer].set(False)
            pane.shade_box.state(["!disabled" if pane.shown[SURFACES].get() else "disabled"])
        self.redraw()
        if missing:
            self.root.update_idletasks()
            messagebox.showwarning("Layers not generated", self.missing_message(missing),
                                   parent=self.root)

    def missing_message(self, missing):
        image = self.images[self.index]
        command = "pixi run python render-overlay.py "
        if self.test:
            command += "--test "
        else:
            command += shlex.quote(image) + " "
        command += "-k " + " ".join(missing)
        if not self.test and self.layers_dir != LAYERS_DIR:
            command += " -l " + shlex.quote(self.layers_dir)
        return (f"{os.path.basename(image)} has no: {', '.join(missing)}\n\n"
                f"Generate first with\n\n{command}\n\nthen tick the layer or select the image again.")

    def screenshot(self):
        """Save the right view as shown: [<part>_]<image>_<time>.png in SCREENSHOT_DIR,
        with the BuildingPart ID when one is shown (double-clicked)."""
        view = self.panes[1].view
        if view is None:
            self.root.bell()
            self.show_note("nothing to save")
            return
        os.makedirs(SCREENSHOT_DIR, exist_ok=True)
        prefix = f"{self.part}_" if self.part else ""
        name = f"{prefix}_{time.strftime('%Y%m%d-%H%M%S')}.png"
        view.save(os.path.join(SCREENSHOT_DIR, name))
        self.show_note(f"saved {name}")

    def show_note(self, text):
        """A short grey note in the top bar that clears itself."""
        if self.note_timer is not None:
            self.root.after_cancel(self.note_timer)
        self.note.config(text=text)
        self.note_timer = self.root.after(NOTE_MS, lambda: self.note.config(text=""))

    # -- shared view --------------------------------------------------------

    def viewport(self, pane):
        w, h = pane.size
        return Viewport(self.centre[0] - w / 2 / self.zoom, self.centre[1] - h / 2 / self.zoom,
                        self.zoom, w, h)

    def fit_zoom(self):
        w, h = self.stack.size
        return min(min(pane.size[0] / w, pane.size[1] / h) for pane in self.panes)

    def ready(self):
        return self.stack is not None and PHOTO in self.stack and self.centre is not None

    def fit(self):
        self.centre = None
        self.redraw()

    def double_click(self, pane, event):
        """On a building: select it (show its ID) and zoom on it; isolated too if the toggle is
        on. Elsewhere: clear the selection, unless a part is isolated."""
        if not self.ready():
            return
        if self.stack.ids is None:
            self.show_note(f"no {IDS} layer: render-overlay.py -k {IDS}")
            return
        view = self.viewport(pane)
        found = self.stack.pick(view.x + event.x / self.zoom, view.y + event.y / self.zoom)
        if found is None:
            if not self.isolate_var.get():
                self.select(None)
            return
        self.focus_part(*found)

    def focus_part(self, oid, box):
        """Select a part, zoom on its box (photo pixels), and let Isolate / Point cloud follow."""
        self.select(oid)
        if box is not None:
            self.zoom_to(box)
        if self.isolate_var.get():
            self.isolate(oid)
        if self.cloud_var.get():
            self.load_cloud()

    def query(self):
        """Enter in the ID box: find the part (exact ID, or a unique piece of one) in this image
        and focus it; otherwise a message, and the box shows the selection again."""
        text = self.part_var.get().strip()
        self.leave_entry()
        if not text or text == self.part or not self.ready():
            return
        if self.stack.ids is None:
            messagebox.showwarning("No ids layer", f"{self.names[self.index]} has no {IDS} layer:\n\n"
                                   f"pixi run python render-overlay.py -k {IDS}", parent=self.root)
            return
        found = self.stack.find(text)
        if not found:
            messagebox.showwarning("Not found", f"No BuildingPart matches\n\n{text}", parent=self.root)
            return
        if len(found) > 1:
            shown = "\n".join(found[:8]) + ("\n…" if len(found) > 8 else "")
            messagebox.showwarning("Several matches", f"{len(found)} BuildingParts contain "
                                   f"{text!r}:\n\n{shown}\n\nType more of the ID.", parent=self.root)
            return
        oid = found[0]
        box = self.stack.box(self.stack.ids_info["objects"].index(oid) + 1)
        if box is None:
            messagebox.showwarning("Not in this image",
                                   f"{oid}\n\nis not in {self.names[self.index]}.", parent=self.root)
            return
        self.focus_part(oid, box)

    def leave_entry(self):
        """Show the selection again in the ID box, and give the keys back to the views."""
        self.part_var.set(self.part or "")
        self.root.focus_set()

    def select(self, oid):
        self.part = oid
        self.part_var.set(oid or "")

    def selected(self):
        """The selected part ID (double-clicked or found by ID), or None."""
        return self.part

    def isolate_toggled(self):
        """The Isolate button: isolate the selected part, or draw all buildings again."""
        if not self.isolate_var.get():
            self.show_all()
        elif self.selected() is None:
            self.isolate_var.set(False)
            self.root.bell()
            self.show_note("double-click a building first")
        elif self.ready():
            self.isolate(self.selected())

    def isolate(self, oid, zoom=False):
        """Render `oid` alone in the current image and draw only it; zoom: on it too.
        If it isn't in this image, back to all buildings, toggle off (with a note)."""
        if PHOTO not in self.stack:
            return
        if self.tile is None:
            self.status.config(text="loading the CityJSON…")
            self.root.update_idletasks()
            self.tile = load_cityjson(CITYJSON)
            self.origin = self.tile.local_origin()
        cam = self.camera()
        self.status.config(text="rendering the part…")
        self.root.update_idletasks()
        r = render_part(self.tile, self.origin, cam, oid, shaded=True)
        if isinstance(r, str):                  # not in this image: keep the selection
            self.isolated = None
            self.isolate_var.set(False)
            self.show_note(r.replace("\n", " "))
            self.redraw()
            return
        self.isolated = Isolated(oid, r, tuple(int(v) for v in cam.size))
        if zoom:                                # full-image px -> photo px
            kx, ky = self.stack.size[0] / cam.size[0], self.stack.size[1] / cam.size[1]
            u0, v0, u1, v1 = r.box
            self.zoom_to((u0 * kx, v0 * ky, u1 * kx, v1 * ky))
        self.redraw()

    def camera(self):
        """The camera of the current image, loaded once."""
        path = self.images[self.index]
        if path not in self.cams:
            self.cams[path] = self.camera_of(path)
        return self.cams[path]

    def cloud_toggled(self):
        """The Point cloud button: load the points around the selected part, or drop them."""
        if not self.cloud_var.get():
            self.cloud = None
            self.redraw()
        elif self.selected() is None:
            self.cloud_var.set(False)
            self.root.bell()
            self.show_note("double-click a building first")
        elif self.ready():
            self.load_cloud()

    def cloud_off(self, note):
        self.cloud = None
        self.cloud_var.set(False)
        self.show_note(note)
        self.redraw()

    def load_cloud(self):
        """Load the points that project into the selected part's box (the double-click zoom
        box, with its margin) in this image. None there: toggle off, with a note."""
        oid = self.selected()
        if oid is None or PHOTO not in self.stack:
            return
        info = self.stack.ids_info
        if info is None:
            self.cloud_off(f"no {IDS} layer: render-overlay.py -k {IDS}")
            return
        box = info["boxes"][info["objects"].index(oid)] if oid in info["objects"] else None
        if box is None:
            self.cloud_off(f"{oid} is not in {self.names[self.index]}")
            return
        # the margin of zoom_to, in full-image pixels
        k = self.stack.size[0] / info["size"][0]           # photo px per full-image px
        u0, v0, u1, v1 = box
        margin = max(PART_MARGIN * max(u1 - u0, v1 - v0), MIN_PART_MARGIN / k)
        box = u0 - margin, v0 - margin, u1 + margin, v1 + margin

        self.status.config(text="loading the point cloud…")
        self.root.update_idletasks()
        if self.cloud_meta is None:
            self.cloud_meta = cloud_info(PC_COPC)
        cam = self.camera()
        points = load_region(self.cloud_meta, cam, box)
        if points is None:
            self.cloud_off(f"no point cloud here ({os.path.basename(PC_COPC)} covers 1 tile)")
            return
        uv, depth = cam.project(points.xyz)
        order = np.argsort(-depth)              # far to near: the nearest is drawn last
        kx, ky = self.stack.size[0] / cam.size[0], self.stack.size[1] / cam.size[1]
        colours = {"class": class_colours(points.classification),
                   "height": height_colours(points.xyz[:, 2], self.cloud_meta.bounds[2],
                                            self.cloud_meta.bounds[5])}     # whole-tile z range
        self.cloud = Cloud(oid, uv[order, 0] * kx, uv[order, 1] * ky,
                           {name: c[order] for name, c in colours.items()},
                           points.resolution is not None)
        n = len(self.cloud)
        self.show_note(f"{n:,} point{'s' if n != 1 else ''}" + (" (thinned)" if self.cloud.thinned else ""))
        self.redraw()

    def show_all(self):
        """Esc / toggle off: draw the layers of all buildings again; the selection stays."""
        self.isolate_var.set(False)
        if self.isolated is None:
            return
        self.isolated = None
        self.redraw()

    def zoom_to(self, box):
        """Centre both views on a box (photo pixels) and zoom so it fits with a margin."""
        x0, y0, x1, y1 = box
        margin = max(PART_MARGIN * max(x1 - x0, y1 - y0), MIN_PART_MARGIN)
        w, h = x1 - x0 + 2 * margin, y1 - y0 + 2 * margin
        zoom = min(min(pane.size[0] / w, pane.size[1] / h) for pane in self.panes)
        self.move_to((x0 + x1) / 2, (y0 + y1) / 2, min(zoom, max(MAX_ZOOM, self.fit_zoom())))

    def redraw(self):
        """Draw both views once, when Tk has handled all waiting events."""
        if self.pending is None:
            self.pending = self.root.after_idle(self.draw)

    def draw(self):
        self.pending = None
        if min(min(pane.size) for pane in self.panes) < 2:      # window not laid out yet
            return
        if self.stack is not None and PHOTO in self.stack and self.centre is None:
            w, h = self.stack.size
            self.centre, self.zoom = (w / 2, h / 2), self.fit_zoom()
        for pane in self.panes:
            pane.draw()
        if not self.ready():
            self.status.config(text="no photo layer")
            return
        text = f"zoom {self.zoom:.0%}"
        if self.isolated is not None:
            text = "one part only (Esc: all) · " + text
        if self.cloud is not None:
            text += f" · {len(self.cloud):,} points"
        self.status.config(text=text)

    def drag_start(self, event):
        self.drag_from = event.x, event.y

    def drag(self, event):
        if self.drag_from is None or not self.ready():
            return
        dx, dy = event.x - self.drag_from[0], event.y - self.drag_from[1]
        self.drag_from = event.x, event.y
        self.move_to(self.centre[0] - dx / self.zoom, self.centre[1] - dy / self.zoom)

    def wheel(self, pane, event, closer):
        if not self.ready():
            return
        view = self.viewport(pane)
        x, y = view.x + event.x / self.zoom, view.y + event.y / self.zoom      # under the cursor
        zoom = self.zoom * (WHEEL_STEP if closer else 1 / WHEEL_STEP)
        fit = self.fit_zoom()
        zoom = min(max(zoom, fit / 2), max(MAX_ZOOM, fit))
        self.move_to(x + (self.centre[0] - x) * self.zoom / zoom,
                     y + (self.centre[1] - y) * self.zoom / zoom, zoom)

    def move_to(self, x, y, zoom=None):
        """Move both views; the centre stays inside the image."""
        w, h = self.stack.size
        self.centre = min(max(x, 0), w), min(max(y, 0), h)
        self.zoom = zoom or self.zoom
        self.redraw()

    def point(self, pane, event):
        """Show the cursor of one view as a cross in the other one."""
        other = self.panes[1 - self.panes.index(pane)]
        pane.show_cross(None)
        if event is None:
            other.show_cross(None)
            return
        # both views share their centre, so the offset from the middle is the same
        other.show_cross((event.x + (other.size[0] - pane.size[0]) / 2,
                          event.y + (other.size[1] - pane.size[1]) / 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "-l", "--layers-dir",
        help=f"where render-overlay.py wrote <image>/<kind>.tif (default: {LAYERS_DIR})",
        default=LAYERS_DIR
    )
    parser.add_argument(
        "--test", action="store_true",
        help=f"open the single-image test case in {TEST_T1_DIR}/ (ignores other args)"
    )
    args = parser.parse_args()

    root = tk.Tk()
    if args.test:
        def camera_of(path):
            return load_camera(INTERNAL_XML, EXTERNAL_XML, image=path, name=os.path.basename(path))
        viewer = Viewer(root, [IMAGE], TEST_LAYERS_DIR, camera_of, test=True)
    else:
        def camera_of(path):
            name = os.path.basename(path)
            return load_camera(T1_INTERNAL, os.path.join(T1_EXTERNAL, f"Orientation-{name}.xml"),
                               image=path, name=name)
        viewer = Viewer(root, oriented_images([T1_INPUT_DIR], T1_EXTERNAL), args.layers_dir, camera_of)
    root.update()                               # lay out the window before the first draw
    viewer.open(0)
    root.mainloop()


if __name__ == "__main__":
    main()
