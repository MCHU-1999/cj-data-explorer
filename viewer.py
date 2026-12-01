#!/usr/bin/env python3
"""
Two synchronised views of one oriented image, each with its own layers and opacities.
Only opens files: the layers are generated beforehand by render-overlay.py.

  drag            pan                       f / double-click   fit the whole image
  wheel           zoom at the cursor        left / right       previous / next image
The cross marks where the cursor of the other view is.
"""
import argparse
import os
import shlex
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

from camera import (IMAGE, LAYERS, LAYERS_DIR, MICMAC_SIDE_FILES, PHOTO, SHADE, SURFACES,
                    T1_EXTERNAL, T1_INPUT_DIR, TEST_LAYERS_DIR, TEST_T1_DIR, layer_path, list_images)

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)   # raw image: no georef

BACKGROUND = 40                                 # grey outside the image
MAX_ZOOM = 16                                   # screen pixels per photo pixel
WHEEL_STEP = 1.25
CACHE_WINDOWS = 24                              # layer windows kept in memory
DEFAULT_LAYERS = (("footprint", SHADE), (SURFACES, SHADE, "edges"))    # ticked at start: left, right
DEFAULT_OPACITY = {SURFACES: 45, "footprint": 100, "edges": 100}    # %


# --------------------------------------------------------------------------
# Reading and blending
# --------------------------------------------------------------------------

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
        self.cache = OrderedDict()
        self.find_files()

    def find_files(self):
        """Open the layers that exist by now and aren't open yet."""
        for layer in (PHOTO, *LAYERS):
            path = layer_path(self.layers_dir, self.image, layer)
            if layer not in self.files and os.path.exists(path):
                self.files[layer] = rasterio.open(path)

    def __contains__(self, layer):
        return layer in self.files

    @property
    def size(self):
        return self.files[PHOTO].width, self.files[PHOTO].height

    def close(self):
        for src in self.files.values():
            src.close()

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
            elif layer == SHADE:                # 1 outside the buildings
                part *= (255 - pixels[..., 3:] + pixels[..., :3]) / 255
            else:                               # premultiplied alpha
                part *= 1 - pixels[..., 3:] * (opacity / 255)
                part += pixels[..., :3] * opacity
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

        c = self.canvas
        c.bind("<Configure>", lambda e: app.redraw())
        c.bind("<ButtonPress-1>", app.drag_start)
        c.bind("<B1-Motion>", lambda e: (app.drag(e), app.point(self, e)))
        c.bind("<Motion>", lambda e: app.point(self, e))
        c.bind("<Leave>", lambda e: app.point(self, None))
        c.bind("<Double-Button-1>", lambda e: app.fit())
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
            self.photo = None
            return
        opacities = {layer: 1 if layer == SHADE else self.opacity[layer].get() / 100
                     for layer in self.ticked()}
        self.photo = ImageTk.PhotoImage(self.app.stack.compose(self.app.viewport(self), opacities))
        self.canvas.itemconfig(self.item, image=self.photo)

    def show_cross(self, xy):
        for line in self.cross:
            self.canvas.itemconfig(line, state="hidden" if xy is None else "normal")
        if xy is not None:
            x, y = xy
            self.canvas.coords(self.cross[0], x - 12, y, x + 13, y)
            self.canvas.coords(self.cross[1], x, y - 12, x, y + 13)


class Viewer:
    def __init__(self, root, images, layers_dir, test=False):
        self.root, self.images, self.layers_dir, self.test = root, images, layers_dir, test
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
        self.status = ttk.Label(bar)
        self.status.pack(side="right")

        root.rowconfigure(1, weight=1)
        self.panes = [Pane(self, column, ticked) for column, ticked in enumerate(DEFAULT_LAYERS)]
        for column in range(2):
            root.columnconfigure(column, weight=1, uniform="panes")
        root.bind("<Key-f>", lambda e: self.fit())
        root.bind("<Left>", lambda e: self.key_step(e, -1))
        root.bind("<Right>", lambda e: self.key_step(e, 1))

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
        self.redraw()
        self.layers_changed()

    def step(self, d):
        self.open((self.index + d) % len(self.images))

    def key_step(self, event, d):
        if not isinstance(event.widget, (ttk.Scale, ttk.Combobox)):     # they use the arrows
            self.step(d)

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
        self.status.config(text=f"zoom {self.zoom:.0%}" if self.ready() else "no photo layer")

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


def oriented_images(paths, external_dir):
    """Images with an orientation file, whether their layers are generated or not."""
    images = [p for p in list_images(paths)
              if not os.path.basename(p).startswith(MICMAC_SIDE_FILES)
              and os.path.exists(os.path.join(external_dir, f"Orientation-{os.path.basename(p)}.xml"))]
    if not images:
        raise SystemExit(f"no image in {paths} has an orientation file in {external_dir}")
    return images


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
        viewer = Viewer(root, [IMAGE], TEST_LAYERS_DIR, test=True)
    else:
        viewer = Viewer(root, oriented_images([T1_INPUT_DIR], T1_EXTERNAL), args.layers_dir)
    root.update()                               # lay out the window before the first draw
    viewer.open(0)
    root.mainloop()


if __name__ == "__main__":
    main()
