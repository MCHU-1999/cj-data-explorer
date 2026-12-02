#!/usr/bin/env python3
"""
One BuildingPart at a time, rendered on demand from the camera of one oriented image (MicMac),
cropped to a square around the part and zoomed on it. Unlike viewer.py nothing is
pre-rendered: the part is rendered alone (x-ray: neighbours never hide it) at the full
resolution of the image. Two synchronised views, each with its own overlays.

  overlays   footprint (yellow, x-ray)   walls + roof + edges (cyan, red, white)
  drag       pan                         f / double-click     fit the part
  wheel      zoom at the cursor          left / right         previous / next image
  n / p      next / previous part (also PageDown / PageUp); type an ID + Enter to jump
  s          screenshot of the right view, as shown -> ~/Pictures/bd-viewer-seq-screenshots/
The cross marks where the cursor of the other view is.

The image list marks the images holding the current part, from footprint.csv (footprint.py):
  ●  all of its ground surface is in the image   ◐ part of it   ○ none
This is on a flat ground plane, so a tall building at the very edge of an image may differ.

Changing image keeps the part. Parts are in CityJSON file order, the same in every image.
"""
import argparse
import csv
import os
import re
import time
import tkinter as tk
from collections import OrderedDict
from tkinter import ttk

import numpy as np
from PIL import Image, ImageTk

from camera import (CITYJSON, EXTERNAL_XML, FOOTPRINT_CSV, IMAGE, INTERNAL_XML, T1_EXTERNAL,
                    T1_INPUT_DIR, T1_INTERNAL, T1_OUTPUT_DIR, load_camera, oriented_images)
from cj_measure import load_cityjson
from part_render import LOD, Rendered, render_part

BACKGROUND = 40                                 # grey outside the image
MAX_ZOOM = 16                                   # screen pixels per image pixel
WHEEL_STEP = 1.25
CACHE_RENDERS = 8
SURFACE_OPACITY = 0.45                          # walls and roof, relative to the edges
OVERLAYS = (("model", "walls + roof + edges"), ("footprint", "footprint"))
DEFAULT_OVERLAYS = ({"footprint"}, {"model"})  # ticked at start: left, right
DEFAULT_OPACITY = {"footprint": 100, "model": 100}    # %
IN, PARTLY, OUT, UNKNOWN = "●", "◐", "○", "?"   # image list markers
T1_FOOTPRINT_CSV = f"{T1_OUTPUT_DIR}/footprint.csv"
SCREENSHOT_DIR = os.path.expanduser("~/Pictures/bd-viewer-seq-screenshots")
NOTE_MS = 4000                                  # how long the "saved" note stays


# --------------------------------------------------------------------------
# Which images hold a part (image footprints on the ground)
# --------------------------------------------------------------------------

def read_footprints(path):
    """footprint.csv written by footprint.py -> {image name: corners (4, 2)}; {} if missing."""
    if not os.path.exists(path):
        print(f"no {path}: the image list shows no markers (run footprint.py to write it)")
        return {}
    out = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            xy = np.array(re.findall(r"-?\d+(?:\.\d+)?", row["wkt"]), float).reshape(-1, 2)
            out[row["image"]] = xy[:-1]         # the ring is closed: drop the repeated corner
    return out


def inside(corners, xy):
    """Points xy (n, 2) inside the convex polygon `corners` (m, 2), either winding -> (n,) bool."""
    a, b = corners, np.roll(corners, -1, axis=0)
    cross = ((b[:, 0] - a[:, 0]) * (xy[:, 1:2] - a[:, 1])
             - (b[:, 1] - a[:, 1]) * (xy[:, 0:1] - a[:, 0]))
    return np.all(cross >= 0, axis=1) | np.all(cross <= 0, axis=1)


def coverage(part, footprints, names):
    """Marker per image name: how much of the part's ground surface (else all of it) is in it."""
    surfs = part.surfaces(LOD, "GroundSurface") or part.surfaces(LOD)
    if not surfs:
        return {name: UNKNOWN for name in names}
    xy = np.vstack([ring[:, :2] for s in surfs for ring in s.rings])
    marks = {}
    for name in names:
        if name not in footprints:
            marks[name] = UNKNOWN
            continue
        hit = inside(footprints[name], xy)
        marks[name] = IN if hit.all() else PARTLY if hit.any() else OUT
    return marks


# --------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------

class Pane:
    """One view: canvas, and a checkbox + opacity slider per overlay."""

    def __init__(self, app, column, ticked):
        self.app = app
        grey = f"#{BACKGROUND:02x}{BACKGROUND:02x}{BACKGROUND:02x}"
        self.canvas = c = tk.Canvas(app.root, bg=grey, highlightthickness=0, cursor="crosshair",
                                    width=700, height=700)
        c.grid(row=1, column=column, sticky="nsew", padx=2)
        self.image = self.photo = None          # composed render; keeps the Tk image alive
        self.view = None                        # what the canvas shows (PIL), for screenshots
        self.item = c.create_image(0, 0, anchor="nw")
        self.message = c.create_text(0, 0, fill="#c8c8c8", justify="center",
                                     font=("TkDefaultFont", 14), state="hidden")
        self.cross = [c.create_line(0, 0, 0, 0, fill="#00ff00", state="hidden") for _ in range(2)]

        controls = ttk.Frame(app.root, padding=6)
        controls.grid(row=2, column=column, sticky="ew")
        controls.columnconfigure(1, weight=1)
        self.shown, self.opacity = {}, {}
        for row, (name, text) in enumerate(OVERLAYS):
            self.shown[name] = tk.BooleanVar(value=name in ticked)
            self.opacity[name] = var = tk.DoubleVar(value=DEFAULT_OPACITY[name])
            ttk.Checkbutton(controls, text=text, variable=self.shown[name],
                            command=self.compose).grid(row=row, column=0, sticky="w")
            ttk.Scale(controls, from_=0, to=100, variable=var,
                      command=lambda _: self.compose()).grid(row=row, column=1, sticky="ew", padx=6)
            label = ttk.Label(controls, width=5, anchor="e", text=f"{DEFAULT_OPACITY[name]}%")
            label.grid(row=row, column=2)
            var.trace_add("write", lambda *_, v=var, label=label: label.config(text=f"{v.get():.0f}%"))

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

    def compose(self):
        """Photo with the ticked overlays blended over it, at render size."""
        r = self.app.result
        if not isinstance(r, Rendered):
            self.image = None
            self.app.redraw()
            return
        opacity = {name: self.opacity[name].get() / 100 if self.shown[name].get() else 0
                   for name, _ in OVERLAYS}
        out = r.photo.copy()
        for layer, alpha in (("surfaces", opacity["model"] * SURFACE_OPACITY),
                             ("footprint", opacity["footprint"]), ("edges", opacity["model"])):
            if alpha == 0 or layer not in r.layers:
                continue
            pixels = r.layers[layer]            # premultiplied alpha
            out *= 1 - pixels[..., 3:] * (alpha / 255)
            out += pixels[..., :3] * alpha
        self.image = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
        self.app.redraw()

    def draw(self, centre, zoom):
        c = self.canvas
        w, h = self.size
        if self.image is None:
            c.itemconfig(self.item, image="")
            self.photo = self.view = None
            c.coords(self.message, w / 2, h / 2)
            c.itemconfig(self.message, state="normal", text=self.app.result or "")
            return
        c.itemconfig(self.message, state="hidden")
        left, top = centre[0] - w / 2 / zoom, centre[1] - h / 2 / zoom
        resample = Image.Resampling.NEAREST if zoom >= 1 else Image.Resampling.BILINEAR
        self.view = self.image.transform((w, h), Image.Transform.AFFINE,
                                         (1 / zoom, 0, left, 0, 1 / zoom, top),
                                         resample=resample, fillcolor=(BACKGROUND,) * 3)
        self.photo = ImageTk.PhotoImage(self.view)
        c.itemconfig(self.item, image=self.photo)

    def show_cross(self, xy):
        for line in self.cross:
            self.canvas.itemconfig(line, state="hidden" if xy is None else "normal")
        if xy is not None:
            x, y = xy
            self.canvas.coords(self.cross[0], x - 12, y, x + 13, y)
            self.canvas.coords(self.cross[1], x, y - 12, x, y + 13)


class PartViewer:
    def __init__(self, root, tile, images, camera_of, footprints, start=0):
        self.root, self.tile, self.images, self.camera_of = root, tile, images, camera_of
        self.footprints = footprints
        self.names = [os.path.basename(p) for p in images]
        self.origin = tile.local_origin()
        self.parts = [oid for oid, o in tile.objects.items() if o.type == "BuildingPart"]
        self.part, self.index = start, 0
        self.cams, self.cache, self.marks = {}, OrderedDict(), {}
        self.result = None
        self.centre, self.zoom = None, None     # shared by both views, in render pixels;
        self.drag_from = self.pending = None    # zoom None: fit at next draw
        root.title("BuildingPart viewer")
        root.rowconfigure(1, weight=1)

        # images
        bar = ttk.Frame(root, padding=6)
        bar.grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Button(bar, text="<", width=3, command=lambda: self.step_image(-1)).pack(side="left")
        self.combo = ttk.Combobox(bar, values=self.names, state="readonly", width=36)
        self.combo.pack(side="left", padx=4)
        self.combo.bind("<<ComboboxSelected>>", lambda e: self.open_image(self.combo.current()))
        ttk.Button(bar, text=">", width=3, command=lambda: self.step_image(1)).pack(side="left")
        self.found = ttk.Label(bar)
        self.found.pack(side="left", padx=8)
        ttk.Button(bar, text="Fit", command=self.fit).pack(side="left", padx=4)
        ttk.Button(bar, text="Screenshot", command=self.screenshot).pack(side="left", padx=4)
        self.note = ttk.Label(bar, foreground="#808080")
        self.note.pack(side="left", padx=4)
        self.note_timer = None
        self.status = ttk.Label(bar)
        self.status.pack(side="right")

        # the views
        self.panes = [Pane(self, column, ticked) for column, ticked in enumerate(DEFAULT_OVERLAYS)]
        for column in range(2):
            root.columnconfigure(column, weight=1, uniform="panes")

        # buildings
        parts = ttk.Frame(root, padding=(6, 0, 6, 6))
        parts.grid(row=3, column=0, columnspan=2)
        ttk.Label(parts, text="BuildingPart").pack(side="left", padx=(0, 6))
        ttk.Button(parts, text="◀ prev", command=lambda: self.step_part(-1)).pack(side="left")
        self.part_var = tk.StringVar()
        self.entry = ttk.Entry(parts, textvariable=self.part_var, width=32, justify="center",
                               font=("TkFixedFont", 11))
        self.entry.pack(side="left", padx=4)
        self.entry.bind("<Return>", lambda e: self.jump())
        self.entry.bind("<Escape>", lambda e: (self.show_part_id(), self.root.focus_set()))
        ttk.Button(parts, text="next ▶", command=lambda: self.step_part(1)).pack(side="left")
        self.count = ttk.Label(parts, width=12, anchor="e")
        self.count.pack(side="left", padx=(6, 0))

        for keys, action in ((("<Key-n>", "<Next>"), lambda: self.step_part(1)),
                             (("<Key-p>", "<Prior>"), lambda: self.step_part(-1)),
                             (("<Left>",), lambda: self.step_image(-1)),
                             (("<Right>",), lambda: self.step_image(1)),
                             (("<Key-f>",), self.fit),
                             (("<Key-s>",), self.screenshot)):
            for key in keys:
                root.bind(key, lambda e, action=action: self.key(e, action))

    # -- image and part -----------------------------------------------------

    def key(self, event, action):
        if not isinstance(event.widget, (ttk.Entry, ttk.Scale, ttk.Combobox)):   # they use keys
            action()

    def camera(self):
        path = self.images[self.index]
        if path not in self.cams:
            self.cams[path] = self.camera_of(path)
        return self.cams[path]

    def open_image(self, index):
        self.index = index
        self.combo.current(index)
        self.combo.selection_clear()
        self.root.focus_set()                   # arrow keys change image, not the dropdown
        self.show()

    def step_image(self, d):
        self.open_image((self.index + d) % len(self.images))

    def step_part(self, d):
        self.part = (self.part + d) % len(self.parts)
        self.show()

    def jump(self):
        pid = self.part_var.get().strip()
        if pid not in self.tile.objects or pid not in self.parts:
            self.root.bell()
            self.status.config(text=f"no BuildingPart {pid!r}")
            return
        self.part = self.parts.index(pid)
        self.root.focus_set()
        self.show()

    def show_part_id(self):
        self.part_var.set(self.parts[self.part])
        self.count.config(text=f"{self.part + 1} / {len(self.parts)}")

    def mark_images(self):
        """Marker in front of each image name: does it hold the current part?"""
        pid = self.parts[self.part]
        if pid not in self.marks:
            self.marks = {pid: coverage(self.tile.objects[pid], self.footprints, self.names)}
        marks = self.marks[pid]
        self.combo.config(values=[f"{marks[n]}  {n}" for n in self.names])
        self.combo.current(self.index)          # refresh the shown entry too
        self.combo.selection_clear()
        n_in = sum(m == IN for m in marks.values())
        n_partly = sum(m == PARTLY for m in marks.values())
        text = f"in {n_in}/{len(self.names)} images"
        if n_partly:
            text += f", partly in {n_partly}"
        self.found.config(text=text if self.footprints else "")

    def show(self):
        """Render (or take from the cache) the current part in the current image, fitted."""
        self.show_part_id()
        self.mark_images()
        cam, pid = self.camera(), self.parts[self.part]
        key = cam.name, pid
        if key not in self.cache:
            self.status.config(text="rendering…")
            self.root.update_idletasks()
            self.cache[key] = render_part(self.tile, self.origin, cam, pid)
            if len(self.cache) > CACHE_RENDERS:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        self.result = self.cache[key]
        self.zoom = None
        for pane in self.panes:
            pane.compose()

    def screenshot(self):
        """Save the right view as shown: <part>_<image>_<time>.png in SCREENSHOT_DIR."""
        view = self.panes[1].view
        if view is None:
            self.root.bell()
            self.show_note("nothing to save")
            return
        os.makedirs(SCREENSHOT_DIR, exist_ok=True)
        name = f"{self.parts[self.part]}_{time.strftime('%Y%m%d-%H%M%S')}.png"
        view.save(os.path.join(SCREENSHOT_DIR, name))
        self.show_note(f"saved {name}")

    def show_note(self, text):
        """A short grey note in the top bar that clears itself."""
        if self.note_timer is not None:
            self.root.after_cancel(self.note_timer)
        self.note.config(text=text)
        self.note_timer = self.root.after(NOTE_MS, lambda: self.note.config(text=""))

    # -- shared view --------------------------------------------------------

    def image(self):
        """The composed render of any pane (both have the same size), None if no render."""
        return self.panes[0].image

    def fit_zoom(self):
        image = self.image()
        return min(min(p.size[0] / image.width, p.size[1] / image.height) for p in self.panes)

    def redraw(self):
        """Draw both views once, when Tk has handled all waiting events."""
        if self.pending is None:
            self.pending = self.root.after_idle(self.draw)

    def draw(self):
        self.pending = None
        if min(min(pane.size) for pane in self.panes) < 2:      # window not laid out yet
            return
        image = self.image()
        if image is not None and self.zoom is None:
            self.zoom = self.fit_zoom()
            self.centre = image.width / 2, image.height / 2
        for pane in self.panes:
            pane.draw(self.centre, self.zoom)
        r = self.result
        if image is None:
            self.status.config(text="")
            return
        text = f"zoom {self.zoom * r.scale:.0%} · rendered in {r.seconds:.2f} s"
        if r.partial:
            text = "partly outside the image · " + text
        self.status.config(text=text)

    def fit(self):
        self.zoom = None
        self.redraw()

    def drag_start(self, event):
        self.drag_from = event.x, event.y

    def drag(self, event):
        if self.drag_from is None or self.image() is None or self.zoom is None:
            return
        dx, dy = event.x - self.drag_from[0], event.y - self.drag_from[1]
        self.drag_from = event.x, event.y
        self.centre = self.centre[0] - dx / self.zoom, self.centre[1] - dy / self.zoom
        self.redraw()

    def wheel(self, pane, event, closer):
        if self.image() is None or self.zoom is None:
            return
        ox, oy = event.x - pane.size[0] / 2, event.y - pane.size[1] / 2   # cursor, from the middle
        x, y = self.centre[0] + ox / self.zoom, self.centre[1] + oy / self.zoom   # under it
        fit = self.fit_zoom()
        zoom = self.zoom * (WHEEL_STEP if closer else 1 / WHEEL_STEP)
        self.zoom = min(max(zoom, fit / 4), max(MAX_ZOOM / self.result.scale, fit))
        self.centre = x - ox / self.zoom, y - oy / self.zoom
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
        "-f", "--footprints",
        help=f"image footprints written by footprint.py (default: {T1_FOOTPRINT_CSV})",
        default=T1_FOOTPRINT_CSV
    )
    parser.add_argument("-p", "--part", help="BuildingPart to start with (default: the first)")
    parser.add_argument(
        "--test", action="store_true",
        help=f"open the single-image test case ({IMAGE}; ignores the image arguments)"
    )
    args = parser.parse_args()

    if args.test:
        images, footprints_csv = [IMAGE], FOOTPRINT_CSV

        def camera_of(path):
            return load_camera(INTERNAL_XML, EXTERNAL_XML, image=path, name=os.path.basename(path))
    else:
        images, footprints_csv = oriented_images(args.images, args.external_dir), args.footprints

        def camera_of(path):
            name = os.path.basename(path)
            return load_camera(args.internal, os.path.join(args.external_dir, f"Orientation-{name}.xml"),
                               image=path, name=name)

    print(f"loading {CITYJSON}", flush=True)
    tile = load_cityjson(CITYJSON)
    parts = [oid for oid, o in tile.objects.items() if o.type == "BuildingPart"]
    if not parts:
        raise SystemExit(f"no BuildingPart in {CITYJSON}")
    if args.part is not None and args.part not in parts:
        raise SystemExit(f"no BuildingPart {args.part!r} in {CITYJSON}")
    start = parts.index(args.part) if args.part else 0

    root = tk.Tk()
    viewer = PartViewer(root, tile, images, camera_of, read_footprints(footprints_csv), start)
    root.update()                               # lay out the window before the first draw
    viewer.open_image(0)
    root.mainloop()


if __name__ == "__main__":
    main()
