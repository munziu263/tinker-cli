"""A black-and-white plan of the garden to print and draw on.

    plan_sheet.py <garden.json> <viewer/model dir> <out.pdf> [--pages now,blank,grid] [--paper a4|a3] [--scale 200]

The viewer shows the garden as it is, in colour and in full. To think about what it could
be, a sheet of paper is better: the things that will not move drawn plainly and to scale,
and the rest left white. This draws that sheet from the model, looking straight down, the
site grid square to the page (its north up, east to the right, the house square with the
paper); a compass rose says where true north is, and where the sun stands at midday.

  now     the garden as it is, simplified: buildings, walls, hedges and fences, the trees
          and larger shrubs as outlines, paving, gravel and beds. No pots, furniture,
          bags or anything else that is carried about.
  blank   what is fixed and nothing more: buildings, boundaries, trees, the drive and the
          patio in outline. The rest is white paper.
  grid    the blank sheet with a dot every metre and a cross every five, for drawing to
          scale.

One page each, in the order given. On A4 the scale is 1:200 (1 cm on paper is 2 m on the
ground), on A3 1:150, unless --scale says otherwise; either holds only if the sheet is
printed at 100%, "actual size", and the scale bar is there to check that with a ruler.
Lines are thin and black, not grey, so that an office printer does not break them up;
only the fills are grey.

Shapes that the model states outright (buildings, walls, hedges, paths, beds) are drawn
from garden.json. Shapes it only implies (how far a tree spreads, the edge of the patio,
the trees next door) are measured off the built model, the copy the viewer shows, so
that the sheet and the viewer cannot disagree: run build.py first. What is named on the
sheet is named where the model has it; the few names of places that are not features
(the lawns) are in PLACES below and belong to this garden.
"""
import json
import math
import os
import sys

import cv2
import numpy as np
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "survey"))

MM = 72 / 25.4
PAPER = {"a4": (210.0, 297.0, 200), "a3": (297.0, 420.0, 150)}
TREES = ("broadleaf", "small_tree", "conifer", "hazel", "willow_pollard", "multistem_shrub")
YOUNG = ("sapling",)

# Names of places that are not features of the model, and where to write them (site grid: X south, Y east).
# Everything else that is named on the sheet is named where the model says it is: see `names`.
PLACES = [
    ("LAWN", 6.6, -9.6, {}),
    ("EAST LAWN", 2.6, 5.6, {}),
    ("FRONT GARDEN", -12.65, -3.3, {}),
    ("playing field", -12.5, -21.9, dict(size=5.5, grey=0.5, italic=True, turn=90, track=0.0)),
]
SPECIES = ("apple", "pear", "plum", "cherry", "willow", "hazel", "conifer", "oak", "ash", "birch", "beech", "holly", "yew", "walnut", "eucalyptus")
TITLE = {"now": ("The garden as it is", "Simplified: what is built, the boundaries, the trees and larger shrubs, paths and beds."),
         "blank": ("The garden, cleared", "Only what is fixed: buildings, boundaries, trees, the drive and the patio. The rest is yours."),
         "grid": ("The garden, cleared, on a grid", "A dot every metre and a cross every five metres, for drawing to scale.")}


# ----------------------------------------------------------------------------- shapes


def offset_band(path, half):
    """The outline of a strip of half-width `half` along a polyline (square ends, mitred corners)."""
    P = np.asarray(path, float)
    d = np.diff(P, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    N = np.vstack([n[:1], n[:-1] + n[1:], n[-1:]])
    k = np.linalg.norm(N, axis=1, keepdims=True)
    N /= k
    stretch = np.ones(len(P))
    stretch[1:-1] = 1.0 / np.clip((N[1:-1] * n[:-1]).sum(1), 0.5, 1.0)
    L = P + N * (half * stretch)[:, None]
    R = P - N * (half * stretch)[:, None]
    return np.vstack([L, R[::-1]])


def ellipse(c, r, rot=0.0, n=40):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    a = math.radians(rot)
    u, v = r[0] * np.cos(t), r[1] * np.sin(t)
    return np.stack([c[0] + u * math.cos(a) - v * math.sin(a), c[1] + u * math.sin(a) + v * math.cos(a)], 1)


def zone_outline(z):
    shape = z.get("shape", "ellipse")
    if shape == "poly":
        return np.asarray(z["pts"], float)
    if shape == "band":
        return offset_band(z["path"], float(z["w"]))
    if shape == "rect":
        x0, y0, x1, y1 = z["box"]
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    return ellipse(z["c"], z["r"], z.get("rot", 0.0))


def area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def resample(poly, step, least=6):
    """Points spaced evenly round a closed outline."""
    P = np.vstack([poly, poly[:1]])
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(least, int(round(s[-1] / step)))
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], 1)


def placed(f, q):
    """A point in a feature's own frame -> the site grid (as build.py places it)."""
    at, a = f.get("at") or [0.0, 0.0], math.radians(f.get("rot") or 0.0)
    c, s = math.cos(a), math.sin(a)
    return np.array([at[0] + c * q[0] - s * q[1], at[1] + s * q[0] + c * q[1]])


def footprint(f):
    """Where a building's walls meet the ground, as the model's own dimensions give it: a list of outlines whose
    union is the building. None for a kind of building this does not know (it is then traced off the built model)."""
    p = f["params"]
    box = lambda xn, xs, yw, ye: [(xn, yw), (xn, ye), (xs, ye), (xs, yw)]
    if f["type"] == "cottage":
        parts = [box(*p["main"])]
        oxn, oxs, oyw, oye = p["outshot"]
        kink = p.get("outshot_east_kink")
        parts.append([(oxn, oyw), (oxn, kink["y_north"]), (kink["x"], oye), (oxs, oye), (oxs, oyw)] if kink else box(oxn, oxs, oyw, oye))
        if p.get("leanto"):
            parts.append(box(*p["leanto"]["box"]))
        parts += [box(*ch["base"]["box"]) for ch in p.get("chimneys", ()) if ch.get("base")]      # a chimney breast standing outside the wall
    elif f["type"] == "outbuilding":
        br, bl = p.get("back") or ((p["width"], p["depth"]), (0.0, p["depth"]))
        parts = [[(0.0, 0.0), (p["width"], 0.0), tuple(br), tuple(bl)]]
    elif f["type"] == "timber_shed":
        hw, hd = p.get("width", 2.6) / 2, p.get("depth", 3.4) / 2
        parts = [[(-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd)]]
    else:
        return None
    return [np.array([placed(f, q) for q in part]) for part in parts]


def doors_of(f):
    """Where each outside door of a building is, and which way is out: [(point, unit vector)]."""
    p, out = f["params"], []

    def along(a, b, lo, hi):                                    # outside is on the right of a -> b
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = (b - a) / np.linalg.norm(b - a)
        return a + d * (lo + hi) / 2, np.array([d[1], -d[0]])

    if f["type"] == "cottage":
        xn, xs, yw, ye = p["main"]
        faces = {"south": ((xs, yw), (xs, ye)), "north": ((xn, ye), (xn, yw)), "east": ((xs, ye), (xn, ye)), "west": ((xn, yw), (xs, yw))}
        if p.get("leanto"):
            lxn, lxs, lyw, lye = p["leanto"]["box"]
            faces.update({"leanto_south": ((lxs, lyw), (lxs, lye)), "leanto_west": ((lxn, lyw), (lxs, lyw))})
        oxn, oxs, oyw, oye = p["outshot"]
        faces["outshot_south"] = ((oxs, oyw), (oxs, oye))
        for o in p.get("openings", ()):
            if o.get("kind") == "door" and o["face"] in faces:
                q, n = along(*faces[o["face"]], *o["at"])
                out.append((placed(f, q), placed(f, q + n) - placed(f, q)))
    elif f["type"] == "outbuilding":
        br, bl = p.get("back") or ((p["width"], p["depth"]), (0.0, p["depth"]))
        corners = [(0.0, 0.0), (p["width"], 0.0), tuple(br), tuple(bl)]
        for o in p.get("openings", ()):
            if o.get("kind") == "door":
                k = ("front", "right", "back", "left").index(o["face"])
                q, n = along(corners[k], corners[(k + 1) % 4], *o["at"])
                out.append((placed(f, q), placed(f, q + n) - placed(f, q)))
    elif f["type"] == "timber_shed":
        hw, hd = p.get("width", 2.6) / 2, p.get("depth", 3.4) / 2
        kind = p.get("door", "side")
        if kind == "side":
            sgn = 1 if p.get("door_side", "+x") == "+x" else -1
            q, n = np.array([sgn * hw, -hd + p.get("door_at", 0.45) + 0.4]), np.array([sgn, 0.0])
            out.append((placed(f, q), placed(f, q + n) - placed(f, q)))
        elif kind == "gable":
            q, n = np.array([0.0, -hd]), np.array([0.0, -1.0])
            out.append((placed(f, q), placed(f, q + n) - placed(f, q)))
    return out


# ----------------------------------------------------------------------------- shapes measured off the built model


class Raster:
    """The plan as a bitmap, north up, for turning the model's triangles into outlines."""

    def __init__(self, x0, x1, y0, y1, res=0.02):
        self.x0, self.y0, self.res = x0, y0, res
        self.shape = (int(math.ceil((x1 - x0) / res)), int(math.ceil((y1 - y0) / res)))

    def mask(self, tri, z0=None, z1=None):
        m = np.zeros(self.shape, np.uint8)
        if z0 is not None:
            tri = tri[(tri[:, :, 2].max(1) >= z0) & (tri[:, :, 2].min(1) <= z1)]
        if not len(tri):
            return m
        px = np.stack([(tri[:, :, 1] - self.y0) / self.res, (tri[:, :, 0] - self.x0) / self.res], 2)
        px = np.round(px).astype(np.int32)
        for k in range(0, len(px), 20000):
            cv2.fillPoly(m, list(px[k:k + 20000]), 255)
            cv2.polylines(m, list(px[k:k + 20000]), True, 255, 1)       # a wall seen from above is a line with no area
        return m

    def outlines(self, m, close=0.0, eps=0.03, least=0.05):
        """Outer outlines of what is set in a mask, as polygons in the site grid, biggest first."""
        if close > 0:
            r = max(1, int(round(close / self.res)))
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
        found, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        out = []
        for c in found:
            if cv2.contourArea(c) * self.res ** 2 < least:
                continue
            c = cv2.approxPolyDP(c, eps / self.res, True).reshape(-1, 2).astype(float)
            if len(c) >= 3:
                out.append(np.stack([self.x0 + (c[:, 1] + 0.5) * self.res, self.y0 + (c[:, 0] + 0.5) * self.res], 1))
        return sorted(out, key=lambda p: -abs(area(p)))


def merged(parts, res=0.005, gap=0.04):
    """The outline of several overlapping or touching outlines taken together (to half a centimetre). Parts that
    stand within `gap` of each other are joined: a lean-to is built against a wall, whatever the two sets of
    dimensions say to the centimetre."""
    if len(parts) == 1:
        return [np.asarray(parts[0], float)]
    lo = np.min([np.min(q, axis=0) for q in parts], axis=0) - 0.2
    hi = np.max([np.max(q, axis=0) for q in parts], axis=0) + 0.2
    m = np.zeros((int((hi[0] - lo[0]) / res) + 1, int((hi[1] - lo[1]) / res) + 1), np.uint8)
    for q in parts:
        px = np.round((np.asarray(q, float) - lo) / res).astype(np.int32)[:, ::-1]
        cv2.fillPoly(m, [px], 255)
    k = 2 * int(round(gap / res)) + 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))       # a square brush keeps square corners square
    found, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in found:
        c = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2).astype(float)
        if len(c) >= 3:
            out.append(lo + c[:, ::-1] * res)
    return out


def crown(tri):
    """Middle and reach of a tree's or shrub's spread, seen from above."""
    V = tri.reshape(-1, 3)
    top = V[V[:, 2] > max(1.2, 0.3 * V[:, 2].max())] if V[:, 2].max() > 2.0 else V
    c = top[:, :2].mean(0)
    return c, float(np.percentile(np.linalg.norm(top[:, :2] - c, axis=1), 90))


# ----------------------------------------------------------------------------- the page


class Sheet:
    """A page measured in millimetres from its top left corner, and the plan drawn on it in metres."""

    def __init__(self, c, width, height, scale, frame, origin):
        self.c, self.W, self.H, self.k = c, width, height, 1000.0 / scale
        self.frame, self.origin = frame, origin              # frame: left, top, right, bottom (mm); origin: site X, Y at its top left

    def pt(self, x_mm, y_mm):
        return x_mm * MM, (self.H - y_mm) * MM

    def site(self, q):
        """Site grid (X south, Y east) -> page mm: north is up the page, east to the right."""
        return self.frame[0] + (q[1] - self.origin[1]) * self.k, self.frame[1] + (q[0] - self.origin[0]) * self.k

    def sp(self, q):
        return self.pt(*self.site(q))

    def style(self, width=0.25, grey=0.0, dash=None, fill=None, cap=1, join=1):
        c = self.c
        c.setLineWidth(width * MM)
        c.setStrokeGray(grey)
        c.setLineCap(cap)
        c.setLineJoin(join)
        c.setDash([d * MM for d in dash] if dash else [])
        if fill is not None:
            c.setFillGray(fill)

    def poly(self, pts, close=True, on_site=True, **st):
        self.style(**st)
        f = self.sp if on_site else (lambda q: self.pt(*q))
        p = self.c.beginPath()
        p.moveTo(*f(pts[0]))
        for q in pts[1:]:
            p.lineTo(*f(q))
        if close:
            p.close()
        self.c.drawPath(p, stroke=1 if st.get("width", 0.25) > 0 else 0, fill=1 if st.get("fill") is not None else 0)

    def cloud(self, poly, bump=0.9, bulge=0.32, least=7, **st):
        """An outline drawn as a run of small outward bumps: the plan symbol for foliage."""
        P = resample(poly, bump, least)
        sign = 1.0 if area(P) > 0 else -1.0
        self.style(**st)
        p = self.c.beginPath()
        p.moveTo(*self.sp(P[0]))
        for a, b in zip(P, np.roll(P, -1, axis=0)):
            d = b - a
            ctrl = (a + b) / 2 + sign * np.array([d[1], -d[0]]) * bulge * 2
            p.curveTo(*self.sp(a + (ctrl - a) * 2 / 3), *self.sp(b + (ctrl - b) * 2 / 3), *self.sp(b))
        p.close()
        self.c.drawPath(p, stroke=1, fill=1 if st.get("fill") is not None else 0)

    def disc(self, q, r_mm, **st):
        self.style(**st)
        x, y = self.sp(q)
        self.c.circle(x, y, r_mm * MM, stroke=1 if st.get("width", 0.25) > 0 else 0, fill=1 if st.get("fill") is not None else 0)

    def clip(self, pts, on_site=True):
        f = self.sp if on_site else (lambda q: self.pt(*q))
        p = self.c.beginPath()
        p.moveTo(*f(pts[0]))
        for q in pts[1:]:
            p.lineTo(*f(q))
        p.close()
        self.c.clipPath(p, stroke=0, fill=0)

    def dots(self, pts, r_mm, grey):
        """Many small dots: each a line of no length with a round end."""
        self.style(width=2 * r_mm, grey=grey, cap=1)
        p = self.c.beginPath()
        for q in pts:
            x, y = self.sp(q)
            p.moveTo(x, y)
            p.lineTo(x + 0.01, y)
        self.c.drawPath(p, stroke=1, fill=0)

    def stipple(self, poly, grey=0.5, every=0.42, r_mm=0.1, seed=1):
        """A scatter of dots inside an outline: gravel."""
        rng = np.random.default_rng(seed)
        lo, hi = poly.min(0), poly.max(0)
        gx, gy = np.meshgrid(np.arange(lo[0], hi[0], every), np.arange(lo[1], hi[1], every), indexing="ij")
        pts = np.stack([gx.ravel(), gy.ravel()], 1) + rng.uniform(-0.42, 0.42, (gx.size, 2)) * every
        self.c.saveState()
        self.clip(poly)
        self.dots(pts, r_mm, grey)
        self.c.restoreState()

    def text(self, x_mm, y_mm, s, size=6, grey=0.0, bold=False, italic=False, align="c", turn=0.0, track=0.0, halo=True):
        font = "Helvetica" + ("-BoldOblique" if bold and italic else "-Bold" if bold else "-Oblique" if italic else "")
        w = stringWidth(s, font, size) + track * (len(s) - 1)
        c = self.c
        c.saveState()
        c.translate(*self.pt(x_mm, y_mm))
        c.rotate(turn)
        x0 = {"c": -w / 2, "l": 0.0, "r": -w}[align]
        for pass_ in ((1, 0) if halo else (0,)):
            c.saveState()                                       # the outline mode must not leak into the next piece of text
            t = c.beginText()
            t.setFont(font, size)
            t.setCharSpace(track)
            t.setTextOrigin(x0, -size * 0.36)
            if pass_:                                           # a white edge round the letters, so that a line behind does not run through them
                t.setTextRenderMode(1)
                c.setStrokeGray(1.0)
                c.setLineWidth(1.8)
                c.setLineJoin(1)
                c.setDash([])
            else:
                c.setFillGray(grey)
            t.textOut(s)
            c.drawText(t)
            c.restoreState()
        c.restoreState()

    def name(self, s, X, Y, **kw):
        x, y = self.site((X, Y))
        lines = s.split("\n")
        step = kw.get("size", 6) * 1.3 / MM
        for k, line in enumerate(lines):
            self.text(x, y + (k - (len(lines) - 1) / 2) * step, line, **kw)


# ----------------------------------------------------------------------------- the drawing


def draw_plan(sh, G, M, R, kind):
    """Everything inside the frame."""
    c = sh.c
    feats = G["features"]
    full = kind == "now"
    L, T, Rt, B = sh.frame
    c.saveState()
    sh.clip([(L, T), (Rt, T), (Rt, B), (L, B)], on_site=False)

    # --- the ground: the lane, gravel, paving, beds
    zones = G["ground"]["zones"]
    for z in zones:
        if z["kind"] == "tarmac":
            sh.poly(zone_outline(z), width=0, fill=0.93)
    for z in zones:
        if z["kind"] == "tarmac":
            sh.poly(zone_outline(z), width=0.1, grey=0.0)
    gravel = sorted((zone_outline(z) for z in zones if z["kind"] == "gravel"), key=lambda p: -abs(area(p)))
    for k, p in enumerate(gravel):
        big = abs(area(p)) > 30.0                               # the drive, as against the paths
        if full:
            sh.stipple(p, grey=0.0, seed=k + 1)
        elif big:
            sh.poly(p, width=0.15, grey=0.0, dash=(0.01, 0.75))
    for z in zones:
        if z["kind"] == "paving" and full:
            sh.poly(zone_outline(z), width=0.12, grey=0.0, fill=1.0)
            if z.get("shape") == "band":
                P, w = np.asarray(z["path"], float), float(z["w"])
                seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
                run = np.concatenate([[0], np.cumsum(seg)])
                for d in np.arange(0.5, run[-1], 0.5):
                    k = min(int(np.searchsorted(run, d)) - 1, len(seg) - 1)
                    u = (P[k + 1] - P[k]) / seg[k]
                    q = P[k] + u * (d - run[k])
                    n = np.array([-u[1], u[0]]) * w
                    sh.poly([q - n, q + n], close=False, width=0.08, grey=0.0, cap=0)
    if full:
        for f in feats:
            if f["type"] == "border":
                sh.poly(np.asarray(f["params"]["outline"], float), width=0.13, grey=0.0, dash=(0.9, 0.6), cap=0)
    for f in feats:
        if f["type"] == "flag_patio" and f["id"] in M:
            for p in R.outlines(R.mask(M[f["id"]]["tri"]), close=0.3, eps=0.22, least=0.5):
                if full:                                        # flags: a square grid, cut off at the patio's edge
                    c.saveState()
                    sh.clip(p)
                    lo, hi = p.min(0), p.max(0)
                    sh.style(width=0.08, grey=0.0)
                    for x in np.arange(math.floor(lo[0] * 2) / 2, hi[0] + 0.5, 0.5):
                        c.line(*sh.sp((x, lo[1])), *sh.sp((x, hi[1])))
                    for y in np.arange(math.floor(lo[1] * 2) / 2, hi[1] + 0.5, 0.5):
                        c.line(*sh.sp((lo[0], y)), *sh.sp((hi[0], y)))
                    c.restoreState()
                    sh.poly(p, width=0.2, grey=0.0)
                else:
                    sh.poly(p, width=0.15, grey=0.0, dash=(0.01, 0.75))

    # --- a dot every metre
    if kind == "grid":
        X0, Y0 = sh.origin
        X1, Y1 = X0 + (B - T) / sh.k, Y0 + (Rt - L) / sh.k
        xs, ys = np.arange(math.ceil(X0), X1), np.arange(math.ceil(Y0), Y1)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        five = (gx % 5 == 0) & (gy % 5 == 0)
        sh.dots(np.stack([gx[~five], gy[~five]], 1), 0.1, 0.25)
        sh.style(width=0.12, grey=0.0)
        for x, y in zip(gx[five], gy[five]):
            (px, py), a = sh.sp((x, y)), 0.9 * MM
            c.line(px - a, py, px + a, py)
            c.line(px, py - a, px, py + a)

    # --- the neighbours: buildings and trees beyond the boundary, faintly
    blocks = []
    for f in feats:
        if f["layer"] == "context" and f["type"] == "massing":
            w, d = f["params"]["size"]
            blocks.append(np.array([placed(f, q) for q in ((-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2))]))
    for q in merged(blocks) if blocks else ():
        sh.poly(q, width=0.13, grey=0.0, fill=0.955, join=0)
    for f in feats:
        if f["layer"] == "context" and f["type"] in ("tree_belt", "shrub") and f["id"] in M:
            for p in R.outlines(R.mask(M[f["id"]]["tri"], 2.0, 99.0), close=1.2, eps=0.35, least=3.0):
                sh.cloud(p, bump=1.7, bulge=0.28, width=0.09, grey=0.0)

    # --- the boundary as the block plan has it
    for f in feats:
        if f["id"] == "plot_boundary":
            sh.poly(np.asarray(f["params"]["path"], float), close=True, width=0.14, grey=0.0, dash=(2.4, 0.7, 0.3, 0.7), cap=0)

    # --- hedges and shrubs
    for f in feats:
        if f["type"] == "hedge":
            band = offset_band(f["params"]["path"], f["params"].get("width", 0.9) / 2)
            sh.cloud(band, bump=0.75, bulge=0.3, width=0.17, grey=0.0, fill=0.94)
    if full:
        for f in feats:
            if f["layer"] == "planting" and f["type"] == "shrub" and f["id"] in M:
                mid, r = crown(M[f["id"]]["tri"])
                if r >= 0.45:
                    p = f["params"]
                    rx, ry = p.get("rx", 0.8), p.get("ry") or p.get("rx", 0.8)
                    sh.cloud(ellipse(placed(f, (0, 0)), (rx, ry), f.get("rot") or 0.0), bump=0.55, bulge=0.3, width=0.1, grey=0.0)

    # --- trees: how far each spreads, and where its trunk stands
    trunks = []
    for f in feats:
        if f["layer"] != "planting" or f["id"] not in M:
            continue
        if f["type"] in TREES:
            mid, r = crown(M[f["id"]]["tri"])
            n = max(9, int(round(2 * math.pi * r / 0.95)))
            t = np.linspace(0, 2 * np.pi, n, endpoint=False) + 0.3
            sh.cloud(np.stack([mid[0] + r * np.cos(t), mid[1] + r * np.sin(t)], 1), bump=0.95, bulge=0.26, least=n, width=0.17, grey=0.0)
            trunks.append((placed(f, (0, 0)), max(0.35, f["params"].get("trunk_r", 0.12) * sh.k)))
        elif f["type"] in YOUNG and full:
            sh.disc(placed(f, (0, 0)), 0.45 * sh.k, width=0.1, grey=0.0)
            trunks.append((placed(f, (0, 0)), 0.22))

    # --- walls, fences, the gate
    for f in feats:
        if f["layer"] not in ("boundaries", "context"):
            continue
        p = f["params"]
        if f["type"] == "brick_wall":
            sh.poly(p["path"], close=False, width=max(0.7, p.get("thickness", 0.225) * sh.k), grey=0.0, cap=0, join=0)
        elif f["type"] == "board_fence":
            P = np.asarray(p["path"], float)
            sh.poly(P, close=False, width=0.22, grey=0.0)
            seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
            s = np.concatenate([[0], np.cumsum(seg)])
            for d in np.arange(0.0, s[-1] + 1e-6, 1.8):         # posts
                q = np.array([np.interp(d, s, P[:, 0]), np.interp(d, s, P[:, 1])])
                sh.disc(q, 0.26, width=0, fill=0.0)
        elif f["type"] == "picket_gate":
            w = p.get("width", 0.95)
            a, b = placed(f, (0, 0)), placed(f, (0, w))
            if f["id"] in M:                                    # as built: the two posts
                V = M[f["id"]]["tri"].reshape(-1, 3)[:, :2]
                d = V - V.mean(0)
                ax = np.linalg.svd(d, full_matrices=False)[2][0]
                t = d @ ax
                a, b = V.mean(0) + ax * t.min(), V.mean(0) + ax * t.max()
            sh.poly([a, b], close=False, width=0.15, grey=0.0, dash=(0.5, 0.4), cap=0)
            for q in (a, b):
                sh.disc(q, 0.4, width=0, fill=0.0)
    for f in feats:
        if f["layer"] == "boundaries" and f["type"] == "fittings":     # a brick pier, a gate post of masonry
            for it in f["params"].get("items", ()):
                if "box" in it:
                    x0, x1, y0, y1 = it["box"]
                    sh.poly([placed(f, v) for v in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], width=0, fill=0.0)

    # --- buildings: where the walls meet the ground
    for f in feats:
        if f["layer"] != "buildings" or f["type"] == "fittings":
            continue
        house = f["type"] == "cottage"
        pen, tone = (0.5 if house else 0.38), (0.84 if house else 0.9)
        parts = footprint(f)
        if parts is None and f["id"] in M:                      # a kind not known here: the outline of the built thing, seen from above
            parts = R.outlines(R.mask(M[f["id"]]["tri"]), eps=0.05, least=0.4)
        for q in merged(parts) if parts else ():                # a house is several boxes: one outline round them all
            sh.poly(q, width=pen, grey=0.0, fill=tone, join=0)
        porch = f["params"].get("porch") if house else None
        if porch:
            xn, xs, yw, ye = f["params"]["main"]
            lo, hi = porch["at"]
            out = porch.get("out", 1.0)
            if porch["face"] == "north":
                q = [(xn, ye - lo), (xn - out, ye - lo), (xn - out, ye - hi), (xn, ye - hi)]
                sh.poly([placed(f, v) for v in q], close=False, width=0.2, grey=0.0, dash=(0.6, 0.45), cap=0)
        for q, n in doors_of(f):                                # a small arrowhead at each outside door
            n = n / np.linalg.norm(n)
            t = np.array([-n[1], n[0]])
            if porch and house and abs(q[0] - f["params"]["main"][0]) < 0.05:
                q = q + n * porch.get("out", 1.0)
            tip, back = q + n * (0.1 + pen / 2 / sh.k), q + n * (0.58 + pen / 2 / sh.k)
            sh.poly([tip, back + t * 0.27, back - t * 0.27], width=0, fill=0.0)

    # --- the well, drain covers, trunks
    for f in feats:
        if f["type"] == "wishing_well":
            q = placed(f, (0, 0))
            sh.disc(q, (f["params"].get("r", 0.5) + 0.11) * sh.k, width=0.32, grey=0.0, fill=1.0)
            sh.disc(q, 0.28, width=0, fill=0.0)
        elif f["type"] == "manhole":
            q, r = placed(f, (0, 0)), max(0.3, f["params"].get("r", 0.25))
            sh.poly([q + (-r, -r), q + (-r, r), q + (r, r), q + (r, -r)], width=0.16, grey=0.0, fill=1.0, join=0)
            sh.poly([q + (-r, -r), q + (r, r)], close=False, width=0.1, grey=0.0, cap=0)
    for q, r in trunks:
        sh.disc(q, r, width=0, fill=0.0)

    names(sh, G, M, R, kind)
    c.restoreState()
    sh.poly([(L, T), (Rt, T), (Rt, B), (L, B)], on_site=False, width=0.35, grey=0.0, join=0)


def names(sh, G, M, R, kind):
    """The few things worth naming, each written where the model has it."""
    feats, zones = G["features"], G["ground"]["zones"]
    full = kind == "now"
    L, T, Rt, B = sh.frame
    X0, Y0 = sh.origin
    X1, Y1 = X0 + (B - T) / sh.k, Y0 + (Rt - L) / sh.k
    small = dict(size=5, grey=0.0)
    area_name = dict(size=6, grey=0.45, track=1.5)

    def within(poly, q):
        inside = np.zeros(len(q), bool)
        for a, b in zip(poly, np.roll(poly, -1, axis=0)):
            inside ^= ((a[1] > q[:, 1]) != (b[1] > q[:, 1])) & (q[:, 0] < (b[0] - a[0]) * (q[:, 1] - a[1]) / (b[1] - a[1] + 1e-12) + a[0])
        return inside

    def seen(poly, also=None):
        """The middle of the part of an outline that is on the sheet, and inside `also` if given (None if next to
        none of it is)."""
        poly = np.asarray(poly, float)
        lo, hi = np.maximum(poly.min(0), (X0, Y0)), np.minimum(poly.max(0), (X1, Y1))
        if (hi - lo).min() <= 0:
            return None
        gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 60), np.linspace(lo[1], hi[1], 60), indexing="ij")
        q = np.stack([gx.ravel(), gy.ravel()], 1)
        inside = within(poly, q)
        if also is not None:
            inside &= within(np.asarray(also, float), q)
        return q[inside].mean(0) if inside.sum() > 20 else None

    plot = next((f["params"]["path"] for f in feats if f["id"] == "plot_boundary"), None)

    for f in feats:
        p, t = f["params"], f["type"]
        if t == "cottage":
            xn, xs, yw, ye = p["main"]
            sh.name("HOUSE", *placed(f, ((xn + xs) / 2, (yw + ye) / 2)), size=8.5, bold=True, grey=0.0, track=1.2)
        elif t == "outbuilding":
            sh.name("outbuilding", *np.mean(footprint(f)[0], axis=0), size=6.5, grey=0.0)
        elif t == "timber_shed" and f["layer"] == "buildings":
            w, d = p.get("width", 2.6), p.get("depth", 3.4)
            if min(w, d) >= 2.0:                                # room to write inside, along its length
                long_axis = placed(f, (0, 1)) - placed(f, (0, 0)) if d >= w else placed(f, (1, 0)) - placed(f, (0, 0))
                sh.name("shed", *placed(f, (0, 0)), size=5.5, grey=0.0, turn=90 if abs(long_axis[0]) > abs(long_axis[1]) else 0)
            else:                                               # too small: beside it, on the side away from the middle of the plot
                q = footprint(f)[0]
                side = -1.0 if q[:, 1].mean() < (Y0 + Y1) / 2 else 1.0
                edge = q[:, 1].min() if side < 0 else q[:, 1].max()
                sh.name("shed", q[:, 0].mean(), edge + side * 0.45, align="r" if side < 0 else "l", **small)
        elif t == "flag_patio" and f["id"] in M:
            out = R.outlines(R.mask(M[f["id"]]["tri"]), close=0.3, eps=0.22, least=0.5)
            if out:
                sh.name("patio", *out[0].mean(0), size=5.5, grey=0.3 if full else 0.45)
        elif t == "wishing_well":
            q = placed(f, (0, 0))
            sh.name("well", q[0], q[1] + p.get("r", 0.5) + 0.55, align="l", **small)
        elif t == "picket_gate":
            q = placed(f, (0, p.get("width", 0.95) / 2))
            if f["id"] in M:
                q = M[f["id"]]["tri"].reshape(-1, 3)[:, :2].mean(0)
            out = 1.0 if q[1] > (Y0 + Y1) / 2 else -1.0         # outside it: towards the nearer edge of the sheet
            sh.name("gate", q[0] + 0.5, q[1] + out * 0.95, **small)
        elif t == "border" and full and "veg" in f["id"]:
            sh.name("KITCHEN\nGARDEN", *np.asarray(p["outline"], float).mean(0), size=5, grey=0.45, track=1.0)
        elif full and f["layer"] == "planting" and t in TREES and f["id"] in M:
            word = next((w for w in SPECIES if w in f.get("label", "").lower()), None)
            if word:                                            # just south of the trunk, under its own branches
                q = placed(f, (0, 0))
                sh.name(word, q[0] + max(0.75, p.get("trunk_r", 0.1) + 0.6), q[1], size=5, grey=0.2, italic=True)

    # the drive: the largest spread of gravel; the lane: the widest strip of tarmac; whatever stands next door
    gravel = sorted((zone_outline(z) for z in zones if z["kind"] == "gravel"), key=lambda q: -abs(area(q)))
    for g in gravel:
        q = seen(g, plot) if abs(area(g)) > 30 else None        # the part of it that is on the plot
        if q is not None:
            sh.name("DRIVE" if full else "drive", *q, **(area_name if full else dict(size=5.5, grey=0.45)))
            break
    lanes = sorted((z for z in zones if z["kind"] == "tarmac" and z.get("shape") == "band"), key=lambda z: -float(z["w"]))
    if lanes:
        q = seen(zone_outline(lanes[0]))
        if q is not None:
            P = np.asarray(lanes[0]["path"], float)
            k = int(np.argmin(np.linalg.norm((P[:-1] + P[1:]) / 2 - q, axis=1)))
            d = P[k + 1] - P[k]
            sh.name("LANE", *q, size=7, grey=0.4, track=3.0, turn=-90 if abs(d[0]) > abs(d[1]) else 0)
    blocks = [np.array([placed(f, v) for v in ((-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2))])
              for f in feats if f["layer"] == "context" and f["type"] == "massing" for w, d in [f["params"]["size"]]]
    for q in merged(blocks) if blocks else ():
        mid = seen(q)
        if mid is not None:
            sh.name("neighbour", *mid, size=5, grey=0.5, italic=True)
    for text, X, Y, kw in PLACES:
        if full or not text.isupper():                          # on a cleared sheet the lawns are not named: they may not stay lawns
            sh.name(text, X, Y, **{**area_name, **kw})


def draw_key(sh, x, y, kind):
    """What the lines mean."""
    c = sh.c
    rows = [("building", "b"), ("brick wall", "w"), ("hedge", "h"), ("fence", "f"), ("tree: spread and trunk", "t"), ("door", "d"), ("drain cover", "m"),
            ("boundary as on the block plan (to about 1 m)", "p"), ("trees next door (spread not measured)", "n")]
    if kind == "now":
        rows[5:5] = [("shrub", "s"), ("gravel", "g"), ("paving", "v"), ("bed", "e")]
    else:
        rows[5:5] = [("drive and patio, as they are", "o")]
    sh.text(x, y, "KEY", size=5.5, grey=0.3, bold=True, align="l", track=1.0, halo=False)
    for k, (label, what) in enumerate(rows):
        yy = y + 4.6 + k * 3.75
        x0, x1 = x, x + 9.0
        xm = (x0 + x1) / 2
        P = lambda *q: [(q[i], q[i + 1]) for i in range(0, len(q), 2)]
        if what == "b":
            sh.poly(P(x0 + 1, yy - 1.2, x1 - 1, yy - 1.2, x1 - 1, yy + 1.2, x0 + 1, yy + 1.2), on_site=False, width=0.45, grey=0.0, fill=0.86, join=0)
        elif what == "w":
            sh.poly(P(x0, yy, x1, yy), close=False, on_site=False, width=1.0, grey=0.0, cap=0)
        elif what == "f":
            sh.poly(P(x0, yy, x1, yy), close=False, on_site=False, width=0.22, grey=0.0)
            for xx in (x0, xm, x1):
                c.setFillGray(0.0)
                c.circle(*sh.pt(xx, yy), 0.26 * MM, stroke=0, fill=1)
        elif what in ("h", "t", "s", "n"):
            keep, sh.frame, sh.origin, k_ = (sh.frame, sh.origin), (0, 0, 0, 0), (0, 0), sh.k
            sh.k = 1.0                                           # draw the sample in millimetres with the plan's own pen
            if what == "h":
                sh.cloud(np.array([(yy - 1.3, x0), (yy - 1.3, x1), (yy + 1.3, x1), (yy + 1.3, x0)]), bump=1.9, bulge=0.3, width=0.17, grey=0.0, fill=0.94)
            elif what == "n":
                sh.cloud(np.array([(yy - 1.2, x0 + 0.5), (yy - 1.2, x1 - 0.5), (yy + 1.2, x1 - 0.5), (yy + 1.2, x0 + 0.5)]), bump=2.6, bulge=0.28, width=0.09, grey=0.0)
            else:
                r = 1.55 if what == "t" else 1.25
                t = np.linspace(0, 2 * np.pi, 9 if what == "t" else 8, endpoint=False)
                sh.cloud(np.stack([yy + r * np.cos(t), xm + r * np.sin(t)], 1), bump=1.0, least=len(t), bulge=0.27, width=0.17 if what == "t" else 0.1, grey=0.0)
                if what == "t":
                    sh.disc((yy, xm), 0.4, width=0, fill=0.0)
            (sh.frame, sh.origin), sh.k = keep, k_
        elif what == "d":
            sh.poly(P(xm - 0.9, yy, xm + 0.6, yy - 0.8, xm + 0.6, yy + 0.8), on_site=False, width=0, fill=0.0)
        elif what == "m":
            sh.poly(P(xm - 0.9, yy - 0.9, xm + 0.9, yy - 0.9, xm + 0.9, yy + 0.9, xm - 0.9, yy + 0.9), on_site=False, width=0.16, grey=0.0, join=0)
            sh.poly(P(xm - 0.9, yy - 0.9, xm + 0.9, yy + 0.9), close=False, on_site=False, width=0.1, grey=0.0, cap=0)
        elif what == "p":
            sh.poly(P(x0, yy, x1, yy), close=False, on_site=False, width=0.14, grey=0.0, dash=(2.4, 0.7, 0.3, 0.7), cap=0)
        elif what == "o":
            sh.poly(P(x0 + 1, yy - 1.1, x1 - 1, yy - 1.1, x1 - 1, yy + 1.1, x0 + 1, yy + 1.1), on_site=False, width=0.15, grey=0.0, dash=(0.01, 0.75))
        elif what == "e":
            sh.poly(P(x0 + 1, yy - 1.1, x1 - 1, yy - 1.1, x1 - 1, yy + 1.1, x0 + 1, yy + 1.1), on_site=False, width=0.13, grey=0.0, dash=(0.9, 0.6), cap=0)
        elif what in ("g", "v"):
            box = P(x0 + 1, yy - 1.2, x1 - 1, yy - 1.2, x1 - 1, yy + 1.2, x0 + 1, yy + 1.2)
            c.saveState()
            sh.clip(box, on_site=False)
            if what == "g":
                rng = np.random.default_rng(5)
                sh.style(width=0.2, grey=0.0, cap=1)
                for _ in range(30):
                    px, py = sh.pt(rng.uniform(x0 + 1, x1 - 1), rng.uniform(yy - 1.2, yy + 1.2))
                    c.line(px, py, px + 0.01, py)
            else:
                sh.style(width=0.08, grey=0.0)
                for xx in np.arange(x0 + 1, x1, 1.25):
                    c.line(*sh.pt(xx, yy - 1.3), *sh.pt(xx, yy + 1.3))
                c.line(*sh.pt(x0, yy), *sh.pt(x1, yy))
            c.restoreState()
            if what == "v":
                sh.poly(box, on_site=False, width=0.2, grey=0.0)
        sh.text(x1 + 2.2, yy, label, size=5.6, grey=0.0, align="l", halo=False)


def draw_compass(sh, x, y, r, north):
    """North as it lies on the page, and where the sun stands at midday."""
    c = sh.c
    n = np.array([north[1], -north[0]])                         # site (X south, Y east) -> page (right, up)
    n = n / np.linalg.norm(n)
    e = np.array([n[1], -n[0]])
    P = lambda v: sh.pt(x + v[0], y - v[1])
    sh.style(width=0.2, grey=0.55)
    c.circle(*sh.pt(x, y), r * MM, stroke=1, fill=0)
    for d, s in ((n, "N"), (e, "E"), (-n, "S"), (-e, "W")):
        sh.style(width=0.2, grey=0.55)
        c.line(*P(d * (r - 1.2)), *P(d * r))
        q = d * (r + 2.4)
        sh.text(x + q[0], y - q[1], s, size=6.5 if s == "N" else 5.5, grey=0.0 if s == "N" else 0.4, bold=s == "N", halo=False)
    tip, tail = n * (r - 1.6), -n * (r - 1.6)
    side = e * 1.5
    c.setFillGray(0.0)
    p = c.beginPath()
    p.moveTo(*P(tip)); p.lineTo(*P(side)); p.lineTo(*P(-side)); p.close()
    c.drawPath(p, stroke=0, fill=1)
    sh.style(width=0.3, grey=0.0)
    p = c.beginPath()
    p.moveTo(*P(side)); p.lineTo(*P(tail)); p.lineTo(*P(-side)); p.close()
    c.drawPath(p, stroke=1, fill=0)
    # the sun at midday: due south
    s = -n * (r + 7.6)
    sx, sy = x + s[0], y - s[1]
    sh.style(width=0.25, grey=0.25)
    c.circle(*sh.pt(sx, sy), 1.5 * MM, stroke=1, fill=0)
    for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        d = np.array([math.cos(a), math.sin(a)])
        c.line(*sh.pt(sx + d[0] * 2.1, sy + d[1] * 2.1), *sh.pt(sx + d[0] * 3.0, sy + d[1] * 3.0))
    sh.text(sx, sy + 5.6, "sun at midday", size=5.2, grey=0.25, halo=False)


def draw_scale(sh, x, y, metres):
    c = sh.c
    k = sh.k
    sh.style(width=0.25, grey=0.0, cap=0)
    c.line(*sh.pt(x, y), *sh.pt(x + metres * k, y))
    for m in range(metres + 1):
        h = 2.2 if m % 5 == 0 else 1.1
        c.line(*sh.pt(x + m * k, y), *sh.pt(x + m * k, y - h))
        if m % 5 == 0:
            sh.text(x + m * k, y - 4.0, f"{m}", size=5.5, grey=0.0, halo=False)
    for m in range(0, metres, 2):                                # alternate metres filled, as on a map
        c.setFillGray(0.0)
        c.rect(*sh.pt(x + m * k, y), k * MM, 0.7 * MM, stroke=0, fill=1)
    sh.text(x + metres * k + 2.0, y - 0.6, "metres", size=5.5, grey=0.0, align="l", halo=False)


def long_date(iso):
    """'2026-11-26' -> '26 November 2026'."""
    try:
        y, m, d = (int(v) for v in iso.split("-"))
        return f"{d} {('January February March April May June July August September October November December').split()[m - 1]} {y}"
    except (ValueError, IndexError):
        return iso


def page(c, G, M, kind, paper, scale):
    W, H, default = PAPER[paper]
    scale = scale or default
    margin, block = 8.0, 62.0 if paper == "a4" else 66.0
    frame = (margin, margin, W - margin, H - margin - block)
    boundary = np.asarray(next(f for f in G["features"] if f["id"] == "plot_boundary")["params"]["path"], float)
    mid = (boundary.min(0) + boundary.max(0)) / 2 + (0.0, 0.7)   # a little to the east, to show the lane
    span = np.array([frame[3] - frame[1], frame[2] - frame[0]]) * scale / 1000.0
    origin = mid - span / 2
    sh = Sheet(c, W, H, scale, frame, origin)
    R = Raster(origin[0] - 1, origin[0] + span[0] + 1, origin[1] - 1, origin[1] + span[1] + 1)
    north = G["meta"]["north"]
    draw_plan(sh, G, M, R, kind)

    # --- under the plan: what this is, the scale, north, the key, room to write
    top = frame[3] + 6.5
    title, sub = TITLE[kind]
    sh.text(margin, top, title, size=13, bold=True, align="l", halo=False)
    sh.text(margin, top + 5.4, sub, size=6.6, grey=0.25, align="l", halo=False)
    draw_scale(sh, margin + 0.3, top + 15.5, 10)
    cm = scale / 100.0
    sh.text(margin, top + 20.0, f"Scale 1:{scale}: 1 cm on paper is {cm:g} m on the ground, if printed at 100% (actual size) on {paper.upper()}.",
            size=5.6, grey=0.25, align="l", halo=False)
    ext = boundary.max(0) - boundary.min(0)
    plot = f" The plot is about {ext[0]:.0f} m by {ext[1]:.0f} m" + (f" ({G['meta']['plot_area_m2']:,} square metres)." if G["meta"].get("plot_area_m2") else ".")
    sh.text(margin, top + 23.0, f"Check with a ruler: the bar above should measure {f'{sh.k:.1f}'.rstrip('0').rstrip('.')} cm." + plot, size=5.6, grey=0.25, align="l", halo=False)
    sh.text(margin, top + 27.6, f"Drawn from the survey model of {long_date(G['meta'].get('surveyed', ''))}. The house is right to a few centimetres, most of the",
            size=5.2, grey=0.45, align="l", halo=False)
    sh.text(margin, top + 30.3, "garden to 10 or 20 cm, the far south-west corner to half a metre. Trees are drawn as wide as their bare branches reach.",
            size=5.2, grey=0.45, align="l", halo=False)
    cx = margin + 107.0 if paper == "a4" else margin + 125.0
    draw_compass(sh, cx, top + 11.5, 7.0, north)
    draw_key(sh, W - margin - 62.0, top - 0.6, kind)
    sh.style(width=0.15, grey=0.6, dash=(0.2, 0.9))
    for k in range(3):
        yy = top + 39.5 + k * 7.0
        c.line(*sh.pt(margin, yy), *sh.pt(W - margin - 67.0, yy))
    sh.text(margin, top + 34.6, "IDEAS", size=5.5, grey=0.3, bold=True, align="l", track=1.0, halo=False)
    c.showPage()


def main():
    a = sys.argv[1:]
    opt = {}
    for key in ("--pages", "--paper", "--scale"):
        if key in a:
            i = a.index(key)
            opt[key] = a[i + 1]
            del a[i:i + 2]
    if len(a) != 3:
        raise SystemExit(__doc__)
    import fit
    with open(a[0]) as fh:
        G = json.load(fh)
    M = {f["id"]: f for f in fit.load_model(a[1])}
    paper = opt.get("--paper", "a4").lower()
    W, H, _ = PAPER[paper]
    c = canvas.Canvas(a[2], pagesize=(W * MM, H * MM), pageCompression=1)
    c.setTitle("Garden plan to draw on")
    c.setAuthor("")
    c.setSubject("Black-and-white plan sheets drawn from the survey model")
    pages = opt.get("--pages", "now,blank,grid").split(",")
    for kind in pages:
        page(c, G, M, kind, paper, int(opt["--scale"]) if "--scale" in opt else None)
    c.save()
    print(f"{len(pages)} page(s) written to {a[2]}: {', '.join(pages)}; {paper.upper()} at 1:{opt.get('--scale', PAPER[paper][2])}")


if __name__ == "__main__":
    main()
