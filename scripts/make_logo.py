"""Draws the project's logo: python scripts/make_logo.py OUT.png   (needs numpy, Pillow, and OpenCV or SciPy)

Every shape is a polygon; the chiselled look is computed: distance to the edge gives a height, its slope catches the light.
"""
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

S, N = 2, 1024                                   # supersampling, output size
W = N * S
GOLD = [(0, (74, 26, 4)), (.25, (176, 88, 10)), (.5, (245, 166, 28)), (.72, (255, 212, 74)), (.9, (255, 242, 160)),
        (1, (255, 255, 236))]
STEEL = [(0, (20, 28, 52)), (.3, (66, 84, 124)), (.55, (138, 160, 200)), (.8, (214, 228, 248)), (1, (255, 255, 255))]
RUBY = [(0, (70, 0, 14)), (.35, (176, 8, 34)), (.6, (240, 40, 62)), (.85, (255, 140, 140)), (1, (255, 240, 236))]
WOOD = [(0, (44, 18, 8)), (.4, (112, 54, 22)), (.7, (176, 98, 44)), (1, (236, 170, 96))]
BLUE = [(0, (4, 18, 84)), (.35, (6, 50, 176)), (.6, (14, 92, 240)), (.85, (70, 160, 255)), (1, (190, 232, 255))]
DARK = (48, 14, 6)


def distance(m):
    try:
        import cv2
        return cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    except ImportError:
        from scipy.ndimage import distance_transform_edt
        return distance_transform_edt(m).astype(np.float32)


def blur(a, r):
    lo, hi = float(a.min()), float(a.max())
    im = Image.fromarray(np.uint8((a - lo) / max(hi - lo, 1e-6) * 255)).filter(ImageFilter.GaussianBlur(r))
    return np.asarray(im, np.float32) / 255 * (hi - lo) + lo


def mask(*polys, holes=()):
    im = Image.new("L", (W, W), 0)
    d = ImageDraw.Draw(im)
    for p in polys:
        d.polygon([(x * S, y * S) for x, y in p], fill=255)
    for p in holes:
        d.polygon([(x * S, y * S) for x, y in p], fill=0)
    return np.asarray(im) > 127


def ramp(v, stops):
    at, col = [s[0] for s in stops], np.array([s[1] for s in stops], float)
    return np.stack([np.interp(v, at, col[:, k]) for k in range(3)], -1)


class Canvas:
    def __init__(self):
        self.rgb, self.a = np.zeros((W, W, 3)), np.zeros((W, W))

    def over(self, rgb, a):
        out = a + self.a * (1 - a)
        self.rgb = (np.broadcast_to(rgb, self.rgb.shape) * a[..., None] + self.rgb * (self.a * (1 - a))[..., None]) \
            / np.maximum(out, 1e-6)[..., None]
        self.a = out

    def glow(self, rgb, a):
        self.rgb = self.rgb + (np.array(rgb) - self.rgb) * (a * (self.a > 0))[..., None]

    def outline(self, m, r, color=DARK):
        self.over(color, np.clip(r * S - distance(~m) + .5, 0, 1))

    def shadow(self, m, dy, r, strength):
        s = blur(np.roll(m, dy * S, 0).astype(np.float32), r * S)
        self.glow((2, 6, 30), np.clip(s * strength, 0, 1))

    def chisel(self, m, width, stops, flat=.62, power=.5, sheen=.16):
        """Facets up to ``width`` from the edge, lit from the upper left, and a flat face inside them."""
        d = distance(m)
        gy, gx = np.gradient(np.minimum(_smooth(d - distance(~m)), width * S))
        light = flat + power * (.45 * gx + .9 * gy)
        y = np.linspace(0, 1, W)[:, None]
        light = light + sheen * np.sin(y * 34 + np.linspace(0, 5, W)[None]) * (d > width * S)
        light = light + .22 * np.exp(-((d - width * S) / (1.6 * S)) ** 2)            # the ridge catches the light
        self.over(ramp(np.clip(light, 0, 1), stops), np.clip(m.astype(float), 0, 1))


def _smooth(a, r=3.2 * S):
    """Rounds off the pixel steps of a slanted edge, which would show as stripes."""
    try:
        import cv2
        return cv2.GaussianBlur(a.astype(np.float32), (0, 0), r)
    except ImportError:
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(a.astype(np.float32), r)


def curve(points, n=24):
    """Quadratic curves through (x, y) corners given as [start, control, end, control, end, ...]."""
    out = []
    for i in range(0, len(points) - 2, 2):
        a, b, c = (np.array(p, float) for p in points[i:i + 3])
        for t in np.linspace(0, 1, n):
            out.append(tuple((1 - t) ** 2 * a + 2 * t * (1 - t) * b + t * t * c))
    return out


def turned(poly, deg, cx, cy):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return [(cx + x * c - y * s, cy + x * s + y * c) for x, y in poly]


LETTERS = [
    ([(20, 0), (90, -8), (74, 27), (42, 25), (31, 36), (31, 66), (42, 76), (74, 72), (90, 106), (20, 100), (0, 80), (0, 20)],
     [], 90),
    ([(-8, -6), (62, 0), (83, 17), (83, 46), (67, 60), (94, 107), (56, 99), (38, 67), (31, 67), (31, 96), (-6, 107), (1, 88),
      (1, 12)], [[(31, 24), (50, 24), (55, 29), (55, 39), (50, 44), (31, 44)]], 92),
    ([(28, 0), (49, -14), (68, 0), (100, 107), (65, 99), (59, 80), (37, 80), (31, 99), (-6, 107)],
     [[(48, 29), (55, 57), (41, 57)]], 98),
    ([(-6, -8), (40, 0), (33, 14), (33, 86), (41, 107), (-5, 100), (2, 86), (2, 14)], [], 36)]


def word(cx, cy, scale):
    total = sum(w for *_, w in LETTERS) + 3 * 13
    outer, holes, x0 = [], [], -total / 2

    def place(p, x0):
        out = []
        pts = p + p[:1]
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):                                  # split edges so they can bend
            for t in np.linspace(0, 1, 8, endpoint=False):
                x, y = x0 + ax + (bx - ax) * t, ay + (by - ay) * t - 50
                u = x / (total / 2)
                out.append((cx + x * scale, cy + y * scale * (1.22 - .3 * u * u) + 16 * u * u))
        return out
    for p, hs, w in LETTERS:
        outer.append(place(p, x0))
        holes += [place(h, x0) for h in hs]
        x0 += w + 13
    return mask(*outer, holes=holes)


def main(out):
    c, yy, xx = Canvas(), *(np.mgrid[0:W, 0:W] / S)
    # crossed hammers
    for side in (-1, 1):
        at = (512 + side * 285, 285)
        deg = side * 42
        handle = turned([(-21, -20), (21, -20), (25, 830), (-25, 830)], deg, *at)
        head = turned([(-128, -78), (-104, -96), (104, -96), (128, -78), (128, 58), (104, 76), (-104, 76), (-128, 58)], deg, *at)
        band = turned([(-40, -108), (40, -108), (40, 88), (-40, 88)], deg, *at)
        cap = turned([(-38, 770), (38, 770), (30, 846), (0, 872), (-30, 846)], deg, *at)
        h, hd, b, cp = (mask(p) for p in (handle, head, band, cap))
        c.outline(h | hd | b | cp, 9)
        c.chisel(h, 15, WOOD)
        c.chisel(hd, 26, STEEL, flat=.5)
        c.chisel(b, 13, GOLD)
        c.chisel(cp, 14, GOLD)
    # shield
    sh = curve([(512, 208), (640, 262), (828, 236), (866, 560), (790, 740), (706, 900), (512, 1000),
                (318, 900), (234, 740), (158, 560), (196, 236), (384, 262), (512, 208)])
    m = mask(sh)
    d = distance(m)
    inner = d > 46 * S
    c.outline(m, 11)
    c.chisel(m & ~inner, 22, GOLD, flat=.66)
    c.over(DARK, (inner & (d < 52 * S)).astype(float))
    face = d >= 51 * S
    light = .5 - .34 * (yy - 260) / 720 + .34 * np.exp(-(((xx - 512) / 230) ** 2 + ((yy - 400) / 190) ** 2))
    light += .12 * (xx < 512) - .05                                                   # a ridge down the middle
    c.over(ramp(np.clip(light, 0, 1), BLUE), face.astype(float))
    gloss = face & (yy < 470 - ((xx - 512) / 34) ** 2 * .9)
    c.glow((200, 232, 255), gloss * .16)
    # a small network in the lower half
    nodes = [(512, 905), (430, 840), (594, 840), (512, 800)]
    net = Image.new("L", (W, W), 0)
    dr = ImageDraw.Draw(net)
    for a, b in ((0, 1), (0, 2), (0, 3), (1, 3), (2, 3)):
        dr.line([tuple(v * S for v in nodes[a]), tuple(v * S for v in nodes[b])], fill=255, width=7 * S)
    for x, y in nodes:
        dr.ellipse([(x - 16) * S, (y - 16) * S, (x + 16) * S, (y + 16) * S], fill=255)
    net = np.asarray(net, np.float32) / 255 * face
    c.glow((90, 200, 255), np.clip(blur(net, 14 * S) * 1.5, 0, .8) * face)
    c.glow((214, 246, 255), net)
    # crown
    crown = mask([(372, 246), (344, 92), (436, 160), (512, 34), (588, 160), (680, 92), (652, 246), (582, 264), (512, 270),
                  (442, 264)])
    c.shadow(crown, 16, 12, .8)
    c.outline(crown, 10)
    c.chisel(crown, 24, GOLD, flat=.64)
    for x, y, r in ((344, 88, 21), (512, 32, 24), (680, 88, 21)):
        o = (xx - x) ** 2 + (yy - y) ** 2 < r * r
        c.outline(o, 7)
        c.chisel(o, r * .8, GOLD, flat=.7)
    gem = [(512, 118), (552, 146), (552, 200), (512, 230), (472, 200), (472, 146)]
    g = mask(gem)
    c.outline(g, 8)
    c.chisel(g, 20, RUBY, flat=.56, power=.62, sheen=0)
    # the word, with depth below it
    w = word(512, 590, 2.36)
    depth = w.copy()
    for k in range(1, 23):
        depth |= np.roll(w, k * S, 0)
    c.shadow(depth, 20, 16, .95)
    c.outline(depth, 12)
    c.over(ramp(np.clip(.36 - .2 * (yy - 480) / 260, 0, 1), GOLD), depth.astype(float))
    c.outline(w, 3, (110, 44, 4))
    c.chisel(w, 20, GOLD, flat=.7, power=.5, sheen=.07)
    # sparkles
    for x, y, r in ((236, 470, 62), (560, 138, 34), (868, 500, 44)):
        dx, dy = np.abs(xx - x) / r, np.abs(yy - y) / r
        star = np.clip(1.15 - (np.sqrt(dx) + np.sqrt(dy)) * 1.12, 0, 1) ** .6
        halo = np.exp(-(dx ** 2 + dy ** 2) * 5) * .55
        c.glow((255, 252, 226), np.clip(star + halo, 0, 1))
    im = np.dstack([np.clip(c.rgb, 0, 255), np.clip(c.a, 0, 1) * 255]).astype(np.uint8)
    pre = im.astype(np.float32)
    pre[..., :3] *= pre[..., 3:] / 255                                                # no dark fringe when shrinking
    pre = pre.reshape(N, S, N, S, 4).mean((1, 3))
    pre[..., :3] /= np.maximum(pre[..., 3:] / 255, 1e-3)
    final = Image.fromarray(np.clip(pre, 0, 255).astype(np.uint8), "RGBA")
    final.resize((640, 640), Image.LANCZOS).save(out, optimize=True)


if __name__ == "__main__":
    main(sys.argv[1])
