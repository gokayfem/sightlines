"""One GLSL renderer shared by the live tracker and the high-resolution film."""

import itertools
from math import cos, hypot, pi, sin
from pathlib import Path

import moderngl as gl
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def source(f):
    return (Path(__file__).parent / f).read_text()


def smooth(a, b, t):
    f = max(0, min(1, (t - a) / (b - a)))
    return f * f * (3 - 2 * f)


def tint(y):
    x = smooth(5.0, 16.0, abs(y))
    return tuple((1 - x) * a + x * b for a, b in zip(WHITE, RIGHT if y >= 0 else LEFT))


WHITE = (0.91, 0.95, 0.992)
RIGHT = (0.02, 1.0, 0.86)
LEFT = (1.0, 0.38, 0.078)
DIM = (0.58, 0.675, 0.74)
FW = 1920
FH = 1080


class Type:
    def __init__(self, ctx):
        self.gl = ctx
        prog = ctx.program(
            vertex_shader="""#version 330
    in vec4 tile; in vec4 axes;in vec4 tex;in vec4 ink;
    out vec2 uv;out vec4 attr;
    void main(){
       vec2 q=vec2(gl_VertexID&1,gl_VertexID>>1);
       vec2 pos=tile.xy+mat2(axes.xy,axes.zw)*(tile.zw*q);
       uv=(tex.xy+q*tex.zw)/2048.;attr=ink;
       gl_Position=vec4(pos*vec2(1./960.,-1./540.)+vec2(-1.,1.),0.,1.);
    }""",
            fragment_shader="""#version 330
    uniform sampler2D sheet;in vec2 uv;in vec4 attr;out vec4 frag;
    void main(){
        float a=texture(sheet,uv).r*attr.a;
        frag=vec4(a*attr.rgb,a);
    }""",
        )
        prog["sheet"] = 2
        self.buffer = ctx.buffer(reserve=4096 * 64, dynamic=True)
        self.va = ctx.vertex_array(
            prog, [(self.buffer, "4f 4f 4f 4f /i", "tile", "axes", "tex", "ink")]
        )
        img = Image.new("L", (2048, 2048), 0)
        draw = ImageDraw.Draw(img)
        self.glyph = {}
        ox = oy = 4
        lh = 0
        for fam, file, idx, em, letters in [
            (
                "bold",
                "HelveticaNeue.ttc",
                1,
                108,
                "0123456789%°+-ABCDEFGHIJKLMNOPQRSTUVWXYZ? ",
            ),
            ("num", "HelveticaNeue.ttc", 1, 282, "0123456789"),
            (
                "mid",
                "HelveticaNeue.ttc",
                10,
                70,
                "0123456789°,./-+ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz?% ",
            ),
            ("mono", "Menlo.ttc", 1, 46, "0123456789°:./-+ABCDEFGHIJKLMNOPQRSTUVWXYZ "),
        ]:
            f = ImageFont.truetype("/System/Library/Fonts/" + file, em, index=idx)
            for char in letters:
                x0, y0, x1, y1 = f.getbbox(char, anchor="ls")
                h = y1 - y0 + 6
                w = x1 - x0 + 6
                if ox + w >= 2048:
                    oy += lh + 6
                    ox = 4
                    lh = 0
                if oy + h > 2024:
                    raise RuntimeError("Glyph atlas overflow")
                draw.text(
                    (ox - x0 + 3, oy - y0 + 3), char, fill=255, font=f, anchor="ls"
                )
                self.glyph[fam, char] = (
                    ox,
                    oy,
                    w,
                    h,
                    x0 - 3,
                    y0 - 3,
                    em,
                    f.getlength(char),
                )
                ox += w + 5
                lh = max(h, lh)
        draw.rectangle((2014, 2014, 2047, 2047), fill=255)
        draw.ellipse((1918, 1936, 1999, 2017), fill=255)
        self.atlas = ctx.texture((2048, 2048), 1, img.tobytes())
        self.atlas.build_mipmaps(max_level=3)
        self.atlas.filter = (gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR)
        self.rows = []

    def text(self, x, y, txt, sz, col=WHITE, a=1, font="mid", spacing=0, align=0):
        if a <= 0:
            return x
        glyphs = [self.glyph[font, c] for c in txt]
        x -= align * sum(g[-1] * sz / g[-2] + spacing for g in glyphs)
        for u, v, w, h, dx, dy, size, advance in glyphs:
            f = sz / size
            if h > 6:
                self.rows.append(
                    (
                        x + dx * f,
                        y + dy * f,
                        w * f,
                        h * f,
                        1,
                        0,
                        0,
                        1,
                        u,
                        v,
                        w,
                        h,
                        *col,
                        a,
                    )
                )
            x += advance * f + spacing
        return x

    def line(self, x, y, u, v, w=1.0, col=WHITE, a=1.0):
        if a <= 0.001:
            return
        l = hypot(u - x, v - y)
        if l < 0.01:
            return
        c = (u - x) / l
        s = (v - y) / l
        self.rows.append(
            (
                x + s * w * 0.5,
                y - c * w * 0.5,
                l,
                w,
                c,
                s,
                -s,
                c,
                2026,
                2026,
                3,
                3,
                *col,
                a,
            )
        )

    def dot(self, x, y, r=3, col=WHITE, a=1):
        self.rows.append(
            (x - r, y - r, r * 2, r * 2, 1, 0, 0, 1, 1916, 1934, 86, 86, *col, a)
        )

    def path(self, p, w=1, col=WHITE, a=1):
        for l, r in itertools.pairwise(p):
            self.line(*l, *r, w, col, a)

    def draw(self):
        self.atlas.use(2)
        self.buffer.write(np.asarray(self.rows, "f").tobytes())
        self.va.render(gl.TRIANGLE_STRIP, vertices=4, instances=len(self.rows))
        self.rows.clear()


class Scope:
    def __init__(self, width, height, ctx=None, target=None):
        self.size = (width, height)
        self.ctx = ctx = ctx or gl.create_standalone_context(require=330)
        self.output = target or ctx.simple_framebuffer(self.size, components=4)
        self.back = ctx.program(
            vertex_shader=source("frame.vert"), fragment_shader=source("frame.frag")
        )
        self.back["rawFilm"] = 0
        self.back["density"] = 1
        self.bg = ctx.vertex_array(self.back, [])
        self.base = None
        self.hist = ctx.texture((281, 1), 2, dtype="f4")
        self.hist.repeat_x = False
        self.hist.filter = (gl.LINEAR, gl.LINEAR)
        self.prog = ctx.program(
            vertex_shader=source("vector.vert"),
            fragment_shader=source("vector.frag").replace(
                "// INSERT SDF", source("sdf.glsl")
            ),
        )
        self.vec = ctx.buffer(reserve=128 * 48, dynamic=True)
        self.va = ctx.vertex_array(
            self.prog, [(self.vec, "4f 4f 4f /i", "base", "a", "tone")]
        )
        self.type = Type(ctx)
        self.reset()

    def reset(self):
        self.ema = None
        self.ghost = None
        self.last = None
        self.prev = {}
        self.u = np.linspace(-70, 70, 281, dtype="f")[None, :]
        self.ranges = np.zeros(3, "f")
        self.last_result = -9
        self.percent = (0, 0, 0)
        self.disp = 0
        self.yawShown = 0
        self.last_roi = -1
        self.x0 = 0
        self.y0 = 0
        self.roi = 1

    def draw(self, im, rows, t, film=False, show=True, focus_id=None):
        ctx = self.ctx
        self.output.use()
        h, w = im.shape[:2]
        if self.base is None or self.base.size != (w, h):
            if self.base:
                self.base.release()
            self.base = ctx.texture((w, h), 3)
            self.base.filter = (gl.LINEAR, gl.LINEAR)
        self.base.write(im, alignment=1)
        self.base.use(0)
        typ = self.type
        count = len(rows)
        ar = (
            np.degrees(np.arctan2(rows[:, 9], rows[:, 11]))
            if count
            else np.zeros(0, "f")
        )
        den = np.exp(-0.5 * ((self.u - ar[:, None]) / 4.85) ** 2).sum(axis=0) / max(
            27, count * 0.345
        )
        den = den / (1.0 + 0.37 * den)
        if self.ema is None:
            self.ema = den
            self.ghost = den
        self.ema = self.ema * 0.69 + den * 0.31
        self.ghost = self.ghost * 0.936 + self.ema * 0.064
        self.hist.write(np.stack([self.ema, self.ghost], 1).astype("f").tobytes())
        self.hist.use(1)
        ctx.disable(gl.BLEND)
        hero = None
        lookup = {int(r[0]): i for i, r in enumerate(rows)}
        if focus_id is None:
            focus_id = 1 if t < 12.93 else 14 if t < 18.19 else 1 if t < 21.3 else 12
        if focus_id in lookup:
            hero = lookup[focus_id]
        elif count:
            hero = np.argmax(rows[:, 3] * rows[:, 12])
        intro = (1.0 - smooth(1.94, 2.46, t)) if film else 0
        hud = (smooth(2.33, 2.89, t) if film else 1.0) * float(show)
        ft = hud
        if film:
            for cut in [12.93, 18.19, 21.3]:
                ft *= smooth(0.0, 0.23, abs(t - cut))
        strength = 1.0 if show else 0.0
        z = 1.0
        self.back["activation"] = strength
        self.back["stage"] = (960.0, 540.0, z, hud)
        eye = (0.0, 0.0, 1.0, 0.0)
        ink = WHITE
        if hero is not None:
            anchor = rows[hero]
            cx, cy = (anchor[5:7] + anchor[7:9]) * 960
            candidate = max(0.065, float(anchor[3] * 1920 / 242.0))
            if int(anchor[0]) != self.last:
                self.roi = candidate
                self.x0 = cx
                self.y0 = cy
            self.roi += 0.14 * (candidate - self.roi)
            self.x0 += 0.69 * (cx - self.x0)
            self.y0 += 0.69 * (cy - self.y0)
            eye = (float(self.x0), float(self.y0), self.roi, ft)
            ink = tint(ar[hero])
            self.last = int(anchor[0])
        self.back["eye"] = eye
        self.back["focus"] = ink
        self.bg.render(gl.TRIANGLES, vertices=3)
        if not show:
            return
        ctx.enable(gl.BLEND)
        ctx.blend_func = (gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
        vectors = []
        for j, r in enumerate(rows):
            key = int(r[0])
            x, y = (r[5:7] + r[7:9]) * 960.0
            v = r[9:11]
            q = r[12]
            focus = ft * (hero == j)
            scale = np.clip(0.595 + 0.00695 * r[3] * 1920.0, 0.715, 1.055)
            # Shortening toward the camera avoids inventing a direction for a near-zero projection.
            mag = hypot(*v)
            gain = scale * 159.0 / (1.0 + 0.23 * mag)
            dx, dy = v * gain
            alpha = min(1.0, 0.41 + 0.61 * q)
            if hero == j:
                scale *= 1.0 + 0.25 * focus
                dx *= 1 + 0.204 * focus
                dy *= 1 + 0.204 * focus
            if film:
                scan = smooth(0.03, 0.72, t - x / 5160.0)
                alpha *= 0.74 + 0.26 * scan
                dx *= 0.68 + 0.32 * scan
                dy *= 0.68 + 0.32 * scan
            vectors.append(
                (x, y, dx, dy, scale, focus, (key * 0.618) % 1, 0, *tint(ar[j]), alpha)
            )
        if vectors:
            self.vec.write(np.array(vectors, "f").tobytes())
            self.prog["clock"] = t
            self.va.render(gl.TRIANGLE_STRIP, vertices=4, instances=len(vectors))
        if ft > 0.0 and hero is not None:
            self.scope_label(cx, cy, anchor, ar[hero], ink, ft, t)
        if intro > 0.001:
            self.opening(intro, t)
        if hud > 0.001:
            self.notes(count, ar, hud, t)
        if typ.rows:
            typ.draw()

    def scope_label(self, cx, cy, f, yaw, col, alpha, t):
        typ = self.type
        r = min(58.0, max(f[3] * 1920 * 0.64, 36.0))
        # Broken targeting brackets and a single thin leader to the eye magnifier.
        for dx in [-1, 1]:
            for dy in [-1, 1]:
                a, b = cx + dx * r, cy + dy * r * 0.79
                typ.path([(a - dx * 14, b), (a, b), (a, b - dy * 14)], 2.05, col, alpha)
        x1, y1 = cx + r, cy + r * 0.79
        line = [
            (x1, y1),
            (x1 + 32, y1 + 32),
            (x1 + 32, 643.0),
            (x1 + 105, 716.0),
            (1658, 716.0),
            (1658, 788.0),
        ]
        typ.path(line, 3.3, (0.012, 0.019, 0.03), 0.33 * alpha)
        typ.path(line, 1.41, col, 0.8 * alpha)
        lens = [hypot(b[0] - a[0], b[1] - a[1]) for a, b in itertools.pairwise(line)]
        at = (t * 0.79) % 1.0 * sum(lens)
        for j, l in enumerate(lens):
            if at < l:
                v = at / max(l, 0.001)
                x = line[j][0] * (1 - v) + line[j + 1][0] * v
                y = line[j][1] * (1 - v) + line[j + 1][1] * v
                typ.dot(x, y, 6, col, 0.22 * alpha)
                typ.dot(x, y, 3, WHITE, alpha)
                break
            at -= l
        typ.dot(1658, 788.0, 3.25, col, alpha)
        typ.text(
            1474,
            787,
            "TRACK " + str(int(f[0])).zfill(3),
            20,
            WHITE,
            alpha,
            "mono",
            1.55,
        )
        if t - self.last_roi >= 0.105 or t < self.last_roi:
            self.last_roi = t
            self.yawShown = round(float(yaw))
        typ.text(1842, 787, f"{self.yawShown:+d}°", 28, col, alpha, "mono", 0.3, 1)
        # Centered eye landmarks in the magnifier.
        for eyeX, eyeY in [f[5:7], f[7:9]]:
            sx, sy = (
                (eyeX * 1920.0 - self.x0) / self.roi + 1658,
                (eyeY * 1920.0 - self.y0) / self.roi + 878,
            )
            if 1499 < sx < 1817 and 824 < sy < 932:
                for sign in (-1, 1):
                    typ.line(
                        sx, sy + sign * 17, sx, sy + sign * 30, 1.5, col, alpha * 0.84
                    )
                    typ.line(
                        sx + sign * 17, sy, sx + sign * 30, sy, 1.5, col, alpha * 0.84
                    )
        typ.text(1474, 997, "EYE DETAIL", 18, DIM, alpha, "mono", 2.0)
        typ.text(1841, 997, "GAZE YAW", 18, DIM, alpha, "mono", 2.0, 1)

    def symbol(self, x, y, col, alpha):
        style = self.type
        for i in range(2):
            style.path(
                [
                    (x + 21 * cos(t), y + (1 - 2 * i) * 12 * sin(t))
                    for t in np.linspace(0, pi, 20)
                ],
                1.9,
                col,
                alpha,
            )
        style.dot(x, y, 6.7, col, alpha)

    def opening(self, alpha, t):
        typ = self.type
        yy = 911.0 - 14 * smooth(0.0, 0.95, t) + 19 * smooth(2.21, 2.97, t)
        text = "Where are 100 people looking?"
        typ.text(960, yy, text, 86, WHITE, alpha, "mid", -2.4, 0.5)
        typ.text(
            960,
            yy + 64,
            "REAL-TIME GAZE ESTIMATION",
            22,
            RIGHT,
            alpha,
            "mono",
            4.5,
            0.5,
        )

    def notes(self, count, ar, alpha, t):
        typ = self.type
        self.symbol(101, 792, RIGHT, alpha)
        typ.text(141, 801, "SIGHTLINES", 25, WHITE, alpha, "bold", 3.1)
        if t - self.last_result >= 0.154 or t < self.last_result:
            self.last_result = t
            self.disp = count
            buckets = np.bincount(
                np.where(ar < -10, 0, np.where(ar > 10, 2, 1)), minlength=3
            )
            exact = 100 * buckets / max(1, count)
            rounded = np.floor(exact).astype(int)
            if count:
                rounded[np.argsort(rounded - exact)[: 100 - sum(rounded)]] += 1
            self.percent = rounded
        typ.text(72, 953, str(self.disp), 150, WHITE, alpha, "num", -0.7)
        typ.text(80, 1004, "GAZE ESTIMATES", 20, DIM, alpha, "mono", 2.2)
        typ.line(398, 777, 398, 1004, 1.0, DIM, 0.41 * alpha)
        typ.line(1401, 777, 1401, 1004, 1.0, DIM, 0.41 * alpha)
        rounded = self.percent
        for k, (label, x, c) in enumerate(
            [("LEFT", 496, LEFT), ("CENTER", 814, WHITE), ("RIGHT", 1158, RIGHT)]
        ):
            u = typ.text(x, 1006, f"{rounded[k]}%", 43, c, alpha, "bold", -1.55)
            typ.text(u + 15, 1005, label, 19, c, alpha, "mono", 1.3)
        typ.text(496, 790, "GAZE DIRECTION", 18, WHITE, 0.96 * alpha, "mono", 2.0)
        typ.text(1334, 790, "-70°  /  +70°", 17, WHITE, 0.9 * alpha, "mono", 1.1, 1.0)

    def pixels(self):
        w, h = self.size
        return (
            np.frombuffer(self.output.read(components=3, alignment=1), np.uint8)
            .reshape(h, w, 3)[::-1]
            .copy()
        )
