"""Manim scenes of the 3Blue1Brown-style explainer: configuration space and the contact manifold, its strata, the RL
formulation, and blind estimation by touch (Bayes, tempered SMC, the ring's symmetry). Data from hook_explainer_data.py.

    /media/rp/Elements1/abhay_ws/envs/manim/bin/manim -r 1920,1080 --fps 30 scripts/hook_explainer_manim.py SCENE
"""

import json
import re
from pathlib import Path

import numpy as np
from manim import *

D = Path("/media/rp/Elements1/abhay_ws/contact-sampling/hook_rl/run_20261106_collage/explainer/data")
config.background_color = "#0C0D10"
HOOK, EYE, MAN, PART, TOUCH, GHOST = "#F0AC5F", "#58C4DD", "#FFFF00", "#83C167", "#FC6255", "#83C167"
MODE_COLOURS = ["#58C4DD", "#FC6255", "#83C167", "#F0AC5F", "#9A72AC", "#5CD0B3", "#FF862F", "#D147BD", "#C55F73",
                "#E1A158", "#29ABCA", "#A6CF8C", "#FFFF00", "#B189C6", "#F7A1A3", "#764E9F"]
LEFT_C, RIGHT_C = np.array([-3.55, -0.25, 0]), np.array([3.55, -0.25, 0])
S = 1.25  # toy units to scene units


def real():
    return json.loads((D / "real.json").read_text())


def p3(c, p, s=S):
    p = np.atleast_2d(p)
    return np.c_[c[0] + s * p[:, 0], c[1] + s * p[:, 1], np.zeros(len(p))]


def polyline(pts, color, width=4, closed=False):
    pts = np.asarray(pts)
    pts = pts[np.isfinite(pts).all(1)]
    v = VMobject(stroke_color=color, stroke_width=width)
    v.set_points_as_corners(np.vstack([pts, pts[:1]]) if closed else pts)
    return v


def resample(c, n=400):
    """A closed curve resampled to n points evenly by arc length, starting at its rightmost point."""
    c = np.roll(c, -int(np.argmax(c[:, 0])), axis=0)
    c = np.vstack([c, c[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.c_[np.interp(t, s, c[:, 0]), np.interp(t, s, c[:, 1])]


def cup_mobject(c, boxes, color=EYE, opacity=0.9, s=S, dashed=False):
    g = VGroup()
    for cx, cy, hx, hy in boxes:
        r = Rectangle(width=2 * hx * s, height=2 * hy * s, stroke_width=0 if not dashed else 3, stroke_color=color,
                      fill_color=color, fill_opacity=opacity).move_to([c[0] + s * cx, c[1] + s * cy, 0])
        g.add(DashedVMobject(r, num_dashes=30) if dashed else r)
    return g


def heat(z, colour=(0.51, 0.76, 0.40)):
    """A likelihood image: black to colour (and on to white at the peak), flipped for display."""
    z = np.clip(z, 0, 1)[::-1]
    c = np.array(colour)
    img = (np.clip(z[..., None] * 1.6, 0, 1) * c + np.clip(z[..., None] * 1.6 - 1, 0, 1) * (1 - c)) * 255
    return ImageMobject(img.astype(np.uint8))


READ_BASE, READ_WPS = 1.2, 2.6  # a caption stays up at least this long: s + words / (words per second)


def read_time(text):
    return READ_BASE + len(re.sub(r"\\[a-zA-Z]+|[{}$^_\\]", " ", text).split()) / READ_WPS


def sdf_cup_np(p):
    """The toy cup's signed distance at points p (k, 2): the least over its boxes (hook_explainer_data.sdf_cup)."""
    boxes = np.load(D / "toy_cup.npz")["boxes"]
    out = []
    for cx, cy, hx, hy in boxes:
        q = np.abs(p - np.array([cx, cy])) - np.array([hx, hy])
        out.append(np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(np.max(q, axis=-1), 0))
    return np.min(out, axis=0)


class CaptionMixin:
    """A subtitle line at the bottom (the explainer has no voice-over). Each caption stays up until it can be read
    (read_time) before the next replaces it; beat() holds the picture still after a key idea."""
    cap = None

    def hold(self):
        if self.cap is not None:
            left = self.cap_need - (self.time - self.cap_t)
            if left > 0.05:
                self.wait(left)

    def beat(self, t=1.6):
        self.wait(t)

    def say(self, text, wait=2.5, size=32):
        self.hold()
        new = Tex(r"\parbox{14cm}{\centering " + text + "}", font_size=size).move_to([0, -3.45, 0])
        if isinstance(self, ThreeDScene):
            self.add_fixed_in_frame_mobjects(new)
        if self.cap is None:
            self.play(FadeIn(new, shift=0.1 * UP), run_time=0.6)
        else:
            self.play(FadeOut(self.cap, shift=0.1 * UP), FadeIn(new, shift=0.1 * UP), run_time=0.6)
        self.cap, self.cap_t, self.cap_need = new, self.time, read_time(text)
        if wait > 0:
            self.wait(wait)

    def clear_cap(self):
        self.hold()
        if self.cap is not None:
            self.play(FadeOut(self.cap), run_time=0.4)
            self.cap = None


class Captioned(CaptionMixin, Scene):
    pass


class Captioned3D(CaptionMixin, ThreeDScene):
    pass


# ---------------------------------------------------------------- 1. the title
class Title(Scene):
    def construct(self):
        t = Tex(r"\textbf{Hooking an eyelet, blind}", font_size=76)
        sub = Tex(r"contact manifolds, reinforcement learning, and estimation by touch", font_size=36,
                  color=GREY_A).next_to(t, DOWN, buff=0.4)
        self.play(Write(t), run_time=1.6)
        self.play(FadeIn(sub, shift=0.2 * UP))
        ideas = VGroup(Tex(r"1.\ learn to move along contact", font_size=34, color=HOOK),
                       Tex(r"2.\ find the eyelet by touch", font_size=34, color=GHOST)).arrange(DOWN, buff=0.25)
        ideas.next_to(sub, DOWN, buff=0.8)
        self.play(LaggedStart(*[FadeIn(i, shift=0.2 * RIGHT) for i in ideas], lag_ratio=0.5))
        self.wait(3.2)
        self.play(FadeOut(VGroup(t, sub, ideas)))


# ---------------------------------------------------------------- 2. configuration space
class ConfigSpace(Captioned):
    def construct(self):
        title = Tex(r"\textbf{A pose is a point}", font_size=50).to_edge(UP, buff=0.4)
        q = MathTex(r"q", r"=", r"(x,\;y,\;z,", r"\;\theta_x,\;\theta_y,\;\theta_z)", font_size=64)
        b1, b2 = Brace(q[2], DOWN), Brace(q[3], DOWN)
        l1, l2 = b1.get_tex(r"\text{position}"), b2.get_tex(r"\text{orientation}")
        self.play(Write(title))
        self.play(Write(q))
        self.play(GrowFromCenter(b1), FadeIn(l1), GrowFromCenter(b2), FadeIn(l2))
        self.say(r"The hook's pose is six numbers: a single point in a six-dimensional \emph{configuration space}.", 3)
        self.play(FadeOut(VGroup(q, b1, b2, l1, l2)))
        self.say(r"Six dimensions are hard to draw, so start in two: a disk sliding beside a square.", 2)
        a, r = 0.6, 0.25
        lw, lc = Tex("workspace", font_size=34, color=GREY_B), Tex("configuration space", font_size=34, color=GREY_B)
        lw.move_to(LEFT_C + 2.55 * UP)
        lc.move_to(RIGHT_C + 2.55 * UP)
        plane = NumberPlane(x_range=[-2, 2, 0.5], y_range=[-1.9, 1.9, 0.5], x_length=4 * S, y_length=3.8 * S,
                            background_line_style={"stroke_color": GREY_E, "stroke_width": 1},
                            axis_config={"stroke_color": GREY_D, "stroke_width": 1.5}).move_to(RIGHT_C)
        xl = MathTex("x", font_size=30, color=GREY_B).next_to(plane, RIGHT, buff=0.1).shift(0.0 * UP)
        yl = MathTex("y", font_size=30, color=GREY_B).next_to(plane, UP, buff=0.05)
        sq = Square(side_length=2 * a * S, fill_color=EYE, fill_opacity=0.9, stroke_width=0).move_to(LEFT_C)
        t = ValueTracker(0)

        def free(u):  # a free loop around the square
            return np.array([1.45 * np.cos(2 * np.pi * u + 0.6), 1.25 * np.sin(2 * np.pi * u + 0.6)])

        disk = always_redraw(lambda: Circle(radius=r * S, fill_color=HOOK, fill_opacity=1, stroke_width=0).move_to(
            p3(LEFT_C, free(t.get_value()))[0]))
        dot = always_redraw(lambda: Dot(p3(RIGHT_C, free(t.get_value()))[0], color=HOOK, radius=0.07))
        self.play(FadeIn(lw), FadeIn(lc), FadeIn(sq), Create(plane), FadeIn(xl), FadeIn(yl))
        self.add(disk, dot)
        trace = TracedPath(dot.get_center, stroke_color=HOOK, stroke_width=2, stroke_opacity=0.5)
        self.add(trace)
        self.play(t.animate.set_value(0.75), run_time=3.5, rate_func=linear)
        self.say(r"Every disk position is one point on the right. The positions where the disk would overlap the "
                 r"square fill a region: the \emph{C-obstacle}.", 0.5)
        cob = RoundedRectangle(width=2 * (a + r) * S, height=2 * (a + r) * S, corner_radius=r * S, fill_color=EYE,
                               fill_opacity=0.25, stroke_width=0).move_to(RIGHT_C)
        ghost = sq.copy()
        self.play(ghost.animate.move_to(RIGHT_C).set_fill(opacity=0.25), run_time=1.2)
        self.play(ReplacementTransform(ghost, cob), run_time=1.2)
        self.beat(2.2)
        self.say(r"Its boundary is the \emph{contact manifold}: every pose in which the disk just touches the square.",
                 0.3)
        edge = RoundedRectangle(width=2 * (a + r) * S, height=2 * (a + r) * S, corner_radius=r * S, stroke_color=MAN,
                                stroke_width=5).move_to(RIGHT_C)
        self.play(Create(edge), run_time=1.6)
        self.beat()
        trace.clear_updaters()
        self.play(FadeOut(trace))
        # slide along the contact
        u = ValueTracker(0)
        edge_w = edge.copy().move_to(LEFT_C).set_opacity(0)
        disk.clear_updaters()
        dot.clear_updaters()
        disk.add_updater(lambda m: m.move_to(edge_w.point_from_proportion(u.get_value() % 1)))
        dot.add_updater(lambda m: m.move_to(edge.point_from_proportion(u.get_value() % 1)))
        self.play(disk.animate.move_to(edge_w.point_from_proportion(0)), dot.animate.move_to(edge.point_from_proportion(0)),
                  run_time=0.8)
        self.say(r"Slide the disk along the square, and its point rides the manifold.", 0)
        self.play(u.animate.set_value(1), run_time=4.5, rate_func=linear)
        self.wait(0.8)
        self.clear_cap()
        self.play(*[FadeOut(m) for m in self.mobjects])


# ---------------------------------------------------------------- 3. rotation: slices and their stack
class RodSlices(Captioned):
    def construct(self):
        z = np.load(D / "toy_rod.npz")
        n = len([k for k in z.files if k.startswith("slice")])
        sl = [resample(z[f"slice_{k:02d}"]) for k in range(n)]
        th = np.array([float(z[f"theta_{k:02d}"]) for k in range(n)])
        a = 0.6
        title = Tex(r"\textbf{Add a turn}", font_size=50).to_edge(UP, buff=0.4)
        self.play(Write(title))
        sq = Square(side_length=2 * a * S, fill_color=EYE, fill_opacity=0.9, stroke_width=0).move_to(LEFT_C)
        sq_r = sq.copy().move_to(RIGHT_C).set_fill(opacity=0.25)
        t = ValueTracker(0.0)
        centre = np.array([1.25, 0.95])

        def contour(v):
            k = v / np.pi * n
            i, f = int(np.floor(k)) % n, k - np.floor(k)
            return (1 - f) * sl[i] + f * sl[(i + 1) % n]

        rod = always_redraw(lambda: Line(*p3(LEFT_C, centre + 0.6 * np.array([[-1, 0], [1, 0]]) @
                                             np.array([[np.cos(t.get_value()), np.sin(t.get_value())],
                                                       [-np.sin(t.get_value()), np.cos(t.get_value())]])),
                                         stroke_color=HOOK, stroke_width=12))
        shape = always_redraw(lambda: polyline(p3(RIGHT_C, contour(t.get_value())), MAN, 4, closed=True))
        dot = Dot(p3(RIGHT_C, centre)[0], color=HOOK, radius=0.07)
        lab = always_redraw(lambda: MathTex(rf"\theta = {np.degrees(t.get_value()) % 180:5.1f}^\circ", font_size=36,
                                            color=GREY_A).move_to(RIGHT_C + 2.45 * UP))
        self.play(FadeIn(sq), FadeIn(sq_r), FadeIn(rod), FadeIn(dot))
        self.add(shape, lab)
        self.say(r"Now let the robot be a rod that can turn. At each angle $\theta$, the poses that touch the square "
                 r"trace a different outline.", 0)
        self.play(t.animate.set_value(np.pi), run_time=7, rate_func=smooth)
        self.beat()
        self.clear_cap()
        self.play(*[FadeOut(m) for m in self.mobjects])


class RodStack(Captioned3D):
    def construct(self):
        z = np.load(D / "toy_rod.npz")
        n = len([k for k in z.files if k.startswith("slice")])
        self.set_camera_orientation(phi=68 * DEGREES, theta=-50 * DEGREES, zoom=0.9)
        axes = ThreeDAxes(x_range=[-2, 2, 1], y_range=[-2, 2, 1], z_range=[0, 3.2, 1], x_length=5, y_length=5,
                          z_length=4.2, axis_config={"stroke_color": GREY_D, "stroke_width": 1.5})
        labels = VGroup(axes.get_x_axis_label(MathTex("x")), axes.get_y_axis_label(MathTex("y")),
                        axes.get_z_axis_label(MathTex(r"\theta")))
        self.add(axes, labels)
        self.set_camera_orientation(phi=68 * DEGREES, theta=-50 * DEGREES, zoom=0.78,
                                    frame_center=axes.c2p(0, 0, 1.5) + 0.4 * OUT)  # the stack's middle, raised for the caption
        self.say(r"Stack the outlines along $\theta$: in $(x,\,y,\,\theta)$ the contact manifold is a twisted "
                 r"surface.", 0)
        curves = VGroup()
        for k in range(0, n):
            c = z[f"slice_{k:02d}"]
            zz = np.full(len(c), 3.0 * k / (n - 1))  # theta 0..pi drawn on the axis' 0..3
            pts = np.c_[1.25 * c, zz]
            v = VMobject(stroke_width=2.2, stroke_color=interpolate_color(ManimColor(EYE), ManimColor(MAN), k / (n - 1)))
            v.set_points_as_corners(axes.c2p(*pts.T).T if False else
                                    np.array([axes.c2p(*p) for p in pts[::3]]))
            curves.add(v)
        self.play(LaggedStart(*[Create(c) for c in curves], lag_ratio=0.08), run_time=5)
        self.begin_ambient_camera_rotation(rate=0.18)
        self.beat(4.0)
        self.say(r"The hook has six coordinates, so its contact manifold is a 5-D surface in 6-D. We cannot draw it, "
                 r"but we can sample it.", 0)
        self.clear_cap()
        self.stop_ambient_camera_rotation()
        self.play(FadeOut(curves), FadeOut(axes), FadeOut(labels))


# ---------------------------------------------------------------- 4. separation and strata
class Separation(Captioned):
    def construct(self):
        cup = np.load(D / "toy_cup.npz")
        title = Tex(r"\textbf{The separation function}", font_size=50).to_edge(UP, buff=0.4)
        self.play(Write(title))
        defs = MathTex(r"s(q)", r"=", r"\text{signed distance between the hook at } q \text{ and the eyelet}",
                       font_size=40).shift(1.6 * UP)
        cases = VGroup(MathTex(r"s(q) > 0", r"\quad\text{free}", font_size=38, color=PART),
                       MathTex(r"s(q) = 0", r"\quad\text{in contact}", font_size=38, color=MAN),
                       MathTex(r"s(q) < 0", r"\quad\text{penetrating}", font_size=38, color=TOUCH)
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.25).next_to(defs, DOWN, buff=0.5)
        M = MathTex(r"\mathcal{M} = \{\, q \;:\; s(q) = 0 \,\}", font_size=48, color=MAN).next_to(cases, DOWN, buff=0.5)
        self.play(Write(defs))
        self.play(LaggedStart(*[FadeIn(c, shift=0.2 * RIGHT) for c in cases], lag_ratio=0.4))
        self.play(Write(M))
        self.say(r"The contact manifold is the zero set of $s$: the boundary between free and forbidden.", 2.5)
        self.play(FadeOut(VGroup(defs, cases)), M.animate.scale(0.7).to_corner(UR, buff=0.45),
                  title.animate.to_corner(UL, buff=0.45))
        boxes = cup["boxes"]
        cw = cup_mobject(LEFT_C, boxes)
        lw = Tex("a cup, and the disk", font_size=32, color=GREY_B).move_to(LEFT_C + 2.6 * UP)
        lc = Tex("level sets of $s$", font_size=32, color=GREY_B).move_to(RIGHT_C + 2.6 * UP)
        ghost = cup_mobject(RIGHT_C, boxes, opacity=0.2)
        disk = Circle(radius=float(cup["r"]) * S, fill_color=HOOK, fill_opacity=1, stroke_width=0).move_to(
            p3(LEFT_C, [1.45, 1.6])[0])
        self.play(FadeIn(cw), FadeIn(lw), FadeIn(lc), FadeIn(ghost), FadeIn(disk))
        levels = VGroup()
        for k, v in enumerate(cup["level_values"]):
            col = TOUCH if v < 0 else interpolate_color(ManimColor(GREY_B), ManimColor(GREY_E), k / 4)
            levels.add(polyline(p3(RIGHT_C, cup[f"level_{k}"]), col, 2))
        zero = polyline(p3(RIGHT_C, cup["outline"]), MAN, 5, closed=True)
        self.play(LaggedStart(*[Create(l) for l in levels], lag_ratio=0.25), run_time=2.5)
        self.play(Create(zero), run_time=1.5)
        self.beat()
        self.say(r"Each curve is a level set of $s$; the yellow one, $s = 0$, is the manifold.", 2)
        o = cup["outline"]
        arrows = VGroup()
        for i in np.linspace(0, len(o) - 1, 14, endpoint=False).astype(int):
            tng = o[(i + 3) % len(o)] - o[i - 3]
            nrm = np.array([tng[1], -tng[0]]) / (np.linalg.norm(tng) + 1e-9)
            if (np.linalg.norm(o[i] + 0.05 * nrm) < np.linalg.norm(o[i] - 0.05 * nrm)) and abs(o[i][0]) > 0.6:
                nrm = -nrm
            a0 = p3(RIGHT_C, o[i])[0]
            arrows.add(Arrow(a0, a0 + 0.55 * np.r_[nrm, 0], buff=0, color=PART, stroke_width=4,
                             max_tip_length_to_length_ratio=0.3))
        grad = MathTex(r"\nabla s", font_size=40, color=PART).move_to(RIGHT_C + 2.0 * RIGHT + 1.8 * UP)
        self.play(LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.1), FadeIn(grad))
        self.say(r"Its gradient $\nabla s$ is perpendicular to the manifold: the contact normal, the direction a "
                 r"contact can push.", 3)
        self.clear_cap()
        self.play(*[FadeOut(m) for m in self.mobjects])


def piece_points(lab, k):
    """The indices of piece k along the closed outline, in order (a piece may wrap past the start)."""
    idx = np.flatnonzero(lab == k)
    gap = np.flatnonzero(np.diff(idx) > 1)
    return np.r_[idx[gap[0] + 1:], idx[:gap[0] + 1]] if len(gap) else idx


class Strata(Captioned):
    """The manifold's pieces are contact modes: which feature of the cup the disk touches. Their dimensions (free 2-D,
    one contact 1-D, two contacts 0-D), the hook's numbers, and why a two-contact corner holds."""

    def construct(self):
        cup = np.load(D / "toy_cup.npz")
        o, lab, names, kinds = cup["outline"], cup["labels"], cup["names"], cup["kinds"]
        cps, nrm, R = cup["contact_pts"], cup["normals"], float(cup["r"])
        nm, n = int(cup["n_modes"]), len(o)
        n_corner = int(np.sum(kinds == "corner"))
        title = Tex(r"\textbf{Contact modes: one piece per way of touching}", font_size=46).to_edge(UP, buff=0.4)
        self.play(Write(title))
        lw = Tex("workspace", font_size=32, color=GREY_B).move_to(LEFT_C + 2.6 * UP)
        lc = Tex("configuration space", font_size=32, color=GREY_B).move_to(RIGHT_C + 2.6 * UP)
        cw = cup_mobject(LEFT_C, cup["boxes"], opacity=0.75)
        ghost = cup_mobject(RIGHT_C, cup["boxes"], opacity=0.15)
        cols = [MODE_COLOURS[k % len(MODE_COLOURS)] for k in range(nm)]
        pieces = VGroup(*[polyline(p3(RIGHT_C, o[piece_points(lab, k)]), cols[k], 6) for k in range(nm)])
        feats = VGroup()
        for k in range(nm):  # the feature on the cup each piece touches: a face (a segment) or a corner (a dot)
            c = cps[piece_points(lab, k)]
            if kinds[k] == "corner":
                feats.add(Dot(p3(LEFT_C, c.mean(0))[0], radius=0.11, color=cols[k]))
            else:
                feats.add(polyline(p3(LEFT_C, c), cols[k], 10))
        feats.set_opacity(0)
        pieces.set_stroke(opacity=0.3)
        labels = VGroup(*[Tex(str(names[k]), font_size=34, color=cols[k]).move_to(1.95 * UP) for k in range(nm)])
        labels.set_opacity(0)
        self.play(FadeIn(lw), FadeIn(lc), FadeIn(cw), FadeIn(ghost), Create(pieces), run_time=1.5)
        self.add(feats, labels)
        u = ValueTracker(0.0)

        def idx():
            return int(np.clip(round(u.get_value() * (n - 1)), 0, n - 1))

        def light(_):
            k = lab[idx()]
            for j in range(nm):
                on = j == k
                pieces[j].set_stroke(width=9 if on else 6, opacity=1.0 if on else 0.3)
                feats[j].set_opacity(1.0 if on else 0.0)
                labels[j].set_opacity(1.0 if on else 0.0)

        pieces.add_updater(light)
        disk = always_redraw(lambda: Circle(radius=R * S, fill_color=HOOK, fill_opacity=0.9, stroke_width=0).move_to(
            p3(LEFT_C, o[idx()])[0]))
        touch = always_redraw(lambda: Dot(p3(LEFT_C, cps[idx()])[0], radius=0.06, color=WHITE))
        normal = always_redraw(lambda: Arrow(p3(LEFT_C, cps[idx()])[0], p3(LEFT_C, cps[idx()] + 0.62 * nrm[idx()])[0],
                                             buff=0, color=PART, stroke_width=5, max_tip_length_to_length_ratio=0.3))
        here = always_redraw(lambda: Dot(p3(RIGHT_C, o[idx()])[0], radius=0.08, color=WHITE))
        self.add(disk, normal, touch, here)
        self.say(r"Slide the disk once around the cup. What it touches changes as it goes: a face, a corner, the next "
                 r"face. Each piece of the manifold is one \emph{contact mode}.", 0)
        self.play(u.animate.set_value(0.5), run_time=10, rate_func=linear)
        self.say(r"On a face the contact normal (green) stays fixed and the disk moves in a straight line; around a "
                 r"corner the normal turns with it. Each mode has its own rules of motion.", 0)
        self.play(u.animate.set_value(1.0), run_time=10, rate_func=linear)
        pieces.clear_updaters()
        self.play(FadeOut(disk), FadeOut(normal), FadeOut(touch), FadeOut(here), FadeOut(labels),
                  pieces.animate.set_stroke(width=7, opacity=1.0), feats.animate.set_opacity(1.0))
        self.say(rf"This cup has {nm} one-contact modes: {nm - n_corner} faces and {n_corner} corners.", 0)
        self.beat()

        # dimensions: free 2-D, one contact 1-D, two contacts 0-D
        self.play(FadeOut(feats), pieces.animate.set_stroke(opacity=0.35))
        fpt = p3(RIGHT_C, [-1.75, 0.55])[0]  # free space left of the cup's manifold
        free_dot = Dot(fpt, radius=0.08, color=WHITE)
        free_arr = VGroup(*[Arrow(fpt, fpt + 0.5 * d, buff=0.08, color=WHITE, stroke_width=4,
                                  max_tip_length_to_length_ratio=0.35) for d in (UP, DOWN, LEFT, RIGHT)])
        free_l = Tex(r"free: 2-D", font_size=30).next_to(free_arr, LEFT, buff=0.12)
        k_floor = int([k for k in range(nm) if names[k] == "floor"][0])
        floor = o[piece_points(lab, k_floor)]
        mid = floor[len(floor) // 2]
        on_dot = Dot(p3(RIGHT_C, mid)[0], radius=0.08, color=WHITE)
        on_arr = DoubleArrow(p3(RIGHT_C, mid - [0.33, 0])[0], p3(RIGHT_C, mid + [0.33, 0])[0], buff=0, color=WHITE,
                             stroke_width=4, max_tip_length_to_length_ratio=0.2)
        on_l = Tex(r"one contact: 1-D", font_size=30).next_to(on_arr, UP, buff=0.12)
        self.play(pieces[k_floor].animate.set_stroke(opacity=1.0, width=9))
        two = VGroup(*[Dot(p3(RIGHT_C, q)[0], radius=0.1, color=WHITE) for q in cup["two_contact"]])
        two_l = Tex(r"two contacts: 0-D", font_size=30).next_to(two, DOWN, buff=0.75)
        two_lines = VGroup(*[Line(two_l.get_top(), d.get_center(), buff=0.12, stroke_width=2, color=GREY_B)
                             for d in two])
        self.say(r"Count the ways to move without losing a contact: in free space two, on one contact one, at two "
                 r"contacts none. Each contact takes away one dimension.", 0)
        self.play(FadeIn(free_dot), LaggedStart(*[GrowArrow(a) for a in free_arr], lag_ratio=0.15), FadeIn(free_l))
        self.beat(1.0)
        self.play(FadeIn(on_dot), GrowFromCenter(on_arr), FadeIn(on_l))
        self.beat(1.0)
        self.play(FadeIn(two, scale=0.5), Create(two_lines), FadeIn(two_l))
        self.beat()

        # the hook's numbers
        Jm = json.loads((D / "modes.json").read_text())
        share = Jm["contacts_per_pose"]
        self.play(*[FadeOut(m) for m in (free_dot, free_arr, free_l, on_dot, on_arr, on_l, two, two_lines, two_l, lw,
                                          lc, cw, ghost, pieces)])
        rows = [("contacts", "mode dimension", r"share of the 1.35 M sampled contact poses")]
        rows += [(str(k), f"{6 - k}-D", rf"{100 * share[str(k)]:.{1 if share[str(k)] > 0.01 else 2}f}\%")
                 for k in (1, 2, 3)]
        table = VGroup(*[VGroup(*[Tex(c, font_size=34 if i else 30, color=GREY_B if i == 0 else WHITE)
                                  for c in r]) for i, r in enumerate(rows)])
        xs_ = [-4.2, -1.6, 2.6]
        for i, r in enumerate(table):
            for j, c in enumerate(r):
                c.move_to([xs_[j], 1.2 - 0.75 * i, 0])
        rule = Line([-5.3, 0.82, 0], [5.3, 0.82, 0], stroke_width=1.5, color=GREY_D)
        hook6 = MathTex(r"\text{the hook: } \dim = 6 - (\text{number of contacts})", font_size=40).move_to(2.15 * UP)
        self.play(Write(hook6))
        self.play(FadeIn(table[0]), Create(rule))
        self.play(LaggedStart(*[FadeIn(r, shift=0.2 * UP) for r in table[1:]], lag_ratio=0.5), run_time=2)
        self.say(r"The hook has six dimensions, so one contact leaves a 5-D mode and two contacts a 4-D one. Each extra "
                 r"contact makes a mode thinner, so random samples rarely land on it.", 0)
        self.beat()
        self.say(r"Most of the hook's 85 modes are one-contact modes. They differ in which part of the hook touches "
                 r"which part of the loop, and in how the hook is threaded through it.", 0)
        self.clear_cap()
        self.play(FadeOut(table), FadeOut(rule), FadeOut(hook6))

        # why a two-contact corner holds (the toy's goal)
        sc_ = 1.9
        cz = np.array([-0.45, -0.15])  # the left two-contact point, the toy's seat
        ctr = ORIGIN + 0.3 * DOWN

        def Z(p):
            return ctr + sc_ * np.r_[np.asarray(p) - cz, 0]

        zoom = VGroup(*[Rectangle(width=2 * hx * sc_, height=2 * hy * sc_, fill_color=EYE, fill_opacity=0.85,
                                  stroke_width=0).move_to(Z([cx, cy])) for cx, cy, hx, hy in cup["boxes"]])
        disk = Circle(radius=R * sc_, fill_color=HOOK, fill_opacity=0.95, stroke_width=0).move_to(Z(cz))
        n_floor = Arrow(Z([cz[0], -0.4]), Z([cz[0], -0.4 + 0.75]), buff=0, color=PART, stroke_width=6)
        n_wall = Arrow(Z([-0.7, cz[1]]), Z([-0.7 + 0.75, cz[1]]), buff=0, color=PART, stroke_width=6)
        self.play(FadeIn(zoom), FadeIn(disk))
        self.play(GrowArrow(n_floor), GrowArrow(n_wall))
        self.say(r"Back in the toy: at a two-contact point the floor and the wall can each push back. Press the disk "
                 r"anywhere into the corner and the two contacts cancel the push: it stays put.", 0)
        for ang in (200, 225, 250):
            d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang)), 0])
            push = Arrow(Z(cz) - 1.35 * d, Z(cz) - 0.5 * d, buff=0, color=HOOK, stroke_width=7)
            self.play(GrowArrow(push), run_time=0.7)
            self.play(Wiggle(disk, scale_value=1.04, rotation_angle=0.01), run_time=0.6)
            self.play(FadeOut(push), run_time=0.3)
        self.say(r"Push away from the floor and it slides up the wall: that push is outside what the corner can hold. "
                 r"A corner is a forgiving goal; the policy still has to get there.", 0)
        d = np.array([np.cos(np.radians(150)), np.sin(np.radians(150)), 0])
        push = Arrow(Z(cz) - 1.35 * d, Z(cz) - 0.5 * d, buff=0, color=HOOK, stroke_width=7)
        self.play(GrowArrow(push), run_time=0.7)
        self.play(VGroup(disk, push).animate.shift(1.3 * UP), FadeOut(n_floor), run_time=1.4)
        self.beat()
        self.clear_cap()
        self.play(*[FadeOut(m) for m in self.mobjects])


class ModeGraph(Captioned):
    """The hook's 85 contact modes as a graph (rows: mode changes to the seat; colour: threading), and a reference
    assembly path through it, each mode shown at its most central pose with where it touches."""

    THREAD = {0: ("not threaded", GREY_B), 1: ("tip threaded", HOOK), 2: ("crook threaded", EYE),
              3: ("tip and crook threaded", PART), 4: ("shaft threaded", "#B189C6")}

    def construct(self):
        J = json.loads((D / "modes.json").read_text())
        modes = {m["mode"]: m for m in J["modes"]}
        route, rl = J["route"], J["route_labels"]
        title = Tex(r"\textbf{The hook's 85 contact modes}", font_size=50).to_edge(UP, buff=0.35)
        self.play(Write(title))
        x0, x1, y_seat, dy = -5.7, 1.1, -2.6, 0.56
        row_of = {m: (8 if v["hops"] < 0 else v["hops"]) for m, v in modes.items()}
        pos, smax = {}, max(v["samples"] for v in modes.values())
        for r in range(9):
            ms = [m for m in modes if row_of[m] == r]
            ms.sort(key=lambda m: (-modes[m]["side"], modes[m]["threading"], -modes[m]["samples"]))
            gaps = [0.0] + [0.28 if modes[a]["side"] != modes[b]["side"] else 0.0 for a, b in zip(ms, ms[1:])]
            xs = np.cumsum([0.0] + [0.28] * (len(ms) - 1)) + np.cumsum(gaps)
            xs = xs - xs.mean() + 0.5 * (x0 + x1)
            for m, x in zip(ms, xs):
                pos[m] = np.array([x, y_seat + dy * r, 0.0])
        edges = VGroup(*[Line(pos[a], pos[b], stroke_width=1.2, color=GREY_D, stroke_opacity=0.55)
                         for a, b, _ in J["edges"]])
        nodes = {m: Dot(pos[m], radius=0.045 + 0.1 * np.sqrt(modes[m]["samples"] / smax),
                        color=self.THREAD[modes[m]["threading"]][1]) for m in modes}
        rowlab = VGroup(*[Tex("seat" if r == 0 else ("none" if r == 8 else str(r)), font_size=24, color=GREY_B)
                          .move_to([-6.55, y_seat + dy * r, 0]) for r in range(9)])
        rowhead = Tex(r"changes\\to the seat", font_size=22, color=GREY_B).next_to(rowlab, UP, buff=0.15).to_edge(
            LEFT, buff=0.2)
        legend = VGroup(*[VGroup(Dot(radius=0.07, color=c), Tex(t, font_size=24, color=GREY_A)).arrange(RIGHT, buff=0.12)
                          for _, (t, c) in sorted(self.THREAD.items())]).arrange(RIGHT, buff=0.35)
        legend.next_to(title, DOWN, buff=0.22)
        self.play(LaggedStart(*[FadeIn(VGroup(*[nodes[m] for m in modes if row_of[m] == r]), shift=0.1 * UP)
                                for r in range(9)], lag_ratio=0.25), FadeIn(rowlab), FadeIn(rowhead), run_time=3)
        self.play(Create(edges), run_time=2)
        self.bring_to_front(*nodes.values())
        self.say(r"Each dot is one of the hook's 85 contact modes, sized by how many of the 1.35 million contact poses "
                 r"fall in it. Lines join modes the hook can slide between.", 0)
        self.beat()
        self.play(FadeIn(legend))
        self.say(r"Rows count the mode changes left to the seat. Colour is how the hook is threaded through the loop: "
                 r"threading is topology, so it splits modes that touch in the same place.", 0)
        self.beat()

        # the reference route, mode by mode, with where each one touches
        self.say(r"A reference assembly path reaches the seat through nine modes. Red: where it touches the loop; "
                 r"yellow: where on the hook.", 0)
        card_c = np.array([4.35, 0.15, 0])
        frame = Rectangle(width=4.6, height=3.45, stroke_color=GREY_D, stroke_width=2).move_to(card_c)
        self.play(Create(frame))
        card = l1 = l2 = None
        path = VGroup()
        ring = Circle(radius=0.2, stroke_color=MAN, stroke_width=4).move_to(pos[route[0]])
        for i, m in enumerate(route):
            new = ImageMobject(str(D / f"cards/mode_{m:02d}.png")).set_width(4.6).move_to(card_c)
            a, b = rl[str(m)]
            n1 = Tex(a, font_size=32, color=MAN if m == J["goal"] else WHITE).next_to(frame, DOWN, buff=0.2)
            n2 = Tex(b, font_size=26, color=GREY_B).next_to(n1, DOWN, buff=0.12)
            step = Tex(f"{i + 1} / {len(route)}", font_size=24, color=GREY_B).next_to(frame, UP, buff=0.12).align_to(
                frame, RIGHT)
            anims = [FadeIn(new), FadeIn(n1), FadeIn(n2)]
            if card is not None:
                anims += [FadeOut(card), FadeOut(l1), FadeOut(l2), FadeOut(stepm)]
            if i == 0:
                anims.append(Create(ring))
            else:
                seg = Line(pos[route[i - 1]], pos[m], stroke_width=6, color=MAN)
                path.add(seg)
                anims += [Create(seg), ring.animate.move_to(pos[m])]
            self.play(*anims, FadeIn(step), run_time=0.9)
            self.bring_to_front(*[nodes[k] for k in route[:i + 1]], ring)
            card, l1, l2, stepm = new, n1, n2, step
            self.wait(1.9)
        self.beat()
        self.say(r"The policy never sees these labels. It finds its own way through them, rewarded by the distance "
                 r"still to go.", 0)
        self.beat()
        self.clear_cap()
        self.play(*[FadeOut(m) for m in self.mobjects])


class AssemblyPath(Captioned):
    def construct(self):
        cup = np.load(D / "toy_cup.npz")
        o, lab, path = cup["outline"], cup["labels"], cup["path"]
        title = Tex(r"\textbf{Assembly is a path along contact}", font_size=50).to_edge(UP, buff=0.4)
        self.play(Write(title))
        cw = cup_mobject(LEFT_C, cup["boxes"])
        ghost = cup_mobject(RIGHT_C, cup["boxes"], opacity=0.15)
        pieces = VGroup()
        cuts = np.flatnonzero(np.diff(np.r_[lab, lab[0]]) != 0)
        for s0, s1 in zip(np.r_[0, cuts + 1], np.r_[cuts + 1, len(o)]):
            seg = o[s0:s1 + 1] if s1 < len(o) else np.vstack([o[s0:], o[:1]])
            pieces.add(polyline(p3(RIGHT_C, seg), MODE_COLOURS[lab[s0] % len(MODE_COLOURS)], 6).set_opacity(0.55))
        self.play(FadeIn(cw), FadeIn(ghost), FadeIn(pieces))
        t = ValueTracker(0)
        n = len(path)

        def at(v):
            k = min(v * (n - 1), n - 1.0001)
            i, f = int(k), k - int(k)
            return (1 - f) * path[i] + f * path[i + 1]

        disk = always_redraw(lambda: Circle(radius=float(cup["r"]) * S, fill_color=HOOK, fill_opacity=1,
                                            stroke_width=0).move_to(p3(LEFT_C, at(t.get_value()))[0]))
        dot = always_redraw(lambda: Dot(p3(RIGHT_C, at(t.get_value()))[0], color=WHITE, radius=0.08))
        trace = TracedPath(dot.get_center, stroke_color=WHITE, stroke_width=4)
        self.add(disk, dot, trace)
        self.say(r"Assembling means getting from outside to that corner. The path lands on the manifold and slides "
                 r"along it, through one contact mode after another.", 0)
        self.play(t.animate.set_value(1), run_time=7, rate_func=smooth)
        star = Star(n=5, outer_radius=0.22, color=MAN, fill_opacity=1).move_to(p3(RIGHT_C, cup["seat"])[0])
        self.play(FadeIn(star, scale=0.5))
        self.beat()
        self.say(r"Which modes to slide through, and when to push or let go, is what the policy has to learn.", 2.5)
        self.clear_cap()
        self.play(*[FadeOut(m) for m in self.mobjects])


# ---------------------------------------------------------------- 5. idea 1: RL
class RLFormulation(Captioned):
    def construct(self):
        title = Tex(r"\textbf{Idea 1: learn to move along contact}", font_size=50, color=HOOK).to_edge(UP, buff=0.4)
        self.play(Write(title))
        layers = [4, 6, 6, 3]
        net = VGroup()
        cols = []
        for j, k in enumerate(layers):
            col = VGroup(*[Circle(radius=0.11, stroke_color=GREY_B, stroke_width=2) for _ in range(k)]).arrange(
                DOWN, buff=0.18).move_to([-1.5 + j * 1.0, 0.6, 0])
            cols.append(col)
            net.add(col)
        edges = VGroup(*[Line(a.get_center(), b.get_center(), stroke_width=0.6, stroke_color=GREY_D)
                         for c0, c1 in zip(cols, cols[1:]) for a in c0 for b in c1])
        obs = MathTex(r"o_t", font_size=44).next_to(cols[0], LEFT, buff=0.5)
        act = MathTex(r"a_t", font_size=44).next_to(cols[-1], RIGHT, buff=0.5)
        pi = MathTex(r"\pi_\phi", font_size=40, color=HOOK).next_to(net, UP, buff=0.25)
        self.play(FadeIn(edges), FadeIn(net), Write(obs), Write(act), Write(pi))
        expl = VGroup(MathTex(r"o_t", r":\ \text{hook pose relative to the believed eyelet, and the measured force}",
                              font_size=32),
                      MathTex(r"a_t", r"=\Delta q:\ \text{a small motion, up to } 4\,\text{mm},\ 10^\circ"
                                      r"\ \text{per step}", font_size=32),
                      MathTex(r"a_t \sim \pi_\phi(\,\cdot \mid o_t)", r":\ \text{a neural network policy}",
                              font_size=32)).arrange(DOWN, aligned_edge=LEFT, buff=0.22).shift(1.9 * DOWN)
        self.play(LaggedStart(*[FadeIn(e, shift=0.2 * UP) for e in expl], lag_ratio=0.4), run_time=2)
        self.wait(2.5)
        self.play(FadeOut(VGroup(net, edges, obs, act, pi, expl)))
        r_eq = MathTex(r"r_t", r"=", r"\Phi(q_{t+1}) - \Phi(q_t)", r"- c", r"\qquad \Phi(q) = -\,d(q)/\kappa",
                       font_size=48).shift(1.7 * UP)
        bonus = MathTex(r"+\;R_\text{success}\ \text{when it declares done while seated}", font_size=34,
                        color=GREY_A).next_to(r_eq, DOWN, buff=0.3)
        self.play(Write(r_eq))
        self.play(FadeIn(bonus))
        self.beat()
        self.say(r"The reward is progress along $d(q)$, the distance still to go along reference assembly paths, plus "
                 r"a bonus for finishing.", 2.5)
        self.say(r"Why not plain distance to the goal? A policy rewarded that way learns to park beside the loop: "
                 r"close, but not threaded.", 1.5)
        # linking: a loop and a hook curve, beside and through
        loop = Ellipse(width=1.4, height=2.0, stroke_color=EYE, stroke_width=7).shift(1.0 * DOWN + 2.6 * LEFT)
        hook_beside = VMobject(stroke_color=HOOK, stroke_width=7).set_points_smoothly(
            [[-0.9, 0.2, 0], [-0.9, -1.2, 0], [-0.4, -1.9, 0], [0.1, -1.4, 0], [0.1, -1.0, 0]]).shift(0.5 * LEFT)
        lk0 = MathTex(r"\mathrm{Lk} = 0", font_size=40).next_to(VGroup(loop, hook_beside), DOWN, buff=0.3)
        loop2 = loop.copy().shift(5.2 * RIGHT)
        through = VMobject(stroke_color=HOOK, stroke_width=7).set_points_smoothly(
            [[2.6, 0.4, 0], [2.6, -0.9, 0], [3.0, -1.6, 0], [3.5, -1.2, 0], [3.5, -0.7, 0]])
        gap = Rectangle(width=0.22, height=0.32, fill_color=config.background_color, fill_opacity=1,
                        stroke_width=0).move_to(loop2.point_from_proportion(0.03))
        lk1 = MathTex(r"\mathrm{Lk} = 1", font_size=40).next_to(VGroup(loop2, through), DOWN, buff=0.3)
        self.play(FadeOut(VGroup(r_eq, bonus)))
        self.play(Create(loop), Create(hook_beside), Write(lk0))
        self.play(Create(loop2), Create(through), FadeIn(gap), Write(lk1))
        gauss = MathTex(r"\mathrm{Lk} = \frac{1}{4\pi}\oint\!\!\oint \frac{(\mathbf{r}_1-\mathbf{r}_2)\cdot"
                        r"(d\mathbf{r}_1\times d\mathbf{r}_2)}{\lvert\mathbf{r}_1-\mathbf{r}_2\rvert^3}", font_size=40)
        gauss.move_to(1.85 * UP)
        self.play(Write(gauss))
        self.beat()
        self.say(r"The Gauss linking integral counts how many times the hook's wire winds through the loop. "
                 r"$d(q)$ charges for the wrong linking number: it measures topology, not just distance.", 3.5)
        self.play(FadeOut(VGroup(loop, hook_beside, lk0, loop2, through, gap, lk1, gauss)))
        # the curriculum: start near the goal, then further out
        cup = np.load(D / "toy_cup.npz")
        c0 = ORIGIN + 0.6 * DOWN
        cw = cup_mobject(c0, cup["boxes"], opacity=0.85)
        seat = p3(c0, cup["seat"])[0]
        self.play(FadeIn(cw))
        shells = VGroup(*[Circle(radius=rad, stroke_color=HOOK, stroke_width=3, stroke_opacity=0.9 - 0.12 * k,
                                 fill_color=HOOK, fill_opacity=0.06).move_to(seat)
                          for k, rad in enumerate([0.15, 0.35, 0.65, 1.05, 1.6, 2.3])])
        self.say(r"A curriculum keeps it learnable: episodes start a few millimetres (of distance to go) from the "
                 r"goal, then further out each time 80\% of them succeed.", 0)
        self.play(LaggedStart(*[Create(s) for s in shells], lag_ratio=0.5), run_time=4)
        self.wait(1)
        ppo = Tex(r"PPO $\cdot$ 336 parallel simulations $\cdot$ 10.8 M steps $\cdot$ 14 minutes", font_size=36,
                  color=GREY_A).next_to(title, DOWN, buff=0.35)
        self.play(FadeIn(ppo))
        self.beat(2.5)
        self.clear_cap()
        self.play(*[FadeOut(m) for m in self.mobjects])


class LearningCurve(Captioned):
    def construct(self):
        R = real()
        its, succ = np.array(R["iterations"]), np.array(R["success"])
        keep = its <= 300
        ax = Axes(x_range=[0, 300, 50], y_range=[0, 1, 0.25], x_length=10, y_length=4.2, tips=False,
                  axis_config={"stroke_color": GREY_C, "include_numbers": True, "font_size": 26},
                  y_axis_config={"decimal_number_config": {"num_decimal_places": 2}}).shift(0.7 * UP)
        xl = Tex("training iteration", font_size=30, color=GREY_B).next_to(ax.x_axis, DOWN, buff=0.45)
        yl = Tex(r"success on 64 random starts", font_size=30, color=GREY_B).rotate(PI / 2).next_to(ax.y_axis, LEFT,
                                                                                                   buff=0.5)
        self.play(Create(ax), FadeIn(xl), FadeIn(yl))
        curve = VMobject(stroke_color=PART, stroke_width=5).set_points_as_corners(
            [ax.c2p(i, s) for i, s in zip(its[keep], succ[keep])])
        lv = np.array(R["levels"])
        lv = lv[lv[:, 0] <= 300]
        step = []
        for (i0, l0), (i1, _) in zip(lv[:-1], lv[1:]):
            step += [ax.c2p(i0, l0 / 11 * 0.999), ax.c2p(i1, l0 / 11 * 0.999)]
        cur = VMobject(stroke_color=MAN, stroke_width=3, stroke_opacity=0.8).set_points_as_corners(step)
        self.say(r"Success on 64 random starts as training goes on (green). The untrained network never succeeds; "
                 r"by iteration 170 every start is solved.", 0)
        self.play(Create(curve), run_time=4, rate_func=linear)
        self.beat(2.0)
        cl = Tex(r"curriculum level", font_size=28, color=MAN).next_to(ax.c2p(170, 0.45), RIGHT, buff=0.3)
        l0 = Tex("level 0", font_size=24, color=MAN).next_to(ax.c2p(0, 0), UP, buff=0.12).shift(0.5 * RIGHT)
        l11 = Tex("level 11: the full task", font_size=24, color=MAN).next_to(ax.c2p(205, 0.88), RIGHT, buff=0.1)
        self.play(Create(cur), FadeIn(cl), FadeIn(l0), FadeIn(l11), run_time=2)
        self.say(r"The curriculum (yellow) held its easiest level until iteration 136: the hard starts were "
                 r"learned from the 10\% of episodes that begin on the full task.", 3)
        self.clear_cap()
        self.play(*[FadeOut(m) for m in self.mobjects])


# ---------------------------------------------------------------- 6. idea 2: estimation by touch
class BlindProblem(Captioned):
    def construct(self):
        title = Tex(r"\textbf{Idea 2: find the eyelet by touch}", font_size=50, color=GHOST).to_edge(UP, buff=0.4)
        self.play(Write(title))
        self.say(r"On a real robot the eyelet's pose is only known roughly, here to within 30 mm and 30$^\circ$. "
                 r"There is no camera.", 2)
        g = MathTex(r"g \in SE(3)", r"\quad\text{the eyelet's pose: unknown}", font_size=42).shift(1.4 * UP)
        h = MathTex(r"\mathcal{D} = \{h_1, \dots, h_n\}", r"\quad\text{hook poses at contact: known from the joints}",
                    font_size=42).next_to(g, DOWN, buff=0.45)
        self.play(Write(g))
        self.play(Write(h))
        self.say(r"What the robot does know: where its own hook was each time it felt contact.", 1.5)
        key = MathTex(r"s(h_i;\, g) = 0", r"\qquad \text{for every contact } i", font_size=54, color=MAN).next_to(
            h, DOWN, buff=0.7)
        box = SurroundingRectangle(key, color=MAN, buff=0.25, corner_radius=0.1)
        self.play(Write(key), Create(box))
        self.beat()
        self.say(r"Each contact is an equation: the eyelet must sit exactly where the hook just touched it.", 3)
        self.clear_cap()
        self.play(*[FadeOut(m) for m in self.mobjects])


class TouchPoints(Captioned):
    """Touches are points on the real cup's contact manifold; free poses are points off it. Estimation slides the known
    manifold (the cup's shape is known, its offset g is not) to fit the touches and stay clear of the free poses."""

    def construct(self):
        cup = np.load(D / "toy_cup.npz")
        z = np.load(D / "toy_estimation.npz")
        boxes, R, outline = cup["boxes"], float(cup["r"]), cup["outline"]  # outline: the manifold at offset 0
        gt, ga, prior = z["g_true"], z["g_alt"], float(z["prior"])
        pos, obs, contact = z["pos"], z["obs"], z["contact"]
        n = len(pos)
        i_touch = np.flatnonzero(contact)
        i_c0, i_c1 = int(i_touch[0]), int(i_touch[-1])
        i_bend = int(np.argmin(np.linalg.norm(pos - np.array([-0.72, -0.75]), axis=1)))  # the path turns up the side
        SL, SR = 1.15, 1.05
        cL = LEFT_C - SL * np.array([-0.04, 0.42, 0])  # the workspace's content centred in the left half

        def L3(p):
            return p3(cL, p, SL)

        def R3(p):
            return p3(RIGHT_C, p, SR)

        title = Tex(r"\textbf{Every touch is a point}", font_size=50).to_edge(UP, buff=0.4)
        self.play(Write(title))
        lw = Tex("workspace", font_size=32, color=GREY_B).move_to(LEFT_C + 2.6 * UP)
        lc = Tex(r"candidate offsets $g$", font_size=32, color=GREY_B).move_to(RIGHT_C + 2.6 * UP)
        belief = cup_mobject(cL, boxes, color=GHOST, opacity=0.22, s=SL)
        truth = cup_mobject(cL + SL * np.r_[gt, 0], boxes, color=EYE, opacity=0.0, s=SL, dashed=True)
        pb = Square(side_length=2 * prior * SR, stroke_color=GREY_C, stroke_width=2).move_to(RIGHT_C)
        pb_l = Tex("prior: every offset in this box", font_size=26, color=GREY_C).next_to(pb, DOWN, buff=0.12)
        o_dot = Dot(RIGHT_C, radius=0.06, color=GHOST)
        o_lab = Tex("the belief", font_size=24, color=GHOST).next_to(o_dot, DOWN, buff=0.1)
        self.play(FadeIn(lw), FadeIn(lc), FadeIn(belief), Create(truth), Create(pb), FadeIn(pb_l), FadeIn(o_dot),
                  FadeIn(o_lab))
        self.say(r"The robot believes the cup is here (green). The real cup (dashed) is somewhere else, and the robot "
                 r"cannot see it.", 0.5)

        # the exploration: grey dots where the disk touched nothing, red where it felt contact
        k = ValueTracker(0.0)

        def at(v):
            i = int(np.clip(np.floor(v), 0, n - 2))
            f = float(np.clip(v - i, 0, 1))
            return (1 - f) * pos[i] + f * pos[i + 1]

        drawn = np.flatnonzero(contact | (np.arange(n) % 2 == 0))  # every touch; every other free pose (all are scored)
        dots = VGroup(*[Dot(L3(obs[i])[0], radius=0.06 if contact[i] else 0.035,
                            color=TOUCH if contact[i] else GREY_B) for i in drawn])
        dots.set_opacity(0)

        def show(m):
            kk = k.get_value()
            for i, d in zip(drawn, m):
                d.set_opacity(1.0 if i <= kk else 0.0)

        dots.add_updater(show)
        disk = always_redraw(lambda: Circle(radius=R * SL, fill_color=HOOK, fill_opacity=0.85, stroke_width=0).move_to(
            L3(at(k.get_value()))[0]))
        self.add(dots, disk)
        self.say(r"It explores, blind. Each grey dot is a \emph{free pose}: the disk was there and touched nothing.", 0)
        self.play(k.animate.set_value(i_bend), run_time=4.5, rate_func=linear)
        self.say(r"Where it believed the cup's wall was, it found nothing.", 0)
        self.play(k.animate.set_value(i_c0 - 1), run_time=4.0, rate_func=linear)
        self.play(k.animate.set_value(i_c0), run_time=0.5, rate_func=linear)
        ring = Circle(radius=0.16, stroke_color=TOUCH, stroke_width=3).move_to(L3(obs[i_c0])[0])
        self.play(Create(ring), run_time=0.5)
        self.say(r"When it feels contact, it records one point: the disk's centre, which it knows from its joints.", 0)
        self.beat()
        self.play(FadeOut(ring), k.animate.set_value(i_c1), run_time=3.5, rate_func=linear)
        self.say(r"Sliding, the touches line up into a curve: a piece of the real cup's contact manifold.", 0)
        true_man = DashedVMobject(polyline(L3(outline + gt), MAN, 3, closed=True), num_dashes=110)
        self.play(Create(true_man), run_time=2.0)
        self.beat()
        self.play(FadeOut(true_man), k.animate.set_value(n - 1), FadeOut(disk), run_time=1.2)
        dots.clear_updaters()

        # estimation: slide the known manifold to fit the touches
        gx, gy = ValueTracker(0.0), ValueTracker(0.0)
        touches = obs[contact]

        def g():
            return np.array([gx.get_value(), gy.get_value()])

        cand_cup = always_redraw(lambda: cup_mobject(cL + SL * np.r_[g(), 0], boxes, color=WHITE, opacity=0.10, s=SL))
        cand_man = always_redraw(lambda: polyline(L3(outline + g()), MAN, 4, closed=True))

        def misfits():
            o = outline + g()
            near = o[np.argmin(((touches[:, None] - o[None]) ** 2).sum(-1), axis=1)]
            return VGroup(*[Line(L3(a)[0], L3(b)[0], stroke_color=TOUCH, stroke_width=3)
                            for a, b in zip(touches, near) if np.linalg.norm(a - b) > 0.01])

        res = always_redraw(misfits)
        probe = always_redraw(lambda: Dot(R3(g())[0], radius=0.07, color=WHITE))
        trail = TracedPath(probe.get_center, stroke_color=WHITE, stroke_width=2, stroke_opacity=0.6)
        self.say(r"The cup's shape is known, so its manifold is too; only the offset $g$ is not. Slide that manifold "
                 r"until it runs through every touch. Red: the misfits.", 0)
        self.play(FadeIn(cand_cup), Create(cand_man), FadeIn(probe))
        self.add(res, trail)
        self.bring_to_front(dots)
        self.beat()
        self.play(gx.animate.set_value(gt[0]), gy.animate.set_value(gt[1]), run_time=4.0, rate_func=smooth)
        self.beat()

        # the score of every placement: one touch fits a band of them, each new touch narrows it
        lt = z["ll_touch_cum"]

        def hm(L):
            return heat(np.exp(L - L.max()) ** 0.5).set_width(2 * prior * SR).move_to(RIGHT_C)

        self.say(r"Each point on the right is one placement $g$, scored by how well its manifold fits the touches. One "
                 r"touch fits a whole band of placements; each new touch narrows it.", 0)
        trail.clear_updaters()
        self.play(FadeOut(trail), FadeOut(o_lab), run_time=0.4)
        im = hm(lt[0])
        hl = Circle(radius=0.13, stroke_color=WHITE, stroke_width=3).move_to(L3(touches[0])[0])
        self.play(FadeIn(im), Create(hl), run_time=0.8)
        self.bring_to_front(probe)
        self.wait(1.2)
        for j in range(1, len(lt)):
            nim = hm(lt[j])
            self.play(FadeOut(im), FadeIn(nim), hl.animate.move_to(L3(touches[j])[0]), run_time=0.45)
            im = nim
            self.bring_to_front(probe)
        self.play(FadeOut(hl))
        self.beat()
        self.play(gx.animate.set_value(ga[0]), gy.animate.set_value(ga[1]), run_time=4.0, rate_func=smooth)
        self.say(r"But this placement fits just as well: the touches cannot tell the top of the left wall from the top "
                 r"of the right one.", 0)
        self.beat()

        # free poses rule it out
        free = obs[drawn[~contact[drawn]]]  # the drawn free poses
        bad = free[(sdf_cup_np(free - ga) - R) < 0]
        xs = VGroup(*[VGroup(Line(L3(f)[0] + 0.07 * (UL), L3(f)[0] + 0.07 * (DR), stroke_color=TOUCH, stroke_width=4),
                             Line(L3(f)[0] + 0.07 * (UR), L3(f)[0] + 0.07 * (DL), stroke_color=TOUCH, stroke_width=4))
                      for f in bad])
        self.say(r"Free poses can. This placement would put the cup's bottom where the disk moved freely, so it is "
                 r"ruled out.", 0)
        self.play(LaggedStart(*[Create(x) for x in xs], lag_ratio=0.05), run_time=1.5)
        full = hm(lt[-1] + z["ll_free"])
        self.play(FadeOut(im), FadeIn(full), run_time=1.2)
        self.bring_to_front(probe)
        self.beat()
        self.play(FadeOut(xs), gx.animate.set_value(gt[0]), gy.animate.set_value(gt[1]), run_time=3.5, rate_func=smooth)
        star = Star(n=5, outer_radius=0.2, color=WHITE, fill_opacity=0, stroke_width=3).move_to(R3(gt)[0])
        solid = cup_mobject(cL + SL * np.r_[gt, 0], boxes, color=EYE, opacity=0.85, s=SL)
        self.play(FadeIn(solid), FadeIn(star, scale=0.5))
        self.say(r"One placement is left, and it is the real cup.", 0)
        self.beat()

        # the posterior, in two kinds of factor
        self.play(FadeOut(lw), FadeOut(lc))
        bayes = MathTex(r"p(g \mid \mathcal{D}) \;\propto\; p(g)", r"\prod_{\text{touches } i} "
                        r"e^{-s(h_i;\,g)^2 / 2\sigma^2}", r"\;\prod_{\text{free poses } j} "
                        r"\mathbf{1}\!\left[\, s(f_j;\,g) > 0 \,\right]", font_size=38).move_to(2.45 * UP)
        bayes[1].set_color(TOUCH)
        bayes[2].set_color(GREY_A)
        self.play(Write(bayes), run_time=2.0)
        self.say(r"Touches pull the cup's manifold onto them, $s = 0$; free poses push it away from everywhere the disk "
                 r"has been, $s > 0$.", 0)
        self.beat()
        self.say(r"The hook run shown later scores the touches only. On the real robot, adding the free poses fixed one "
                 r"of 14 replayed trials and kept another from a confident wrong answer.", 0)
        self.clear_cap()
        self.play(*[FadeOut(m) for m in self.mobjects])


class NeedleSMC(Captioned):
    def construct(self):
        z = np.load(D / "toy_estimation.npz")
        prior, betas, parts, gt = float(z["prior"]), z["betas"], z["particles"], z["g_true"]
        title = Tex(r"\textbf{A needle in a six-dimensional haystack}", font_size=50).to_edge(UP, buff=0.4)
        self.play(Write(title))
        rng = np.random.default_rng(0)
        box = Square(side_length=5.0, stroke_color=GREY_C, stroke_width=2).shift(0.3 * DOWN)
        pts = PMobject(stroke_width=3)
        pts.add_points(np.c_[rng.uniform(-2.5, 2.5, (2500, 2)), np.zeros(2500)] + box.get_center(), color=GREY_B)
        sliver = Ellipse(width=0.55, height=0.035, color=MAN, fill_opacity=1, stroke_width=0).rotate(0.6).move_to(
            box.get_center() + np.array([0.4, -0.3, 0]))
        self.play(Create(box), FadeIn(pts))
        self.play(FadeIn(sliver))
        self.say(r"For the real hook: six unknowns, contact noise of 0.05 mm against a 30 mm prior. The posterior "
                 r"fills about $10^{-10}$ of the prior's volume.", 1)
        self.say(r"Random guesses essentially never land in it, so a plain particle filter starves.", 2)
        self.play(FadeOut(Group(box, pts, sliver)))
        temper = MathTex(r"p_\beta(g) \;\propto\; p(g)\, L(g)^{\beta}", r"\qquad \beta: 0 \to 1",
                         font_size=48).move_to(2.15 * UP)
        self.play(Write(temper))
        self.beat()
        self.say(r"Tempering builds a bridge: start from the prior ($\beta = 0$) and sharpen the likelihood a little "
                 r"at a time.", 1)
        c = LEFT_C + 0.35 * RIGHT + 0.05 * UP
        sc = 1.05
        L = z["ll_touch_cum"][-1] + z["ll_free"]  # touches and free poses
        frame = Square(side_length=2 * prior * sc, stroke_color=GREY_C, stroke_width=2).move_to(c)

        def img(beta):
            return heat(np.exp(beta * (L - L.max())) ** 0.5).set_width(2 * prior * sc).move_to(c)

        def cloud(x):
            p = PMobject(stroke_width=4)
            p.add_points(p3(c, x, sc), color=PART)
            return p

        steps = VGroup(Tex(r"1.\ \textbf{reweight} each guess by $L^{\Delta\beta}$", font_size=30),
                       Tex(r"2.\ \textbf{resample}: copy the guesses that fit,", font_size=30),
                       Tex(r"\quad drop the rest", font_size=30),
                       Tex(r"3.\ \textbf{move}: jitter the copies (Metropolis)", font_size=30),
                       Tex(r"repeat until $\beta = 1$", font_size=30, color=GREY_B)
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.26).move_to(RIGHT_C + 0.55 * RIGHT + 0.3 * UP)
        bval = MathTex(r"\beta = 0", font_size=40, color=MAN).next_to(frame, DOWN, buff=0.15)
        im = img(0.0)
        cl = cloud(parts[0])
        self.play(Create(frame), FadeIn(im), FadeIn(cl), FadeIn(bval))
        self.play(LaggedStart(*[FadeIn(s_, shift=0.2 * RIGHT) for s_ in steps], lag_ratio=0.35), run_time=2)
        self.say(r"Each stage reweights, resamples and moves 500 guesses; the cloud flows into the posterior.", 0)
        star = Star(n=5, outer_radius=0.2, color=WHITE, fill_opacity=0, stroke_width=3).move_to(p3(c, gt, sc)[0])
        for k in range(1, len(betas)):
            nb = MathTex(rf"\beta = {betas[k]:.3g}", font_size=40, color=MAN).next_to(frame, DOWN, buff=0.15)
            self.play(FadeOut(im), FadeIn(im := img(float(betas[k]))), Transform(cl, cloud(parts[k])),
                      Transform(bval, nb), run_time=1.3)
            self.bring_to_front(cl)
            self.wait(0.4)
        self.play(FadeIn(star, scale=0.5))
        self.beat()
        self.say(r"On the hook: 4,096 guesses in six dimensions, each scored against every contact with the exact CAD "
                 r"contact model on the GPU.", 2.5)
        self.clear_cap()
        self.play(*[FadeOut(m) for m in self.mobjects])


class RealErrors(Captioned):
    def construct(self):
        R = real()
        n, e = np.array(R["est_checks"], float), np.array(R["est_errors"])
        title = Tex(r"\textbf{The real estimate, contact by contact}", font_size=50).to_edge(UP, buff=0.4)
        self.play(Write(title))
        axes = []
        for j, (name, unit, col, top) in enumerate((("position error", "mm", EYE, 50), ("rotation error", "deg", MAN, 40))):
            ax = Axes(x_range=[np.log10(8), np.log10(500), 1], y_range=[0, top, top / 2], x_length=5.4, y_length=3.2,
                      tips=False, axis_config={"stroke_color": GREY_C},
                      y_axis_config={"include_numbers": True, "font_size": 24}).move_to(
                [-3.4 + 6.8 * j, 0.1, 0])
            for xt in (10, 30, 100, 300):
                ax.add(MathTex(str(xt), font_size=24, color=GREY_B).next_to(ax.c2p(np.log10(xt), 0), DOWN, buff=0.15))
            lab = Tex(f"{name} ({unit})", font_size=30, color=col).next_to(ax, UP, buff=0.15)
            xl = Tex("contact samples (log scale)", font_size=26, color=GREY_B).next_to(ax, DOWN, buff=0.55)
            pr = DashedLine(ax.c2p(np.log10(8), R["est_prior"][j]), ax.c2p(np.log10(500), R["est_prior"][j]),
                            stroke_color=GREY_B, stroke_width=2)
            prl = Tex("belief before touching", font_size=22, color=GREY_B).next_to(pr, UP, buff=0.05).align_to(pr, RIGHT)
            line = VMobject(stroke_color=col, stroke_width=5).set_points_as_corners(
                [ax.c2p(np.log10(a), min(b, top)) for a, b in zip(n, e[:, j])])
            dots = VGroup(*[Dot(ax.c2p(np.log10(a), min(b, top)), color=col, radius=0.06) for a, b in zip(n, e[:, j])])
            axes.append((ax, lab, xl, pr, prl, line, dots))
        for ax, lab, xl, pr, prl, line, dots in axes:
            self.play(Create(ax), FadeIn(lab), FadeIn(xl), Create(pr), FadeIn(prl), run_time=0.8)
        for ax, lab, xl, pr, prl, line, dots in axes:
            self.play(Create(line), LaggedStart(*[FadeIn(d) for d in dots], lag_ratio=0.2), run_time=2)
        self.say(rf"Position locks in after about 20 contacts. Rotation tightens slowly, to "
                 rf"{e[-1, 1]:.1f}$^\circ$ after {int(n[-1])} samples; position ends at {e[-1, 0]:.1f} mm.", 3.5)
        self.clear_cap()
        self.play(*[FadeOut(m) for m in self.mobjects])


class RingSymmetry(Captioned3D):
    def construct(self):
        self.set_camera_orientation(phi=75 * DEGREES, theta=20 * DEGREES, zoom=1.0)  # facing the ring
        ring = Torus(major_radius=1.25, minor_radius=0.26, resolution=(36, 18)).set_color(EYE).set_opacity(0.95)
        ring.rotate(PI / 2, axis=UP)  # the ring in the y-z plane; its axis along x
        stem = Cylinder(radius=0.24, height=2.1, direction=OUT, resolution=(18, 4)).set_color(EYE).set_opacity(0.95)
        stem.move_to([0, 0, -1.25 - 1.05 + 0.1])
        eyelet = VGroup(ring, stem).shift(0.6 * OUT)
        centre = np.array([0.0, 0.0, 0.6])  # the ring's centre: the eyelet turns about the ring's own axis
        title = Tex(r"\textbf{Why rotation is the last to lock in}", font_size=50).to_edge(UP, buff=0.4)
        self.add_fixed_in_frame_mobjects(title)
        self.play(FadeIn(title), FadeIn(eyelet))
        self.say(r"The eyelet's loop is almost a ring, and a ring spun about its own axis is the same ring.", 0)
        on_ring = Dot3D(centre + np.array([0.12, 0, 1.25 + 0.26]), radius=0.09, color=TOUCH)
        on_stem = Dot3D(np.array([0.12, 0.25, -1.2]), radius=0.09, color=TOUCH)
        legend = VGroup(VGroup(Dot(color=TOUCH, radius=0.08), Tex("a touch on the ring: still touching", font_size=28)
                               ).arrange(RIGHT, buff=0.2),
                        VGroup(Dot(color=TOUCH, radius=0.08), Tex("a touch on the stem: contact lost", font_size=28)
                               ).arrange(RIGHT, buff=0.2)).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        legend.to_corner(UR, buff=0.6).shift(0.7 * DOWN)
        self.add_fixed_in_frame_mobjects(legend[0])
        self.play(FadeIn(on_ring), FadeIn(legend[0]))
        for ang in (30, -60, 30):
            self.play(Rotate(eyelet, angle=ang * DEGREES, axis=RIGHT, about_point=centre), run_time=1.5)
        self.add_fixed_in_frame_mobjects(legend[1])
        self.play(FadeIn(on_stem), FadeIn(legend[1]))
        self.say(r"Contacts on the ring cannot see that rotation; only the stem breaks the symmetry. Per 3$^\circ$ "
                 r"of turn the ring's surface moves about 0.01 mm, the stem 0.18 mm.", 0)
        for ang in (25, -25, 25, -25):
            self.play(Rotate(eyelet, angle=ang * DEGREES, axis=RIGHT, about_point=centre), run_time=1.5)
            self.wait(0.6)
        self.say(r"So rotation is the last thing the estimate pins down.", 0)
        self.clear_cap()
        self.play(*[FadeOut(m) for m in (eyelet, on_ring, on_stem, title, legend)])


class Closing(Scene):
    def construct(self):
        R = real()
        t = Tex(r"\textbf{One manifold, two ideas}", font_size=64)
        a = VGroup(Tex(r"\textbf{RL} learns to move along the contact manifold", font_size=36, color=HOOK),
                   Tex(rf"from random actions to {R['final_eval'][0]:,} / {R['final_eval'][1]:,} random starts "
                       rf"in {R['minutes']:.0f} minutes of training", font_size=30, color=GREY_A),
                   Tex(r"\textbf{Estimation} uses its geometry to find the eyelet, blind", font_size=36, color=GHOST),
                   Tex(rf"at $\pm$30 mm and $\pm$30$^\circ$, one estimate from touch lifts success from "
                       rf"{R['rlest_no_update']:.0f}\% to {R['rlest_smc']:.0f}\%", font_size=30, color=GREY_A))
        a.arrange(DOWN, buff=0.28)
        a[2].shift(0.25 * DOWN)
        a[3].shift(0.25 * DOWN)
        g = VGroup(t, a).arrange(DOWN, buff=0.7)
        credits = Tex(r"\mbox{PPO $\cdot$ curriculum $\cdot$ sequential Monte Carlo $\cdot$ MuJoCo $\cdot$ NVIDIA Warp "
                      r"$\cdot$ Manim}", font_size=24, color=GREY_B).to_edge(DOWN, buff=0.5)
        self.play(Write(t))
        self.play(LaggedStart(*[FadeIn(x, shift=0.15 * UP) for x in a], lag_ratio=0.35), run_time=2.5)
        self.play(FadeIn(credits))
        self.wait(6)
        self.play(FadeOut(VGroup(g, credits)))
