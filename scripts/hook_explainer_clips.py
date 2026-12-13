#!/usr/bin/env python3
"""The simulation clips of the 3Blue1Brown-style explainer, in its look (hook_rl_collage_video's scene with theme
"3b1b", text in Latin Modern to match the Manim scenes' LaTeX), and the explainer cut from them and the Manim scenes
(hook_explainer_manim.py).

    modes    the hook's 85 contact modes for the Manim mode-graph scene: names, sides, threading, sizes, hops to the
             seat, the passages between them and a reference assembly route (OUT/data/modes.json), and a picture of
             each route and gallery mode at its most central pose with where it touches (OUT/data/cards/, and
             OUT/data/mode_patches.npz for the gallery): red on the loop, yellow on the hook (contact witness points
             of up to 300 of its poses, from strata/contacts.npz), seen from the angle that shows the most of both
    clips    hero, the contact-pose cloud, the mode gallery, the training milestones, the estimation episode, and the
             same policy with two beliefs, to OUT/clips/*.mp4 (run modes first: the gallery draws its patches)
    assemble the clips and the rendered Manim scenes in story order, to OUT/hook_explainer.mp4

    python scripts/hook_explainer_clips.py modes --out DIR
    python scripts/hook_explainer_clips.py clips --out DIR
    python scripts/hook_explainer_clips.py assemble --out DIR --manim DIR/manim_hd/videos/hook_explainer_manim/1080p30
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import hook_rl_collage_video as V

RUN = Path("/media/rp/Elements1/abhay_ws/contact-sampling/hook_rl/run_20261106_collage")
LM = "/usr/share/texmf/fonts/opentype/public/lm/lmroman10-{}.otf"
BG = (12, 13, 16)  # the Manim scenes' background, #0C0D10
GOLD, BLUE, GREEN, RED, YELLOW, GREY = (240, 172, 95), (88, 196, 221), (131, 193, 103), (252, 98, 85), (255, 255, 0), \
    (160, 165, 175)
W, H, FPS = V.W, V.H, V.FPS
ORDER = ["clip:hero", "Title", "ConfigSpace", "RodSlices", "RodStack", "clip:cloud", "Separation", "Strata",
         "AssemblyPath", "clip:gallery", "ModeGraph", "RLFormulation", "clip:training", "LearningCurve", "BlindProblem", "TouchPoints",
         "NeedleSMC", "clip:estimation", "RealErrors", "RingSymmetry", "clip:compare", "Closing"]
ROUTE = [29, 8, 32, 37, 34, 48, 41, 15, 39]  # the max-separation reference trajectory's mode runs to the seat
ROUTE_LABELS = {29: ("tip in front of or on the loop", "loop centre · not threaded"),
                8: ("tip in front of the loop", "right half · not threaded"),
                32: ("shaft on top of the loop", "loop centre · not threaded"),
                37: ("shaft on top of the loop", "loop centre · tip threaded"),
                34: ("tip underneath the loop", "loop centre · tip threaded"),
                48: ("tip underneath the loop", "loop centre · tip and crook threaded"),
                41: ("tip underneath the loop", "loop centre · crook threaded"),
                15: ("crook underneath the loop", "right half · crook threaded"),
                39: ("crook underneath the loop: seated", "loop centre · crook threaded · the goal")}
PATCH_RED, PATCH_YELLOW = (1.0, 0.25, 0.22, 1.0), (1.0, 0.95, 0.15, 1.0)
HOOK_ALPHA = 0.6  # the mode pictures' hook, see-through so the loop's patch under it shows
_fonts = {}


def lm(size, style="regular"):
    if (size, style) not in _fonts:
        _fonts[(size, style)] = ImageFont.truetype(LM.format(style), size)
    return _fonts[(size, style)]


def ease(x):
    return V.ease(x)


class Writer:
    """An mp4 of 1920x1080 frames, faded in from and out to the background; only the last fade_out frames are held."""

    def __init__(self, path, fade_in=12, fade_out=12):
        self.p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                                   f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf",
                                   "17", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
        self.path, self.fade_in, self.fade_out = path, fade_in, fade_out
        self.held, self.n = [], 0
        self.bg = np.array(BG, np.float32)

    def _write(self, f, k):
        if k < 1:
            f = (self.bg + (f.astype(np.float32) - self.bg) * ease(k)).astype(np.uint8)
        self.p.stdin.write(f.tobytes())

    def add(self, img):
        self.held.append((self.n, np.ascontiguousarray(np.asarray(img), np.uint8)))
        self.n += 1
        if len(self.held) > self.fade_out:
            i, f = self.held.pop(0)
            self._write(f, min(1.0, (i + 1) / self.fade_in))

    def close(self, fade_in=None, fade_out=None):
        for j, (i, f) in enumerate(self.held):
            self._write(f, min(1.0, (i + 1) / self.fade_in, (len(self.held) - j) / self.fade_out))
        self.p.stdin.close()
        self.p.wait()
        print(f"wrote {self.path}: {self.n / FPS:.1f} s", flush=True)


class Clips:
    def __init__(self, out):
        V.BG, V.GREEN, V.RED = BG, GREEN, RED  # the grid's outcome marks and the cloud's background
        self.v = V.Video(RUN, RUN / "video", [0, 50, 100, 170, 1000], RUN / "eval_1000/summary.json")
        self.v.scene = V.Scene("3b1b")
        fin = self.v.roll[self.v.last]
        self.v.cams = [self.v.scene.tile_camera(fin["traj"][0, i]) for i in self.v.order]
        self.v.cache = {}
        self.est = dict(np.load(RUN / "video/estimation/estimation_case010.npz"))
        self.md = dict(np.load(RUN / "video/manifold.npz"))
        self.out = out / "clips"
        self.out.mkdir(parents=True, exist_ok=True)

    def text(self, dr, xy, s, size, colour=(236, 236, 236), style="regular", anchor="la"):
        dr.text(xy, s, fill=colour, font=lm(size, style), anchor=anchor)

    def hero(self):
        v, w = self.v, Writer(self.out / "hero.mp4", fade_in=20)
        fin = v.roll[v.last]
        i = v.order[V.HERO_SLOT]
        t_end = fin["end"][i] * V.DT
        cam1 = v.cams[V.HERO_SLOT]
        slow = 0.4
        for f in range(int(((t_end + 0.3) / slow + 0.8) * FPS)):
            tv = f / FPS
            u = ease(tv / ((t_end + 0.3) / slow))
            cam = V.cam_like(cam1, azimuth=cam1.azimuth - 55 * (1 - u), elevation=cam1.elevation + 12 * (1 - u),
                             distance=cam1.distance * (0.55 + 0.45 * u),
                             lookat=(1 - u) * np.array([0.0, 0.0, -0.004]) + u * np.asarray(cam1.lookat))
            w.add(v.scene.render(V.interp(fin["traj"][:, i], min(tv * slow, t_end + 0.3)), cam, W, H))
        w.close()

    def cloud(self):
        v, w = self.v, Writer(self.out / "cloud.mp4")
        sc = v.scene
        sc.pose(np.r_[0, 0, 0, 1.0, 0, 0, 0])
        ey = V.surface_points(sc.m, sc.d, sc.eyelet_geom, 60000)
        cl = V.Cloud(self.md, ey[ey[:, 2] > -32])
        fin = v.roll[v.last]
        i = v.order[V.HERO_SLOT]
        path = np.array([V.interp(fin["traj"][:, i], t)[:3] for t in np.linspace(0, fin["end"][i] * V.DT, 240)])
        import colorsys
        dur = 12.0
        for f in range(int(dur * FPS)):
            tv = f / FPS
            reveal = ease((tv - 2.0) / 5.0)
            img = cl.render(15 + 70 * tv / dur, -24 - 6 * np.sin(np.pi * tv / dur), 112.0, (-14.0, 0.0, -4.0), W, H,
                            path=path[:max(2, int(reveal * len(path)))] if reveal > 0 else None)
            fr = Image.fromarray(img)
            dr = ImageDraw.Draw(fr)
            self.text(dr, (90, 70), f"{self.md['n_total'] / 1e6:.2f} million poses where the hook just touches the eyelet",
                      44, style="bold")
            self.text(dr, (90, 128), "sampled on the GPU with the exact CAD contact model, drawn at the hook's position "
                                     "and coloured by contact mode", 30, GREY)
            y = H - 170
            for side, label in ((1, "touching the loop's left half"), (-1, "its right half"), (0, "the centre strip")):
                h0, h1 = V.SIDE_HUES[side]
                for j in range(6):
                    rgb = colorsys.hsv_to_rgb((h0 + (h1 - h0) * j / 5) / 360, 0.72, 1.0)
                    dr.rectangle([90 + j * 17, y + 8, 90 + j * 17 + 13, y + 21], fill=tuple(int(255 * c) for c in rgb))
                self.text(dr, (205, y), label, 28)
                y += 38
            if reveal > 0:
                self.text(dr, (W - 90, H - 94), "white: the trained policy's path, sliding into the seated mode", 28,
                          anchor="ra")
            w.add(fr)
        w.close()

    def gallery(self):
        v, w = self.v, Writer(self.out / "gallery.mp4")
        from scipy.spatial.transform import Rotation
        cols, tw, th, gap = 4, 404, 303, 26
        x0, y0 = (W - (cols * tw + (cols - 1) * gap)) // 2, 200
        tiles = []
        pz = np.load(self.out.parent / "data/mode_patches.npz")
        for m, *_ in V.GALLERY:
            p, (az, el) = pz[f"pose_{m}"], pz[f"view_{m}"]
            img = v.scene.render(p, v.scene.contact_camera(p, tw / th, az, el), 2 * tw, 2 * th, shadows=False,
                                 dots=patch_dots(pz[f"eye_{m}"], pz[f"hook_{m}"]), hook_alpha=HOOK_ALPHA)
            tiles.append(np.asarray(Image.fromarray(img).resize((tw, th), Image.LANCZOS)).astype(np.float32))
        for f in range(int(9.5 * FPS)):
            tv = f / FPS
            fr = Image.new("RGB", (W, H), BG)
            dr = ImageDraw.Draw(fr)
            self.text(dr, (W / 2, 70), f"Eight of the {int(self.md['n_modes'])} contact modes", 50, style="bold",
                      anchor="ma")
            self.text(dr, (W / 2, 138), "where each one touches: red on the loop, yellow on the hook", 30, GREY,
                      anchor="ma")
            arr = np.asarray(fr).astype(np.float32).copy()
            shown = []
            for k, t_img in enumerate(tiles):
                a = float(ease((tv - 0.3 - 0.15 * k) / 0.5))
                if a <= 0:
                    continue
                r, c = divmod(k, cols)
                x, y = x0 + c * (tw + gap), y0 + r * (th + 100)
                arr[y:y + th, x:x + tw] = a * t_img + (1 - a) * arr[y:y + th, x:x + tw]
                shown.append((k, a, x, y))
            fr = Image.fromarray(arr.astype(np.uint8))
            dr = ImageDraw.Draw(fr)
            for k, a, x, y in shown:
                m, l1, l2 = V.GALLERY[k]
                if a < 0.35:
                    continue
                if m == 39:
                    dr.rectangle([x - 3, y - 3, x + tw + 2, y + th + 2], outline=YELLOW, width=3)
                self.text(dr, (x, y + th + 12), l1, 30, YELLOW if m == 39 else (236, 236, 236), "bold")
                self.text(dr, (x, y + th + 50), l2, 26, GREY)
            w.add(fr)
        w.close()

    def training(self):
        v, w = self.v, Writer(self.out / "training.mp4")
        notes = {0: "random actions", 50: "the first success", 100: "over half solved", 170: "every start solved",
                 1000: "the final policy"}
        speed = 3.0
        for c in v.chosen:
            r = v.roll[c]
            t_max = min(r["end"].max() * V.DT, V.E.MAX_EPISODE_STEPS * V.DT)
            for f in range(int((t_max / speed + 2.0) * FPS)):
                ts = f / FPS * speed
                fr = v.grid(c, ts)
                dr = ImageDraw.Draw(fr)
                for slot in range(V.N_TILES):  # a faint frame per tile: the dark tiles otherwise merge
                    x0, y0, tw, th = v.slot_rect(slot)
                    if v.outcome(c, slot, ts)[0] is None:
                        dr.rectangle([x0, y0, x0 + tw - 1, y0 + th - 1], outline=(44, 48, 56), width=1)
                ends = r["end"] * V.DT
                n_ok = int(((ends <= ts) & r["success"]).sum())
                x = V.PX
                self.text(dr, (x, 150), "training iteration", 30, GREY)
                self.text(dr, (x, 190), f"{c:,}", 110, style="bold")
                self.text(dr, (x, 330), notes.get(c, ""), 34, GOLD)
                self.text(dr, (x, 470), "success on 64 random starts", 30, GREY)
                self.text(dr, (x, 510), f"{n_ok} / 64", 80, GREEN if n_ok else (236, 236, 236), "bold")
                w.add(fr)
        w.close()

    def estimation(self):
        v, w, z = self.v, Writer(self.out / "estimation.mp4"), self.est
        sc, e = v.scene, v.est_frames(z)
        traj, ns, sets, ghosts, errs, checks, touch = (e[k] for k in ("traj", "ns", "sets", "ghosts", "errs", "checks",
                                                                     "touch"))
        cam0 = V.fit_camera(np.vstack([sets[0], traj[:, :3], e["eye_v"]]) * 1e-3, 50, -24, sc.m.vis.global_.fovy,
                            W / H, margin=1.0)
        cam1 = sc.contact_camera(z["assemble"][-1], W / H, az=50, el=-20, reach=0.045)

        def frame(step, s0, s1, k, alpha_eye, cam, n_shown, stage, note="", legend=True):
            d = (1 - k) * sets[s0] + k * sets[s1]
            g0, g1 = ghosts[s0], ghosts[s1]
            q1 = g1[3:] if np.dot(g0[3:], g1[3:]) >= 0 else -g1[3:]
            ghost = np.r_[(1 - k) * g0[:3] + k * g1[:3], (1 - k) * g0[3:] + k * q1]
            tp = touch[touch[:, 0] <= step][:, 1:]
            img = sc.render(V.interp(traj, step * V.DT), cam, W, H, ghost=ghost, eyelet_alpha=alpha_eye,
                            dots=[(d, 0.45, (0.514, 0.757, 0.404, 0.9), 0.55), (tp, 1.0, (0.99, 0.38, 0.33, 1.0), 0.7)],
                            shadows=False)
            fr = Image.fromarray(img)
            dr = ImageDraw.Draw(fr)
            self.text(dr, (90, 70), "contact samples", 30, GREY)
            self.text(dr, (90, 108), f"{int(n_shown)}", 96, style="bold")
            er = errs[stage]
            self.text(dr, (90, 250), "estimate error", 30, GREY)
            self.text(dr, (90, 288), f"{er[0]:.1f} mm", 64, BLUE, "bold")
            self.text(dr, (390, 288), f"{er[1]:.1f}°", 64, YELLOW, "bold")
            if legend:  # off in the closing zoom: the eyelet fills the lower frame there
                self.text(dr, (90, H - 200), "green ghost: the belief · green dots: 4,096 SMC guesses (1,500 shown)",
                          28, GREEN)
                self.text(dr, (90, H - 160), "red: where the hook touched · blue: the real eyelet", 28, GREY)
            if note:
                self.text(dr, (W / 2, H - 110), note, 40, GREEN, "bold", anchor="ma")
            return fr

        for _ in range(int(1.5 * FPS)):
            w.add(frame(0, 0, 0, 0.0, 0.35, cam0, 0, 0))
        speed, pause = 1.6, 1.6
        n_steps = len(traj) - 1
        stage, t_change, s_from, step, tv = 0, -1.0, 0, 0.0, 0.0
        while step < n_steps or tv - t_change < pause:
            n_now = float(np.interp(step, np.arange(len(ns)), ns))
            holding = t_change >= 0 and tv - t_change < pause
            if not holding and stage + 1 < len(checks) and checks[stage + 1] <= n_now + 1e-6:
                s_from, stage, t_change, holding = stage, stage + 1, tv, True
            k = float(ease((tv - t_change) / 0.5)) if t_change >= 0 else 1.0
            w.add(frame(step, s_from, stage, k, 0.35, cam0, checks[stage] if holding else n_now, stage))
            tv += 1 / FPS
            if not holding:
                step = min(step + speed / FPS / V.DT, n_steps)
        last = len(sets) - 1
        for f in range(int(3.0 * FPS)):
            u = float(ease(f / FPS / 2.0))
            cam = V.cam_like(cam0, lookat=(1 - u) * np.asarray(cam0.lookat) + u * np.asarray(cam1.lookat),
                             distance=(1 - u) * cam0.distance + u * cam1.distance,
                             azimuth=(1 - u) * cam0.azimuth + u * cam1.azimuth,
                             elevation=(1 - u) * cam0.elevation + u * cam1.elevation)
            w.add(frame(n_steps, last, last, 1.0, 0.35 + 0.65 * float(ease(f / FPS / 1.2)), cam, ns[-1], last,
                        f"the estimate lands on the real eyelet" if f > 0.8 * FPS else "", legend=False))
        w.close()

    def compare(self):
        v, w, z = self.v, Writer(self.out / "compare.mp4"), self.est
        sc, e = v.scene, v.est_frames(z)
        tw, th, gap = 880, 660, 40
        xl, y0 = (W - 2 * tw - gap) // 2, 250
        cam = sc.tile_camera(z["control"][0])
        e0, el = e["errs"][0], e["errs"][-1]
        runs = [(z["control"], e["ghosts"][0], "with the belief it had", f"off by {e0[0]:.0f} mm and {e0[1]:.0f}°",
                 bool(z["control_assembled"])),
                (z["assemble"], e["ghosts"][-1], "with the estimate", f"off by {el[0]:.1f} mm and {el[1]:.1f}°",
                 bool(z["assembled"]))]
        speed = 2.0
        t_end = [(len(tr) - 1) * V.DT for tr, *_ in runs]
        for f in range(int((max(t_end) / speed + 3.0) * FPS)):
            ts = f / FPS * speed
            fr = Image.new("RGB", (W, H), BG)
            dr = ImageDraw.Draw(fr)
            self.text(dr, (W / 2, 60), "Same policy, same start, two beliefs", 54, style="bold", anchor="ma")
            for j, ((tr, ghost, title, sub, ok), te) in enumerate(zip(runs, t_end)):
                x = xl + j * (tw + gap)
                fr.paste(Image.fromarray(sc.render(V.interp(tr, min(ts, te)), cam, tw, th, ghost=ghost,
                                                   shadows=False)), (x, y0))
                self.text(dr, (x, y0 - 96), title, 36, style="bold")
                self.text(dr, (x, y0 - 50), sub, 28, GREY)
                if ts >= te:
                    col = GREEN if ok else RED
                    k = float(ease((ts - te) / speed / 0.3))
                    dr.rectangle([x - 3, y0 - 3, x + tw + 2, y0 + th + 2], outline=col, width=max(1, int(4 * k)))
                    if k > 0.5:
                        self.text(dr, (x + tw / 2, y0 + th + 22), "assembled" if ok else "fails: never seats", 42, col,
                                  "bold", anchor="ma")
            w.add(fr)
        w.close()


def patch_dots(eye, hook):
    return [(eye, 0.42, PATCH_RED, 0.55), (hook, 0.42, PATCH_YELLOW, 0.55)]


def cmd_modes(a):
    """modes.json, the mode cards and mode_patches.npz (module docstring)."""
    from scipy.spatial.transform import Rotation
    C = V.CONTACT_SET
    lab = np.load(C / V.MODE_LABELS)
    poses = np.load(C / "contact_graph.npz")["poses"]
    st = np.load(C / "strata/contacts.npz")
    wit, ncon = st["witness"], st["ncon"]
    info = {m["mode"]: m for m in json.load(open(C / V.MODE_INFO))["modes"]}
    graph = json.load(open(C / V.MODE_INFO.replace(".json", "_graph.json")))
    hops = {m["mode"]: m["hops"] for m in graph["modes"]}
    route = [r["mode"] for r in json.load(open(C / V.MODE_INFO.replace(".json", "_trajectories.json")))[
        "hook_assembly_max_separation_trajectory.csv"]]
    route = route[:route.index(graph["goal"]) + 1]  # up to its first arrival at the seat (it then settles among the
    assert route == ROUTE, route                    # threaded modes around it: 22 runs in all)
    md = dict(np.load(RUN / "video/manifold.npz"))
    medoid = {m: g for (m, *_), g in zip(V.GALLERY, md["gallery"])}  # the gallery's poses, as the cloud clip uses
    rng = np.random.default_rng(0)
    sc = V.Scene("3b1b")
    data, cards = a.out / "data", a.out / "data/cards"
    cards.mkdir(parents=True, exist_ok=True)
    patches = {}
    for m in dict.fromkeys(ROUTE + [g[0] for g in V.GALLERY]):
        s = np.flatnonzero(lab == m)
        if m not in medoid:  # the most central of up to 2,500 of its poses (mm, and 0.3 mm per degree)
            sub_ = s if len(s) <= 2500 else rng.choice(s, 2500, replace=False)
            x = poses[sub_] * np.r_[1, 1, 1, 0.3, 0.3, 0.3]
            medoid[m] = poses[sub_[np.argmin(np.linalg.norm(x[:, None] - x[None], axis=2).sum(1))]]
        g = medoid[m]
        rot = Rotation.from_rotvec(g[3:], degrees=True)
        p = np.r_[g[:3], rot.as_quat(scalar_first=True)]
        pick = rng.choice(s, min(300, len(s)), replace=False)
        w = wit[pick]
        act = np.arange(w.shape[1])[None] < ncon[pick][:, None]  # every distinct contact of each pose
        w = w[act]
        eye, hook = w[:, 3:], rot.apply(w[:, :3]) + g[:3]  # eyelet frame = world; the hook's witnesses on this pose
        best = None
        for az in (-35, 10, 55, 100, 145, 190, 235, 280):  # the angle that shows the most of both patches
            for el in (-34, -14, 10):
                img = sc.render(p, sc.contact_camera(p, 4 / 3, az, el), 240, 180, shadows=False, hook_alpha=0.0,
                                dots=[(eye, 0.5, (1, 0, 0, 1), 1.0), (hook, 0.5, (1, 1, 0, 1), 1.0)]).astype(int)
                red = np.sum((img[..., 0] > 200) & (img[..., 1] < 80) & (img[..., 2] < 80))
                yel = np.sum((img[..., 0] > 200) & (img[..., 1] > 200) & (img[..., 2] < 90))
                score = min(red, yel) + 0.25 * (red + yel)
                if best is None or score > best[0]:
                    best = (score, az, el)
        _, az, el = best
        img = sc.render(p, sc.contact_camera(p, 4 / 3, az, el), 1200, 900, shadows=False, dots=patch_dots(eye, hook),
                        hook_alpha=HOOK_ALPHA)
        Image.fromarray(img).resize((600, 450), Image.LANCZOS).save(cards / f"mode_{m:02d}.png")
        patches.update({f"pose_{m}": p, f"view_{m}": np.array([az, el], float), f"eye_{m}": eye, f"hook_{m}": hook})
        print(f"mode {m}: {len(s):,} poses, {len(w)} contacts drawn, view az {az} el {el}", flush=True)
    np.savez(data / "mode_patches.npz", **patches)
    out = {"modes": [{"mode": m, "name": info[m]["name"], "side": info[m]["side"], "threading": info[m]["threading"],
                      "samples": info[m]["samples"], "hops": -1 if hops.get(m) is None else hops[m]}
                     for m in sorted(info)],
           "edges": graph["edges"], "goal": graph["goal"], "route": ROUTE,
           "route_labels": {str(m): ROUTE_LABELS[m] for m in ROUTE},
           "contacts_per_pose": {str(k): float(np.mean(ncon == k)) for k in (1, 2, 3, 4)},
           "n_poses": int(len(lab))}
    (data / "modes.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {data / 'modes.json'}: {len(out['modes'])} modes, {len(out['edges'])} passages; contacts per pose "
          + ", ".join(f"{k}: {v:.2%}" for k, v in out["contacts_per_pose"].items()))


def cmd_clips(a):
    c = Clips(a.out)
    for name in a.only or ("hero", "cloud", "gallery", "training", "estimation", "compare"):
        getattr(c, name)()


def cmd_assemble(a):
    parts = []
    for item in ORDER:
        p = a.out / "clips" / f"{item[5:]}.mp4" if item.startswith("clip:") else a.manim / f"{item}.mp4"
        if not p.exists():
            raise SystemExit(f"missing {p}")
        parts.append(p)
    inputs = sum((["-i", str(p)] for p in parts), [])
    graph = "".join(f"[{i}:v]fps={FPS},scale={W}:{H},setsar=1,format=yuv420p[v{i}];" for i in range(len(parts)))
    graph += "".join(f"[v{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=1:a=0[out]"
    out = a.out / a.name
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *inputs, "-filter_complex", graph, "-map", "[out]", "-c:v",
                    "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(out)], check=True)
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                str(out)], capture_output=True, text=True).stdout)
    print(f"wrote {out}: {dur:.1f} s from {len(parts)} parts")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    mo = sub.add_parser("modes")
    mo.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("clips")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--only", nargs="+")
    s = sub.add_parser("assemble")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--manim", type=Path, required=True)
    s.add_argument("--name", default="hook_explainer.mp4")
    a = p.parse_args()
    {"modes": cmd_modes, "clips": cmd_clips, "assemble": cmd_assemble}[a.cmd](a)


if __name__ == "__main__":
    main()
