#!/usr/bin/env python3
"""Live view of the hook cell (kuka_hook_newton_view.py): what the robot scripts stream, and the arm's kinematics both
sides use. numpy and scipy only, so it imports in the robot's env (sunrise_wrapper) and Newton's (envs/newton_hook).

The robot scripts (kuka_hook_deploy robot, kuka_hook_probe, kuka_hand_guide: --live-view) send the arm's joints as
UDP datagrams and the viewer sets them on its model. Sunrise answers one request at a time and records only flange
poses while a motion runs, so the joints come three ways: measured (each joint query), solved from a measured flange
pose (each pose query, seeded with the last joints), and, after each policy chunk, from its 10 ms flange samples,
solved the same way and sent at the pace they were recorded: the view runs about one chunk (~1 s) behind the arm.
The solving runs in a worker thread and nothing waits or answers: with no viewer the datagrams are dropped.

DATAGRAM, one JSON object (version 1):
    v      1
    seq    counter (a restarted script starts again at 0)
    t      sender wall time, s
    q      A1..A7, rad
    src    joints | flange | path (how q was had, above) | text | belief
    text   the run's last log line
    bel    the believed eyelet in the base frame (4x4, m, row-major), or null
    est    (when it changed, and every EST_EVERY-th datagram besides: UDP may drop one) the trial's estimates so far,
           {"id": a counter, "title": the trial, "rows": [[call, step, x, y, z mm, rx, ry, rz deg, P, used], ...]}: each
           estimate's pose in the true eyelet's frame, call 0 the prior (kuka_hook_smc.Estimates), for the viewer's plot
    modal  (optional, sticky) the controller's last sim modal recovery decision (sunrise-wrapper-a0 trajectory_set auto):
           {"t": wall time, "line": its "[sim_modal] ..." log line, "trial": index}; {} at a trial start

THE ARM: Menagerie's iiwa 14 chain from arm_points.npz (kuka_hook_deploy arm-points), the one Clearance uses. From
measured joints it puts the flange within 0.16 mm / 0.11 deg of Sunrise's measured pose (robot_v7, 2026-11-02, 22
steps).
"""

import json
import queue
import socket
import threading
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ARM_POINTS = Path("/media/rp/Elements1/abhay_ws/contact-sampling/hook_rl/deploy/arm_points.npz")
PORT = 6009  # cable-assembly's live view takes 6008
PATH_HZ = 30.0  # chunk samples sent per second (Sunrise records at 100)
EST_EVERY = 50  # datagrams between repeats of the estimates (~0.5 s at the Newton cell's 100 Hz)


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0, 0.0], [s, c, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])


class Chain:
    """The iiwa's links from its joints: each joint turns its link about the link's z (Menagerie's chain)."""

    def __init__(self, points=ARM_POINTS):
        z = np.load(points)
        self.T_root, self.T7f = z["T_base_root"], z["T_link7_flange"]
        self.T = [z[f"T{k}"] for k in range(1, 8)]
        self.p = [z[f"p{k}"] for k in range(1, 8)]  # each link's convex hull, link frame (m)
        self.hook = z["hook"]  # the hook's, hook frame

    def links(self, q):
        """(the 7 link frames, the flange) in the base frame, 4x4."""
        out, T = [], self.T_root
        for k in range(7):
            T = T @ self.T[k] @ rotz(q[k])
            out.append(T)
        return out, T @ self.T7f

    def ik(self, T_goal, q0, iters=60, tol=(2e-6, 2e-5), damping=1e-3, max_step=0.2):
        """Joints near q0 putting the flange at T_goal: damped least squares on the geometric Jacobian, steps capped
        at max_step rad so a far goal stays on q0's branch."""
        q = np.array(q0, dtype=float)
        for _ in range(iters):
            T, axes, origins = self.T_root, [], []
            for k in range(7):
                T = T @ self.T[k]
                axes.append(T[:3, 2]), origins.append(T[:3, 3])
                T = T @ rotz(q[k])
            T = T @ self.T7f
            e = np.concatenate([T_goal[:3, 3] - T[:3, 3], Rotation.from_matrix(T_goal[:3, :3] @ T[:3, :3].T).as_rotvec()])
            if np.linalg.norm(e[:3]) < tol[0] and np.linalg.norm(e[3:]) < tol[1]:
                break
            a, o = np.array(axes), np.array(origins)
            J = np.vstack([np.cross(a, T[:3, 3] - o).T, a.T])
            dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e)
            q += dq * min(1.0, max_step / np.abs(dq).max())
        return q

    def clearance(self, q, T_fh, table_mm):
        """Height (mm) of the arm's lowest point, hook included, above the table; and which part it is."""
        Ts, T_f = self.links(q)
        T_h = T_f @ T_fh
        parts = [(f"A{k + 1}", Ts[k], self.p[k]) for k in range(7)] + [("hook", T_h, self.hook)]
        lows = [(float((p @ T[2, :3] + T[2, 3]).min()), name) for name, T, p in parts]
        z, name = min(lows)
        return z * 1e3 - table_mm, name


class LiveView:
    """Streams the arm to a viewer at host:port (see the module docstring). Every call returns at once."""

    def __init__(self, address=f"127.0.0.1:{PORT}", chain=None):
        host, _, port = address.rpartition(":")
        self.addr = (host or "127.0.0.1", int(port))
        self.chain = chain or Chain()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.q, self.text, self.bel, self.seq = None, "", None, 0
        self.tally_ = None  # the campaign's success tally (kuka_hook_campaign): sent with every datagram
        self.modal_ = None  # the controller's last sim modal decision (module docstring, modal): sent with every datagram
        self.trial_ = None  # the trial's clock for the viewer's timer (trial()): sent with every datagram
        self.est, self.est_sent = None, -EST_EVERY  # the estimates' message; the seq it was last sent with
        self.lock = threading.Lock()  # the worker's sends and send_joints'
        self.jobs = queue.Queue(maxsize=2000)
        threading.Thread(target=self._run, name="live-view", daemon=True).start()

    def joints(self, q):
        self._put(("joints", np.array(q, dtype=float).reshape(-1)[:7]))

    def send_joints(self, q):
        """Joints sent now, from the caller's thread: for a caller streaming at 100 Hz (the Newton cell in real time),
        where waking the worker for each one stalls the caller on Python's GIL handoff (17 s of motion took 20 s)."""
        with self.lock:
            self.q = np.array(q, dtype=float).reshape(-1)[:7]
            self._send("joints")

    def flange(self, T):
        self._put(("flange", np.array(T, dtype=float)))

    def path(self, t, T):
        """A motion's flange samples (times s, (n, 4, 4)) after it ran."""
        self._put(("path", np.asarray(t, dtype=float), np.asarray(T, dtype=float)))

    def say(self, text):
        self._put(("text", str(text)))

    def belief(self, T):
        self._put(("belief", None if T is None else np.array(T, dtype=float)))

    def tally(self, t):
        """The campaign's success tally (a small dict) for the viewer's panel, sent with every datagram."""
        self._put(("tally", dict(t)))

    def modal(self, d):
        """The controller's last sim modal recovery decision (a small dict), sent with every datagram."""
        self._put(("modal", dict(d)))

    def trial(self, d):
        """The trial's clock for the viewer's timer (2026-12-13), sent with every datagram: {"idx", "t0" (wall-clock s,
        time.time() at the trial's start), "limit" (s or None), "end" (wall-clock s once it ended, else None), "ok"
        (assembled; None while it runs or if unknown), "reason" (how it ended)}."""
        self._put(("trial", dict(d)))

    def estimates(self, title, rows):
        """The trial's estimates so far (module docstring, est), sent with the next datagram."""
        self._put(("est", {"title": str(title), "rows": np.asarray(rows, dtype=float).round(3).tolist()}))

    def _put(self, job):
        try:
            self.jobs.put_nowait(job)
        except queue.Full:  # a viewer that fell this far behind loses samples, never the run
            pass

    def _send(self, src):
        if self.q is None:
            return
        msg = {"v": 1, "seq": self.seq, "t": time.time(), "q": self.q.tolist(), "src": src, "text": self.text,
               "bel": None if self.bel is None else self.bel.reshape(-1).tolist()}
        if self.tally_ is not None:
            msg["tally"] = self.tally_
        if self.modal_ is not None:
            msg["modal"] = self.modal_
        if self.trial_ is not None:
            msg["trial"] = self.trial_
        if self.est is not None and (src == "est" or self.seq - self.est_sent >= EST_EVERY):
            msg["est"], self.est_sent = self.est, self.seq
        self.seq += 1
        try:
            self.sock.sendto(json.dumps(msg).encode(), self.addr)
        except OSError:  # a full buffer, no route: the viewer's loss only
            pass

    def _run(self):
        while True:
            kind, *a = self.jobs.get()
            try:
                if kind == "path":
                    self._path(*a)
                    continue
                with self.lock:
                    if kind == "joints":
                        self.q = a[0]
                    elif kind == "flange" and self.q is not None:
                        self.q = self.chain.ik(a[0], self.q)
                    elif kind == "text":
                        self.text = a[0]
                    elif kind == "belief":
                        self.bel = a[0]
                    elif kind == "tally":
                        self.tally_ = a[0]
                    elif kind == "modal":
                        self.modal_ = a[0]
                    elif kind == "trial":
                        self.trial_ = a[0]
                    elif kind == "est":
                        self.est = {"id": (self.est or {"id": 0})["id"] + 1, **a[0]}
                    self._send(kind)
            except Exception:  # noqa: BLE001 -- a bad sample must not end the stream
                pass

    def _path(self, t, T):
        """A motion's samples, solved and sent at the pace they were recorded (the lock not held while waiting)."""
        if self.q is None or not len(t):
            return
        keep = np.unique(np.searchsorted(t, np.arange(t[0], t[-1] + 1e-9, 1.0 / PATH_HZ)).clip(0, len(t) - 1))
        t0 = time.monotonic() - t[keep[0]]
        for i in keep:
            if self.jobs.qsize() < 3:  # behind: catch up instead of keeping time
                time.sleep(max(0.0, t0 + t[i] - time.monotonic()))
            with self.lock:
                self.q = self.chain.ik(T[i], self.q)
                self._send("path")


def from_address(text):
    """--live-view's value: HOST:PORT, PORT, or off."""
    if text is None or str(text).lower() in ("off", "none", "0", ""):
        return None
    return LiveView(text if ":" in str(text) else f"127.0.0.1:{text}")
