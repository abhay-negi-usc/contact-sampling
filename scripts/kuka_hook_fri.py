#!/usr/bin/env python3
"""The hook cell's robot over FRI: the lab's LBRServer on the smartPAD and cable-assembly's FRI backend on this PC,
behind kuka_hook_deploy.SunriseIO's interface, so run_episode, the guards, the table limit, the tare and the pull
test run unchanged on it (kuka_hook_deploy robot --backend fri, kuka_hook_campaign.py).

ON THE SMARTPAD: LBRServer (lbr-stack) with this PC as its client (192.168.10.150 on the robot network), port 30200,
client command mode POSITION, and control mode CARTESIAN_IMPEDANCE: the arm then follows the streamed joints
compliantly, as the policy was trained and simulated to (HOOK_LOW: 1000 N/m, 25 N m/rad, if LBRServer lets you
set them; the stiffness is the app's, FRI cannot change it). In POSITION_CONTROL the arm is stiff and a contact's
force rises within one 10 ms guard poll; the guard below still stops it, but at forces the policy never met.
The FRI state does not say which mode runs, so the operator states it (--control-mode).

THE BACKEND is cable-assembly's IiwaFRIArm (cable_assembly/robot/backends/iiwa_fri.py, imported from
~/abhay_ws/cable-assembly, not modified; its package __init__s are skipped: they import the UR and gripper stacks).
A driver process owns the 5 ms FRI cycle (jerk-limited; a dropped session never resumes an old motion) and shares
the measured state through /dev/shm. Its tool0 is our flange exactly (FK identical to kuka_hook_live.Chain, which
puts the flange within 0.16 mm of Sunrise's measured pose).

FriIO:
  - a policy chunk: the flange waypoints, with SimIO's minimum-jerk timing over chunk_s, solved to joints (the
    closed-form IK keeps the arm angle) and streamed as one timed joint path (stretched only if it would pass the
    joint or tool speed caps), then settle_s at rest;
  - a monitor thread reads the shared state every 10 ms: the samples a chunk returns (measured flange pose; the
    wrench from KUKA's external joint torques, the hook's weight subtracted, in the flange frame, as Sunrise
    reports it: the force on the robot) and, with a LiveView, the joints, as they are: the live view runs in real
    time (kuka_hook_newton_view.py);
  - every move is guarded: a force or torque past the limits over the move's start (median of 50 ms) brakes the
    arm mid-motion, and the samples carry the reading, so run_episode's guard ends the episode.

FAKE (--fake): cable-assembly's tests/fake_pyfri.py stands in for the controller (through kuka_hook_fake_fri.py):
a kinematic arm in real time, for rehearsing everything above the SDK.

THE LINK: the controller rates it POOR / FAIR / GOOD / EXCELLENT by how promptly this PC answers its packets, and
commands only at GOOD or better. Below that it ends the motion: the smartPAD's "Wrong FRI session state Monitoring
(Wait) in active phase of FRI motion" (ERROR_FRI_CMD_WRONG_STATE_ACTIVE), and LBRServer stops. The monitor thread
logs `[link]` lines from the driver's own cycle stamps:
  - every change in the link's rating, with the last 5 s behind it;
  - each gap of more than two send periods without a cycle, once cycles resume (at most every 2 s): "none lost:
    answered late on this PC" means the packets arrived and waited (the driver's scheduling, or the USB network
    adapter); "N packet(s) lost" means they never arrived;
  - a summary when the connection closes.
Since 2026-11-03 sessions start at GOOD, one step from the cutoff, and drop mid-run; the driver has had no real-time
priority (user rp's rtprio limit is 0) and the link goes through a USB adapter (hardware_v7.sh warns of both).
"""

import collections
import importlib
import logging
import os
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np

import kuka_hook_deploy as D

CABLE_ASSEMBLY = Path("/home/rp/abhay_ws/cable-assembly")
BENCH_CELL = CABLE_ASSEMBLY / "configs" / "cells" / "iiwa14_bench.yaml"  # its robot.fri block: the lab's FRI link
FAKE_SDK = Path(__file__).resolve().parent / "kuka_hook_fake_fri.py"
# Singularities of the iiwa (7R, spherical shoulder and wrist): A2 = 0 (A1 and A3 aligned), A4 = 0 (the arm stretched)
# and A6 = 0 (A5 and A7 aligned: the wrist). A planned path coming within these of one is refused before it moves; a
# policy chunk refused this way is replaced by undoing the last action (FriIO.move_path).
SING_DEG = {1: 6.0, 3: 10.0, 5: float(os.environ.get("HOOK_SING_A6_DEG", 10.0))}  # joint index: margin (deg)
SING_UNDO_MAX = 3  # consecutive undos before the episode ends
FAKE_PORT = 30290  # fake runs: their own FRI port, never the robot's (30200)
PAYLOAD = (0.193, (-0.020, -0.020, 0.030))  # the adapter and hook, weighed (kg); CoG estimated (m, flange frame)
SPEED = {"max_joint_velocity_deg_s": 40.0, "max_joint_acceleration_deg_s2": 120.0,
         "max_cartesian_translation_mm_s": 100.0, "max_cartesian_rotation_deg_s": 60.0}  # caps on every move
GUARD_MEDIAN = 5  # samples (50 ms) the in-motion guard takes the median of
CONTROLLER = "192.168.10.122"  # this cell's controller (the bench cell's 192.168.10.114 is cable-assembly's robot)
CLIENT = "192.168.10.150"  # this PC on the robot network: LBRServer's client IP


CONTROL_MODES = ("CARTESIAN_IMPEDANCE", "JOINT_IMPEDANCE", "POSITION")
LINK_NAMES = ("POOR", "FAIR", "GOOD", "EXCELLENT")  # FRI's connection quality; commanding needs GOOD or better
LINK_LATE = 2.0  # send periods without a driver cycle that make a [link] report
LINK_WINDOW_S = 5.0  # a rating change is reported with this much history
LINK_REPORT_S = 2.0  # gaps and lost cycles are reported at most this often (the rest counted)


def link_name(q):
    q = int(q)
    return LINK_NAMES[q] if 0 <= q < len(LINK_NAMES) else str(q)


class _Relay(logging.Handler):
    """cable-assembly's log records (its driver's [fri] lines) into our log. One per logger: open_fri replaces it.
    (Defined inside open_fri, the class never matched its own earlier instances, so every reconnect added one more
    and each line came out twice, then four times.)"""

    def __init__(self, log):
        super().__init__(level=logging.INFO)
        self.log = log

    def emit(self, record):
        self.log(f"  [{record.name}] {record.getMessage()}")


def add_fri_args(p):
    """The FRI link's options, shared by kuka_hook_deploy robot --backend fri and kuka_hook_campaign.py."""
    p.add_argument("--fri-host", default=CONTROLLER, help=f"the controller's address, the only one FRI accepts "
                                                          f"(default {CONTROLLER}; any: accept any)")
    p.add_argument("--fri-port", type=int, help="LBRServer's port (default: the bench cell's, 30200)")
    p.add_argument("--fri-timeout", type=float, default=120.0, help="s to start LBRServer on the smartPAD")
    p.add_argument("--control-mode", choices=CONTROL_MODES, default="CARTESIAN_IMPEDANCE",
                   help="the control mode LBRServer was started in on the smartPAD (FRI cannot tell)")
    p.add_argument("--kuka-stiffness", type=float, nargs=6, default=None, metavar=("X", "Y", "Z", "RX", "RY", "RZ"),
                   help="with --control-mode CARTESIAN_IMPEDANCE: the spring LBRServer runs (N/m, N m/rad; FRI cannot "
                        "read it; default KUKA's CartesianImpedanceControlMode default 2000 x3, 200 x3)")
    p.add_argument("--payload-in-sunrise", action="store_true",
                   help="LBRServer carries the hook's load data: do not subtract its weight here as well")
    p.add_argument("--approach-mm-s", type=float, default=50.0, help="straight-line moves (stations, starts)")
    p.add_argument("--fake-fri", action="store_true", help="rehearse offline: cable-assembly's fake controller")


def open_fri(args, live, log, force_limit, torque_limit, q0=None):
    """FriIO from add_fri_args' options; cable-assembly's log (its driver's [fri] lines) into `log`."""
    for name in ("arm", "robot"):
        lg = logging.getLogger(name)
        for h in [h for h in lg.handlers if isinstance(h, _Relay)]:
            lg.removeHandler(h)
        lg.addHandler(_Relay(log))
        lg.setLevel(logging.INFO)
        lg.propagate = False
    if args.fake_fri:
        log("FAKE FRI: cable-assembly's simulated controller, a kinematic arm in real time; nothing moves")
    else:
        log(f"on the smartPAD: start LBRServer -- client IP this PC ({CLIENT}), port "
            f"{args.fri_port or 30200}, client command mode POSITION, control mode {args.control_mode}")
    if args.control_mode == "POSITION":
        log("WARNING: POSITION_CONTROL is stiff: a contact's force rises within one 10 ms guard poll, to forces the "
            "policy never met (it was trained and simulated in Cartesian impedance)")
    if not args.fake_fri and int(np.__version__.split(".")[0]) >= 2:
        # pyFRI 1.2.1 compiles against its vendored pybind11 2.11, which under numpy 2 returns every state array as
        # its first element repeated: the driver then holds the arm at q = [q1] * 7 when commanding starts, and the
        # arm springs there (2026-11-03). Its setters are unaffected. cable-assembly pins numpy < 2.
        raise SystemExit(f"numpy {np.__version__} with pyFRI: its state arrays read back as the first joint repeated. "
                         f"Install numpy < 2 in this env (uv pip install --python {sys.executable} 'numpy==1.26.4').")
    cfg = fri_config(host=args.fri_host, port=args.fri_port, connect_timeout_s=args.fri_timeout, fake=args.fake_fri,
                     fake_q0=q0, compensate_payload=not args.payload_in_sunrise,
                     control_mode=args.control_mode, kuka_stiffness=getattr(args, "kuka_stiffness", None))
    if args.control_mode == "CARTESIAN_IMPEDANCE" and not args.fake_fri:
        log("FRI: declared to cable-assembly as robot.compliance_controller kuka_impedance (the controller's own "
            "Cartesian impedance yields to contact; its 2026-11-11 guard refuses CARTESIAN_IMPEDANCE otherwise); "
            f"spring taken as {cfg.get_path('robot.fri.cartesian_impedance.stiffness')}. Its load-data check is "
            "skipped: the iiwa's unexplained ~4 N at rest exceeds its 0.95 N threshold for a 0.19 kg tool; the "
            "start tare removes that offset, and the hook's weight is subtracted here as before.")
    return FriIO(cfg, live=live, force_limit=force_limit, torque_limit=torque_limit,
                 approach_mm_s=args.approach_mm_s, log=log)


def rot_angle(A, B):
    """The angle (rad) between two poses' orientations."""
    c = (np.trace(A[:3, :3].T @ B[:3, :3]) - 1.0) / 2.0
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def densify(poses, step_m=1e-3, step_rad=np.deg2rad(0.5)):
    """The poses with others interpolated between them, no step over step_m or step_rad."""
    out = [poses[0]]
    for a, b in zip(poses[:-1], poses[1:]):
        n = max(1, int(np.ceil(max(np.linalg.norm(b[:3, 3] - a[:3, 3]) / step_m, rot_angle(a, b) / step_rad))))
        out += [D.interp_tf(a, b, k / n) for k in range(1, n + 1)]
    return out


def load_cable_assembly():
    """(IiwaFRIArm, wrench_from_torques, Config, the iiwa14 kinematics module) without the package __init__s."""
    root = str(CABLE_ASSEMBLY)
    if root not in sys.path:
        sys.path.insert(0, root)
    import cable_assembly  # noqa: F401 -- its __init__ is a docstring
    for name in ("cable_assembly.robot", "cable_assembly.robot.backends"):
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [str(CABLE_ASSEMBLY / name.replace(".", "/"))]
            sys.modules[name] = m
    fri = importlib.import_module("cable_assembly.robot.backends.iiwa_fri")
    from cable_assembly.config import Config
    from cable_assembly.robot.kinematics import iiwa14
    return fri.IiwaFRIArm, fri.wrench_from_torques, Config, iiwa14


def fri_config(host=None, port=None, connect_timeout_s=None, fake=False, fake_q0=None, compensate_payload=True,
               control_mode="POSITION", kuka_stiffness=None):
    """cable-assembly's Config for IiwaFRIArm: the bench cell's FRI link, our payload and speed caps."""
    import yaml  # here: the sunrise_wrapper env, which runs --backend sunrise, has none

    _, _, Config, _ = load_cable_assembly()
    fri = dict((yaml.safe_load(BENCH_CELL.read_text()) or {})["robot"]["fri"])
    if host is not None:
        fri["host"] = None if host in ("any", "") else host
    if port is not None:
        fri["port"] = int(port)
    if connect_timeout_s is not None:
        fri["connect_timeout_s"] = float(connect_timeout_s)
    fri["compensate_payload"] = bool(compensate_payload)
    if fake:
        # never the real session's port or its kept-open driver: a fake run on port 30200 would find a live robot
        # session kept open there (other driver options) and END it (2026-12-09 00:49: a rehearsal stopped a robot
        # trial that way). The fake gets its own port and keeps nothing open.
        fri.update(port=FAKE_PORT, keep_alive=False)
        fri.update(sdk=str(FAKE_SDK), host=None, rt_priority=0, connect_timeout_s=10.0,
                   sdk_options={"q0": list(map(float, fake_q0))} if fake_q0 is not None else {})
    payload = {"mass_kg": PAYLOAD[0], "cog_m": list(PAYLOAD[1])}
    robot = {"type": "iiwa14", "fri": fri, "payload": payload}
    if control_mode == "CARTESIAN_IMPEDANCE" and not fake:
        # cable-assembly's IiwaFRIArm (since 2026-11-11) refuses a controller in CARTESIAN_IMPEDANCE unless the
        # config says the controller's impedance is the compliance (robot.compliance_controller kuka_impedance).
        robot["compliance_controller"] = "kuka_impedance"
        fri["cartesian_impedance"] = {"stiffness": list(map(float, kuka_stiffness or
                                                            (2000.0, 2000.0, 2000.0, 200.0, 200.0, 200.0)))}
        fri["hook_payload"] = payload            # FriIO's own weight subtraction (compensate_payload) keeps it
        robot["payload"] = {"mass_kg": 0.0, "cog_m": [0.0, 0.0, 0.0]}   # the backend's load-data check: off
    return Config({"robot": robot, "speed": dict(SPEED), "move_timeout_s": 60.0})


class FriIO:
    """IiwaFRIArm behind SunriseIO's interface (kuka_hook_deploy.SimIO's chunk timing). See the module docstring."""

    def __init__(self, cfg, chunk_s=0.6, settle_s=0.4, live=None, force_limit=30.0, torque_limit=3.0,
                 approach_mm_s=50.0, sample_dt=D.SAMPLE_DT, log=print):
        IiwaFRIArm, self._wrench_fn, _, self.model = load_cable_assembly()
        self.log, self.live, self.approach_mm_s = log, live, approach_mm_s
        self.chunk_s, self.settle_s, self.dt = chunk_s, settle_s, sample_dt
        self.force_limit, self.torque_limit = force_limit, torque_limit
        self.q_lo, self.q_hi = -np.deg2rad(D.IIWA14_LIMITS_DEG), np.deg2rad(D.IIWA14_LIMITS_DEG)
        if cfg.get_path("robot.fri.sdk", "pyfri").endswith(".py"):
            os.environ["PYTHONPATH"] = os.pathsep.join([str(CABLE_ASSEMBLY), os.environ.get("PYTHONPATH", "")])
        fri = cfg.section("robot").get("fri") or {}
        p = fri.get("hook_payload") or cfg.section("robot").get("payload") or {}
        self.payload = ((float(p["mass_kg"]), np.asarray(p.get("cog_m", (0, 0, 0)), dtype=float))
                        if fri.get("compensate_payload") and p.get("mass_kg") else None)
        self.damping = float(fri.get("wrench_damping", 0.005))
        log(f"FRI: waiting up to {fri.get('connect_timeout_s', 60):.0f} s for the controller "
            f"({fri.get('host') or 'any host'}, UDP {fri.get('port', 30200)}): start LBRServer on the smartPAD")
        self.arm = IiwaFRIArm(cfg)
        self._check_readings()
        self.arm.add_guard(self._guard)
        self.t, self.gripper_contact = 0.0, False
        self.clear, self.min_table_mm = None, np.inf
        self.collide_mm = None  # with clear: refuse any path that would bring the arm this close to the table
        self.planner = None  # a kuka_hook_deploy.ArmPlanner: streamed paths' joints from it (else the arm angle held)
        self.T_cmd = None
        self._rec, self._samples, self._recent = False, [], []
        self._guard_ref, self.tripped = None, None
        self._drv = sys.modules[type(self.arm).__module__].drv
        self._link_q, self._link_prev, self._link_hist = None, None, []
        self._link_recent = collections.deque()  # (time, s without a cycle, cycles missing) over LINK_WINDOW_S
        self._link_said, self._link_unsaid = -np.inf, 0
        self._link_gap = None  # the gap without cycles in progress: reported when cycles resume
        self._link_n = dict(checks=0, late=0, worst=0.0, cycles=0, missing=0, span=0.0, period=0.0)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._monitor = threading.Thread(target=self._watch, name="fri-monitor", daemon=True)
        self._monitor.start()

    # ---- state
    def _check_readings(self):
        """Refuse an FRI session whose joint readings cannot be the arm's, before anything is commanded from them:
        all seven alike (pyFRI under numpy 2), outside the joint limits, or off the driver's commanded joints."""
        s = self.arm._state()
        q, q_cmd = np.asarray(s.q, dtype=float), np.asarray(s.q_cmd, dtype=float)
        self.log(f"FRI joints {np.round(np.degrees(q), 1).tolist()} deg: they should match the smartPAD's axis display")
        why = None
        if np.ptp(q) < np.deg2rad(0.1):
            why = "all seven joints read alike"
        elif np.any(q < self.q_lo) or np.any(q > self.q_hi):
            why = "a joint reads outside its limits"
        elif np.max(np.abs(q - q_cmd)) > np.deg2rad(float(os.environ.get("FRI_CMD_GAP_DEG", 2.0))):
            # FRI_CMD_GAP_DEG (2026-12-13, user-approved; default 2.0 as before): under the controller's Cartesian
            # impedance a run stopped mid-move, or with the tool pressed on a part, leaves the arm at rest a few degrees
            # off its set point in a joint (clip over LBRServer: 2.2-2.3 deg) while the readings are sound. The clip
            # launcher's environment (sim_local/clip_fri/auto/run_env) sets 6.
            why = f"the measured joints are {np.degrees(np.max(np.abs(q - q_cmd))):.1f} deg off the commanded ones"
        if why is not None:
            self.arm.disconnect()
            raise D.RobotFault(f"FRI joint readings implausible ({why}); session closed. Stop LBRServer on the "
                               "smartPAD and check this env's pyFRI and numpy (< 2).")

    def _reading(self, s):
        """(flange pose, wrench on the robot: force and moment about the flange, flange frame) from one state."""
        q = np.asarray(s.q, dtype=float)
        T = self.model.fk(q)
        w = self._wrench_fn(self.model, q, s.tau_ext, self.damping, self.payload)  # base frame
        R = T[:3, :3]
        return q, T, np.concatenate([R.T @ w[:3], R.T @ w[3:]])

    def _watch(self):
        """Every sample_dt: the live view, the chunk's samples, the guard's window, the link."""
        t0, k = time.monotonic(), 0
        while not self._stop.is_set():
            try:
                t_ask = time.monotonic()  # before the read: a delay in it only shortens the gap seen (no false alarm)
                s = self.arm._state()
                try:  # kept apart: the link report must never cost the guard or a chunk a sample
                    self._watch_link(s, t_ask)
                except Exception as exc:  # noqa: BLE001
                    if not getattr(self, "_link_failed", False):
                        self._link_failed = True
                        self.log(f"  [link] link monitor error (samples unaffected): {exc!r}")
                q, T, raw = self._reading(s)
                now = time.monotonic()
                with self._lock:
                    self._recent = (self._recent + [raw])[-GUARD_MEDIAN:]
                    if self._rec:
                        self._samples.append((now, T, raw))
                if self.live is not None:
                    self.live.send_joints(q)
            except Exception:  # noqa: BLE001 -- the arm mid-teardown; the next read tells
                pass
            k += 1
            time.sleep(max(0.0, t0 + k * self.dt - time.monotonic()))

    def _watch_link(self, s, t_ask):
        """The link as this PC sees it (module docstring, THE LINK), from the driver's stamps: the time since its last
        cycle (each cycle answers one controller packet), the cycles that never came, and the controller's rating.
        A gap is reported when cycles resume, once its lost packets can be counted."""
        session = int(s.session)
        if session < self._drv.MONITORING_WAIT:  # IDLE or nothing heard yet: the controller sends nothing
            self._link_end_gap(t_ask, 0, ended=True)
            self._link_prev = None
            return
        P, c, t = float(s.sample_time), int(s.cycle), float(s.time)
        if P <= 0.0:
            return
        gap, missing, n = max(0.0, t_ask - t), 0, self._link_n
        resumed = self._link_prev is not None and c > self._link_prev[0]
        if resumed:
            dc, dt = c - self._link_prev[0], t - self._link_prev[1]
            missing = max(0, int(round(dt / P)) - dc)  # a late packet still gets its cycle; a lost one does not
            n["cycles"] += dc
            n["span"] += dt
        self._link_prev = (c, t)
        late = gap > LINK_LATE * P
        n["checks"] += 1
        n["late"] += int(late)
        n["missing"] += missing
        n["worst"] = max(n["worst"], gap)
        n["period"] = P
        self._link_recent.append((t_ask, gap, missing))
        while self._link_recent and t_ask - self._link_recent[0][0] > LINK_WINDOW_S:
            self._link_recent.popleft()
        where = f"{self._drv.SESSION_NAMES.get(session, session)}, link {link_name(s.quality)}"
        if resumed and (self._link_gap is not None or missing):
            if self._link_gap is None:  # lost packets in a gap that fell between two checks
                self._link_gap = dict(worst=0.0, where=where, P=P)
            self._link_end_gap(t_ask, missing)
        if late:  # (a check can close one gap and see the next begin)
            g = self._link_gap or dict(worst=0.0)
            g.update(worst=max(g["worst"], gap), where=where, P=P)
            self._link_gap = g
        q = int(s.quality)
        if q != self._link_q:
            if self._link_q is not None:
                rec = list(self._link_recent)
                self.log(f"  [link] FRI link {link_name(self._link_q)} -> {link_name(q)} "
                         f"({self._drv.SESSION_NAMES.get(session, session)}); the last {LINK_WINDOW_S:.0f} s: longest "
                         f"without a cycle {max(r[1] for r in rec) * 1e3:.0f} ms, "
                         f"{sum(r[2] for r in rec)} packet(s) lost")
            self._link_hist.append(link_name(q))
            self._link_q = q

    def _link_end_gap(self, t_ask, missing, ended=False):
        """Report the gap in progress (at most every LINK_REPORT_S; the rest counted into the next report)."""
        g, self._link_gap = self._link_gap, None
        if g is None:
            return
        if t_ask - self._link_said < LINK_REPORT_S:
            self._link_unsaid += 1
            return
        what = [f"no FRI cycle for {g['worst'] * 1e3:.0f} ms"] if g["worst"] > 0 else []
        if ended:
            what.append("then the session ended")
        elif missing:
            what.append(f"{missing} packet(s) lost")
        else:
            what.append("none lost: answered late on this PC")
        more = f"; {self._link_unsaid} more since the last report" if self._link_unsaid else ""
        self.log(f"  [link] {', '.join(what)} (send period {g['P'] * 1e3:.0f} ms; {g['where']}){more}")
        self._link_said, self._link_unsaid = t_ask, 0

    def link_summary(self):
        """One line on the link over this connection (None if no session was heard)."""
        n = self._link_n
        if not n["checks"]:
            return None
        P = n["period"]
        hist = self._link_hist if len(self._link_hist) <= 8 else ["..."] + self._link_hist[-7:]
        return (f"[link] this connection: {n['span']:.0f} s of FRI cycles at {P * 1e3:.0f} ms; longest without a "
                f"cycle {n['worst'] * 1e3:.0f} ms, {n['late']} of {n['checks']} checks over {LINK_LATE * P * 1e3:.0f} "
                f"ms; {n['missing']} of {n['cycles'] + n['missing']} packets lost; link {' -> '.join(hist)}")

    def _guard(self):
        """IiwaFRIArm polls this every 10 ms of a move: True brakes the arm."""
        with self._lock:
            if self._guard_ref is None or len(self._recent) < GUARD_MEDIAN:
                return False
            w = np.median(np.array(self._recent), axis=0) - self._guard_ref
        f, m = float(np.linalg.norm(w[:3])), float(np.linalg.norm(w[3:]))
        if f > self.force_limit or m > self.torque_limit:
            self.tripped = f"guard: force {f:.1f} N" if f > self.force_limit else f"guard: torque {m:.2f} N m"
            return True
        return False

    def flange(self):
        return self.model.fk(np.asarray(self.arm._state().q, dtype=float))

    def joints(self):
        return np.asarray(self.arm._state().q, dtype=float)

    def commanding(self):
        """The arm can be commanded now: the driver running and the FRI session COMMANDING_ACTIVE (not after the
        app was paused or stopped on the smartPAD, or a safety stop, until LBRServer runs again)."""
        proc = self.arm._proc
        if proc is None or proc.poll() is not None:
            return False
        drv = sys.modules[type(self.arm).__module__].drv
        s = self.arm._chan.state.read()
        return s is not None and int(s.session) == drv.COMMANDING_ACTIVE

    def joints_cmd(self):
        return np.asarray(self.arm._state().q_cmd, dtype=float)

    def ik(self, T, q_near):
        q = self.model.ik(np.asarray(T, dtype=float), np.asarray(q_near, dtype=float), self.arm.joint_limits)
        return None if q is None else np.asarray(q, dtype=float)

    # ---- motion
    def _check_table(self, q_path, label):
        """Refuse (TableCollision, before anything moves) a joint path along which any link or the hook would come
        within collide_mm of the table: every configuration (0.17 ms each; a chunk has ~60)."""
        if self.clear is None or self.collide_mm is None or not len(q_path):
            return
        c = [self.clear(q) for q in q_path]
        low, floor = min(c), self.collide_mm
        ef = getattr(self, "escape_floor_mm", None)  # the campaign's table escape: an arm already below the limit may
        if ef is not None:                            # move off along a path it checked, down to this floor
            floor = min(floor, ef)
        if low < floor:
            raise D.TableCollision(f"{label}: the path would bring the arm {low:.0f} mm from the table "
                                   f"(limit {self.collide_mm:.0f} mm)")

    def _arm_guard(self):
        with self._lock:
            self._guard_ref = np.median(np.array(self._recent), axis=0) if self._recent else None
        self.tripped = None

    def _record(self, on):
        with self._lock:
            self._rec = on
            if on:
                self._samples = []
            return list(self._samples)

    def _pack(self, samples):
        if not samples:
            return {"t": np.zeros(0), "T": np.zeros((0, 4, 4)), "raw": np.zeros((0, 6))}
        t = np.array([s[0] for s in samples])
        self.t += float(t[-1] - t[0])
        return {"t": t - t[0] + self.t, "T": np.array([s[1] for s in samples]), "raw": np.array([s[2] for s in samples])}

    def follow(self, flange_path, times, label="path"):
        """Stream a timed flange path (from the arm's commanded pose on), guarded; (ok, samples while it ran).

        The path's own timing is kept: streamed as IiwaFRIArm's move_l streams its line (_stream_timed, setpoints
        sent ahead), the driver holding every setpoint to its velocity, acceleration and jerk limits (it lags and
        catches up within them where the path asks more). move_joint_path would instead stretch the whole path to a
        spline jerk estimate: a 12 deg turn about the crook, 0.6 s here, took 5.8 s."""
        s = self.arm._commanding(label)
        if s is None:
            raise D.RobotFault(f"{label}: the arm cannot be commanded (FRI session? see the [fri] lines)")
        q, q_path = np.asarray(s.q_cmd, dtype=float), [np.asarray(s.q_cmd, dtype=float)]
        if self.planner is not None:  # the arm angle steered off the limits, the wrist singularity, the table
            q_path += self.planner.path(q, flange_path, times)
            if q_path[-1] is None:
                raise D.RobotFault(f"{label}: no IK along the path (or it leaves the joint limits)")
        else:
            for T in flange_path:
                q = self.ik(T, q)
                if q is None:
                    raise D.RobotFault(f"{label}: no IK along the path (or it leaves the joint limits less the margin)")
                q_path.append(q)
        return self._stream(q_path, times, int(s.epoch), label)

    def self_motion(self, q_path, deg_s=20.0):
        """The elbow turned through q_path, a self-motion (every configuration at the flange pose of now: the flange
        and the hook stay put), at most deg_s of arm angle (2 deg between configurations) and 15 deg/s of any joint."""
        s = self.arm._commanding("self-motion")
        if s is None:
            raise D.RobotFault("self-motion: the arm cannot be commanded (FRI session? see the [fri] lines)")
        q_path = [np.asarray(s.q_cmd, dtype=float)] + [np.asarray(q, dtype=float) for q in q_path]
        dq = np.abs(np.diff(np.array(q_path), axis=0)).max(axis=1)
        dt = np.maximum(2.0 / deg_s, dq / np.deg2rad(15.0))
        self._stream(q_path, np.cumsum(dt), int(s.epoch), "self-motion")
        time.sleep(self.settle_s)

    def _stream(self, q_path, times, epoch, label):
        """q_path (the commanded joints first) streamed at times (s, one per configuration after the first), checked
        first: no jump between configurations, inside the joint limits, clear of the table."""
        q_path = np.array(q_path)
        jump = np.max(np.abs(np.diff(q_path, axis=0)))
        if jump > np.deg2rad(5.0):
            raise D.RobotFault(f"{label}: a {np.degrees(jump):.1f} deg joint jump along the path (a branch flip)")
        if not all(self.arm.joints_ok(x) for x in q_path):
            raise D.RobotFault(f"{label}: the path leaves the joint limits less the margin")
        for j, m in SING_DEG.items():
            low = float(np.degrees(np.abs(q_path[1:, j]).min()))
            if low < m:
                raise D.SingularityAhead(f"{label}: the path brings A{j + 1} to {low:.1f} deg (< {m:g}: a singularity)")
        self._check_table(q_path, label)
        times = np.concatenate([[0.0], np.asarray(times, dtype=float)])

        def sample(t):
            i = int(np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2))
            w = min(max((t - times[i]) / (times[i + 1] - times[i]), 0.0), 1.0)
            return q_path[i] + (q_path[i + 1] - q_path[i]) * w

        self._arm_guard()
        self._record(True)
        ok = self.arm._stream_timed(sample, float(times[-1]), epoch, label)
        samples = self._record(False)
        if not ok and self.tripped is None:
            raise D.RobotFault(f"{label}: the move failed (FRI session? see the [fri] lines)")
        return ok, samples

    def follow_poses(self, poses, mm_s=30.0, deg_s=30.0, label="path"):
        """A longer flange path (a retrace, a disassembly): from the commanded pose through `poses`, densified to 1 mm /
        0.5 deg steps and timed by its length at mm_s and deg_s (a half-cosine ramp at either end), guarded.
        Returns the samples; raises RobotFault if the guard tripped or the move failed."""
        pts = densify([self.model.fk(self.joints_cmd())] + list(poses))
        lin = np.array([np.linalg.norm(b[:3, 3] - a[:3, 3]) for a, b in zip(pts[:-1], pts[1:])]) * 1e3
        ang = np.array([np.degrees(rot_angle(a, b)) for a, b in zip(pts[:-1], pts[1:])])
        h = np.maximum(lin / mm_s, ang / deg_s)
        if not len(h) or h.sum() < 1e-6:
            return self._pack([])
        s = np.concatenate([[0.0], np.cumsum(h)]) / h.sum()  # path parameter at each pose, 0..1
        dur = max(float(h.sum()) * 1.25, 0.5)  # the ramps at either end: 25% longer than at full speed
        tt = np.linspace(0.0, dur, max(2, int(np.ceil(dur / self.dt)) + 1))[1:]
        u = 0.5 - 0.5 * np.cos(np.pi * tt / dur)  # half cosine in time, 0..1
        idx = np.clip(np.searchsorted(s, u, side="right") - 1, 0, len(pts) - 2)
        w = (u - s[idx]) / np.maximum(s[idx + 1] - s[idx], 1e-12)
        poses_t = [D.interp_tf(pts[i], pts[i + 1], min(max(x, 0.0), 1.0)) for i, x in zip(idx, w)]
        ok, samples = self.follow(poses_t, tt, label)
        smp = self._pack(samples)
        if not ok:
            self.last_trip = smp
            raise D.RobotFault(f"{label}: {self.tripped}")
        time.sleep(self.settle_s)
        self.T_cmd = np.array(poses[-1])
        return smp

    def move_path(self, path, speed=None):
        """With speed (mm/s): a longer path, timed by its length (follow_poses). Else a policy chunk: SimIO's
        minimum-jerk timing over chunk_s through the waypoints, then settle_s. The set point
        moves on from where it is (the commanded joints), as a Sunrise spline does: under impedance in contact the
        measured pose lies millimetres off it, and a path starting there would jump. The waypoints themselves are the
        policy's, made from the measured pose."""
        if speed is not None:
            return self.follow_poses(path, mm_s=float(speed), label="retrace")
        pts = [self.model.fk(self.joints_cmd())] + list(path)
        n = max(1, round(self.chunk_s / self.dt))
        poses, times = [], []
        for k in range(1, n + 1):
            tau = k / n
            s = tau ** 3 * (10 - 15 * tau + 6 * tau ** 2) * (len(pts) - 1)
            i = min(int(s), len(pts) - 2)
            poses.append(D.interp_tf(pts[i], pts[i + 1], s - i))
            times.append(k * self.dt)
        try:
            ok, samples = self.follow(poses, times, "chunk")
        except D.SingularityAhead as e:
            return self._undo_last(e)
        self.clean = getattr(self, "clean", 0) + 1  # chunks run since the last undo: 3 clear the undo count (a
        if self.clean >= 3:                         # deterministic policy that walks back into it is stopped)
            self.undos = 0
        self.T_prev_start = pts[0]  # where this chunk started: the pose an undo of it goes back to
        smp = self._pack(samples)
        if not ok:  # the in-motion guard braked the arm: run_episode ends the episode with this
            self.last_trip = smp
            raise D.RobotFault(self.tripped)
        time.sleep(self.settle_s)
        self.T_cmd = np.array(path[-1])
        if self.clear is not None and len(samples):
            q = self.joints()
            self.min_table_mm = min(self.min_table_mm, self.clear(q))
        return smp

    def move_to(self, T_bf, speed=None):
        """A straight line of the flange (stations, starts), guarded; speed in mm/s (default approach_mm_s, at most
        150)."""
        v = min(float(speed if speed is not None else self.approach_mm_s), 150.0) * 1e-3
        if self.clear is not None and self.collide_mm is not None:  # move_l plans its own joints: check the line
            q, q_path = self.joints_cmd(), [self.joints_cmd()]
            for T in densify([self.model.fk(q), np.asarray(T_bf, dtype=float)], 2e-3, np.deg2rad(1.0))[1:]:
                q = self.ik(T, q)
                if q is None:  # move_l refuses it
                    break
                q_path.append(q)
            self._check_table(np.array(q_path), "move_to")
        self._arm_guard()
        ok = self.arm.move_l(np.asarray(T_bf, dtype=float), speed=v, label="move_to")
        if not ok:
            raise D.RobotFault(self.tripped or "move_to: the line was refused or failed (see the [fri] lines)")
        time.sleep(self.settle_s)
        self.T_cmd = np.array(T_bf)

    def _undo_last(self, why):
        """The policy's next chunk would pass near a singularity: it is not run; the last chunk is undone instead (the
        arm back to where that chunk started, on the commanded path's joints), so the policy acts again from there.
        After SING_UNDO_MAX in a row, RobotFault ends the episode. Returns the undo's samples as the step's."""
        self.undos = getattr(self, "undos", 0) + 1
        self.clean = 0
        T_back = getattr(self, "T_prev_start", None)
        self.log(f"SINGULARITY AHEAD ({why}): chunk refused; undoing the last action "
                 f"({self.undos} / {SING_UNDO_MAX})")
        if self.live is not None:
            self.live.say(f"singularity ahead: chunk refused, last action undone ({self.undos})")
        if self.undos > SING_UNDO_MAX or T_back is None:
            raise D.RobotFault(f"singularity ahead, {self.undos - 1} undo(s) did not avoid it ({why})")
        pts = [self.model.fk(self.joints_cmd()), T_back]
        n = max(1, round(self.chunk_s / self.dt))
        poses = [D.interp_tf(pts[0], pts[1], (k / n) ** 3 * (10 - 15 * (k / n) + 6 * (k / n) ** 2)) for k in range(1, n + 1)]
        ok, samples = self.follow(poses, [k * self.dt for k in range(1, n + 1)], "undo")
        smp = self._pack(samples)
        if not ok:
            self.last_trip = smp
            raise D.RobotFault(self.tripped)
        time.sleep(self.settle_s)
        self.T_cmd = np.array(T_back)
        self.T_prev_start = None  # one level of undo: a second refusal in a row ends at the same pose's predecessor
        return smp

    def sample_static(self):
        self._record(True)
        time.sleep(0.3)
        return self._pack(self._record(False))

    def close(self):
        self._stop.set()
        self._monitor.join(timeout=0.5)
        msg = self.link_summary()
        if msg:
            self.log(f"  {msg}")
        self.arm.disconnect()
