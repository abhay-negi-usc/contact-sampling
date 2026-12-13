#!/usr/bin/env python3
"""The hook cell in Newton (MuJoCo-Warp solver, SDF mesh contact), modelled as cable-assembly's sim/newton_bnc models
its BNC pair: the hook and the eyelet from their CAD, the hook on the arm's Cartesian impedance; and the hook policy
run on it through kuka_hook_deploy's loop (run_episode, the table limit, the guards, the tare, the pull test: the
robot's code, with NewtonIO in place of SunriseIO). Watch it, the robot or a recording in kuka_hook_newton_view.py.

THE ARM is not simulated link by link. Sunrise holds the flange in Cartesian impedance about the flange (HOOK_LOW:
1000 N/m, 25 N m/rad, damping ratio 0.7), so what the hook feels is that spring and the arm's reflected mass: one
D6 joint from the world to the flange, driven to the commanded flange pose, with the hook fixed on the flange at
--flange-to-hook. Gravity is off (Sunrise's load data carries the hook). The D6 is laid in the eyelet's axes with
its angles in y, x, z order: the policy pitches the hook 75-120 deg about the eyelet's y, which in x, y, z order
would cross the middle angle's 90 deg lock. The joints, for the joint guard, the table limit and the viewer, are
solved from the flange pose (kuka_hook_live.Chain, the robot-validated chain), each from the last: the elbow
follows the flange as Sunrise's Cartesian motions keep it.

THE PARTS: assets/hook/{hook,eyelet}.stl (inches; turned about their z as hook_eyelet_model does) as SDF mesh
colliders, the hook on the flange, the eyelet static at --success-flange x --flange-to-hook (the calibrated seat),
and the table as a static box with its top at --table-mm. The arm's links are not colliders: the table limit keeps
them --table-margin above it from the clearance, as on the robot.

TIMING as SimIO: 1 kHz physics; a chunk runs its flange waypoints with a minimum-jerk profile over 0.6 s, then holds
0.4 s; samples every 10 ms while it runs. The physics runs in 10 ms blocks (ten ticks, one CUDA graph, the target
held per block), each followed by its sample. The reading is the impedance spring's wrench (the contact wrench on the
robot once settled), flange frame, Sunrise's sign.

REAL TIME by default: the physics is held to the wall clock (never ahead of it) and the arm streamed to the viewer
every 10 ms as it moves (100 Hz, over the viewer's 60 fps), so a run takes as long as on the robot and is watched as
it happens. --fast: as fast as it
goes (~3x real time), for evaluations; the viewer then shows each chunk after it ran.

CLOSED-LOOP ESTIMATION (--estimator smc): kuka_hook_smc's protocol in place of run_episode, as the robot's campaign
runs it (explore, an SMC estimate from the contacts, retrace, assemble re-estimating); the viewer's estimated eyelet follows the
belief.

    /media/rp/Elements1/abhay_ws/envs/newton_hook/bin/python scripts/kuka_hook_newton.py run \
        --flange-to-hook ... --success-flange ... --eval-set SET.npz --cases 0-9 --error-scale 0
    hook_rl/deploy/hardware_v7.sh newton [--cases 0-3] [--error-scale 0.5]     (this cell's mount and seat)
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import trimesh
import warp as wp
from scipy.spatial.transform import Rotation

import newton
import kuka_hook_deploy as D
import kuka_hook_live as L
import kuka_hook_smc as S

PARTS = Path(__file__).resolve().parents[1] / "assets" / "hook"
INCH, HOOK_YAW_DEG, EYELET_YAW_DEG = 0.0254, 180.0, 90.0  # hook_eyelet_model's (it imports mujoco)
IMPEDANCE = {"HOOK_LOW": (1000.0, 25.0), "LOW": (210.0, 13.5), "HIGH": (3000.0, 200.0)}  # kuka_sunrise/common.py
DAMPING_RATIO = 0.7  # Sunrise's default
FRICTION = 0.5  # hook_rl_env.FRICTION, as kuka_hook_sim
PHYSICS_DT = 1e-3
BLOCK_TICKS = round(D.SAMPLE_DT / PHYSICS_DT)  # physics ticks per step() (and per sample): one CUDA graph
EULER = "YXZ"  # the D6's angular axes y, x, z: R = Ry(a) Rx(b) Rz(c) (scipy's intrinsic YXZ)
SEED_Q_DEG = (-17.7, 74.6, 21.0, -80.1, -99.3, 108.0, -12.5)  # the arm at the cell's start (robot_v7, 2026-11-02)


def part_mesh(name, yaw_deg, sdf):
    """A part's STL in its frame (m), as a newton.Mesh; with sdf, its signed distance field built (cached)."""
    m = trimesh.load(PARTS / f"{name}.stl", force="mesh")  # processed: vertices merged, a closed surface
    v = (m.vertices * INCH) @ Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix().T
    mesh = newton.Mesh(v.astype(np.float32), np.asarray(m.faces, dtype=np.int32).reshape(-1))
    if sdf:
        mesh.build_sdf(max_resolution=sdf["resolution"], narrow_band_range=(-0.002, 0.002), margin=sdf["gap"])
    return mesh


def tf_wp(T):
    return wp.transform(wp.vec3(*map(float, T[:3, 3])), wp.quat(*map(float, Rotation.from_matrix(T[:3, :3]).as_quat())))


def tf_np(x):
    """A 4x4 from Warp's transform layout (p, quat x y z w)."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.from_quat(x[3:7]).as_matrix(), x[:3]
    return T


class NewtonCell:
    """One world: the flange on a D6 impedance spring with the hook on it, the eyelet and the table static."""

    def __init__(self, T_fh, T_eyelet, table_mm, impedance="HOOK_LOW", mass=3.0, inertia=0.03, contact_ke=1.0e6,
                 contact_kd=158.0, gap=3e-4, sdf_resolution=256, device="cuda:0"):
        wp.init()
        self.T_fh, self.T_eyelet, self.device = T_fh, T_eyelet, device
        k_lin, k_rot = IMPEDANCE[impedance]
        cfg = newton.ModelBuilder.ShapeConfig(mu=FRICTION, ke=contact_ke, kd=contact_kd, gap=gap, density=0.0,
                                              mu_torsional=0.0, mu_rolling=0.0)
        sdf = {"resolution": sdf_resolution, "gap": gap}
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        b.default_shape_cfg = cfg
        self.eyelet_shape = b.add_shape_mesh(-1, xform=tf_wp(T_eyelet), mesh=part_mesh("eyelet", EYELET_YAW_DEG, sdf),
                                             cfg=cfg, label="eyelet")
        x0, x1, y0, y1 = -0.3, 1.2, -1.0, 0.8
        self.table_shape = b.add_shape_box(-1, xform=wp.transform(wp.vec3((x0 + x1) / 2, (y0 + y1) / 2, table_mm * 5e-4),
                                                                   wp.quat_identity()),
                                           hx=(x1 - x0) / 2, hy=(y1 - y0) / 2, hz=table_mm * 5e-4, cfg=cfg, label="table")
        # the flange: the arm's reflected mass at the flange point (impedance centre)
        I = inertia
        self.flange_body = b.add_link(xform=wp.transform_identity(), mass=mass, inertia=wp.mat33(I, 0, 0, 0, I, 0, 0, 0, I),
                                      lock_inertia=True, label="flange")
        self.hook_shape = b.add_shape_mesh(self.flange_body, xform=tf_wp(T_fh), mesh=part_mesh("hook", HOOK_YAW_DEG, sdf),
                                           cfg=cfg, label="hook")
        Dof = newton.ModelBuilder.JointDofConfig
        kd_lin, kd_rot = 2 * DAMPING_RATIO * math.sqrt(k_lin * mass), 2 * DAMPING_RATIO * math.sqrt(k_rot * I)
        lin = [Dof(axis=a, target_ke=k_lin, target_kd=kd_lin) for a in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
        ang = [Dof(axis=a, target_ke=k_rot, target_kd=kd_rot) for a in ((0, 1, 0), (1, 0, 0), (0, 0, 1))]
        # the D6 in the eyelet's axes, at the base origin: its q is the flange pose (position, YXZ angles) there
        self.T_parent = D.make_tf(T_eyelet[:3, :3], np.zeros(3))
        j = b.add_joint_d6(-1, self.flange_body, linear_axes=lin, angular_axes=ang, parent_xform=tf_wp(self.T_parent),
                           child_xform=wp.transform_identity(), label="arm")
        b.add_articulation([j])
        b.add_shape_collision_filter_pair(self.eyelet_shape, self.table_shape)
        self.model = b.finalize(device=device)
        self.model.rigid_contact_max = 1024
        self.pipeline = newton.CollisionPipeline(self.model, reduce_contacts=True, rigid_contact_max=1024,
                                                 broad_phase="explicit")
        self.solver = newton.solvers.SolverMuJoCo(self.model, use_mujoco_contacts=False, solver="newton",
                                                  integrator="implicitfast", cone="elliptic", njmax=2000, nconmax=1024,
                                                  iterations=20, ls_iterations=50, impratio=1.0)
        self.s0, self.s1 = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.contacts = self.pipeline.contacts()
        self.k = (k_lin, k_rot)
        self.graph = None

    # the D6's coordinates <-> the flange pose in the base frame
    def q_of(self, T_bf, near=None):
        T = D.inv_tf(self.T_parent) @ T_bf
        e = Rotation.from_matrix(T[:3, :3]).as_euler(EULER)
        if near is not None:  # unwrap onto the current angles
            e = near[3:6] + (e - near[3:6] + np.pi) % (2 * np.pi) - np.pi
        return np.concatenate([T[:3, 3], e])

    def T_of(self, q):
        return self.T_parent @ D.make_tf(Rotation.from_euler(EULER, q[3:6]).as_matrix(), q[:3])

    def flange(self):
        return tf_np(self.s0.body_q.numpy()[self.flange_body])

    def set_target(self, T_bf):
        q = self.s0.joint_q.numpy()
        self.target = self.q_of(T_bf, q)
        self.control.joint_target_q.assign(self.target.astype(np.float32))
        self.T_target = T_bf

    def place(self, T_bf):
        """The flange put at T_bf at rest (no dynamics), the target with it."""
        q = self.q_of(T_bf)
        self.s0.joint_q.assign(q.astype(np.float32))
        self.s0.joint_qd.zero_()
        newton.eval_fk(self.model, self.s0.joint_q, self.s0.joint_qd, self.s0)
        self.solver.reset(self.s0, flags=0)  # the warm start only: the default resets MuJoCo's pose to zero
        self.set_target(T_bf)

    def _block(self):
        for _ in range(BLOCK_TICKS):
            self.pipeline.collide(self.s0, self.contacts)
            self.solver.step(self.s0, self.s1, self.control, self.contacts, PHYSICS_DT)
            self.s0.assign(self.s1)

    def step(self):
        """BLOCK_TICKS physics ticks (10 ms) as one CUDA graph: one launch and, read after it, one sync. Per tick, the
        syncs alone kept a run under real time with the viewer drawing on the same GPU (30 s of motion took 74 s)."""
        if self.graph is None and wp.get_device(self.device).is_cuda:
            self._block()  # first: compile outside the capture
            with wp.ScopedCapture(device=self.device) as cap:
                self._block()
            self.graph = cap.graph
            return
        if self.graph is not None:
            wp.capture_launch(self.graph)
        else:
            self._block()

    def spring_wrench(self):
        """The impedance spring's wrench on the flange (base frame, torque about the flange): minus the contact's,
        once settled."""
        T = self.flange()
        f = self.k[0] * (self.T_target[:3, 3] - T[:3, 3])
        tau = self.k[1] * Rotation.from_matrix(self.T_target[:3, :3] @ T[:3, :3].T).as_rotvec()
        return np.concatenate([f, tau])


class NewtonIO:
    """NewtonCell behind SunriseIO's interface (kuka_hook_deploy.SimIO's timing). live: a kuka_hook_live.LiveView.

    realtime: the physics kept to the wall clock (checked every 10 ms of it), never ahead of it; time the run spends
    outside the physics (the policy, the log) passes as it does on the robot, between motions. The joints are then
    streamed while the arm moves, every stream_dt; else each chunk is streamed after it ran (at its own pace).

    offset (mm, deg; base frame, the rotation about the flange): added to every target the spring is driven to and
    absent from the reading, as the robot's settled offset is from its wrench estimate (ModelMatch's docstring)."""

    def __init__(self, cell, chunk_s=0.6, settle_s=0.4, seed_q_deg=SEED_Q_DEG, live=None, realtime=True,
                 stream_dt=D.SAMPLE_DT, offset=None):
        self.cell, self.live, self.realtime = cell, live, realtime
        off = np.zeros(6) if offset is None else np.asarray(offset, dtype=float)
        self.offset = None if not off.any() else (Rotation.from_rotvec(np.deg2rad(off[3:])).as_matrix(), off[:3] * 1e-3)
        self.T_d = None
        self.chunk_ticks, self.settle_ticks = round(chunk_s / D.SAMPLE_DT), round(settle_s / D.SAMPLE_DT)  # blocks
        self.chain = L.Chain()
        self.planner = None  # a kuka_hook_deploy.ArmPlanner: the arm's joints as FriIO's (else Chain.ik from the last)
        self.q = np.deg2rad(seed_q_deg)
        self.q_lo, self.q_hi = -np.deg2rad(D.IIWA14_LIMITS_DEG), np.deg2rad(D.IIWA14_LIMITS_DEG)
        self.t, self.gripper_contact = 0.0, False
        self.clear, self.min_table_mm = None, np.inf
        self.anchor = None  # (sim time, wall time) the physics is kept to
        self.stream_every = max(1, round(stream_dt / D.SAMPLE_DT))

    def pace(self):
        """Hold the physics to the wall clock: wait when ahead of it; when behind (the run was busy outside the
        physics, or a tick took longer than real time), re-anchor rather than run fast to catch up."""
        now = time.monotonic()
        if self.anchor is None:
            self.anchor = (self.t, now)
            return
        ahead = (self.t - self.anchor[0]) - (now - self.anchor[1])
        if ahead > 0:
            time.sleep(ahead)
        elif ahead < -0.02:
            self.anchor = (self.t, now)

    def flange(self):
        return self.cell.flange()

    def solve_q(self, T, q_ref=None):
        """The arm's joints at flange pose T: Chain.ik from the last; with a planner, at the arm angle of q_ref (the
        commanded joints, which the robot's null space follows) or else of the last joints, as FriIO commands them."""
        if self.planner is None:
            return self.chain.ik(T, self.q)
        ref = self.q if q_ref is None else q_ref
        psi = self.planner.K.arm_angle(ref)
        q = None if psi is None else self.planner.solve(T, psi, ref)
        return q if q is not None else self.chain.ik(T, self.q)

    def joints(self):
        self.q = self.solve_q(self.cell.flange())
        if self.live is not None:
            self.live.joints(self.q)
        return self.q.copy()

    def reading(self):
        T = self.cell.flange()
        w = -self.cell.spring_wrench()  # the contact's wrench on the robot (Sunrise's sign)
        R = T[:3, :3]
        return T, np.concatenate([R.T @ w[:3], R.T @ w[3:]])

    def tick(self, T_d, out, q_ref=None):
        """One block: SAMPLE_DT (10 ms) of physics with the target held at T_d, then the sample (q_ref: the planned
        joints for T_d, whose arm angle the arm's joints take)."""
        self.T_d = T_d
        if self.offset is not None:
            T_d = D.make_tf(self.offset[0] @ T_d[:3, :3], T_d[:3, 3] + self.offset[1])
        self.cell.set_target(T_d)
        self.cell.step()
        self.t += D.SAMPLE_DT
        if self.realtime:
            self.pace()
        stream = self.realtime and self.live is not None and round(self.t / D.SAMPLE_DT) % self.stream_every == 0
        if self.clear is not None or stream:
            self.q = self.solve_q(self.cell.flange(), q_ref)
        if stream:
            self.live.send_joints(self.q)  # from this thread: a worker woken at 100 Hz stalls the physics
        if self.clear is not None:
            self.min_table_mm = min(self.min_table_mm, self.clear(self.q))
            margin = np.minimum(self.q - self.q_lo, self.q_hi - self.q)
            if margin.min() < np.deg2rad(1.0):  # Sunrise stops the robot
                raise D.RobotFault(f"joint limit A{int(np.argmin(margin)) + 1}")
        if out is not None:
            T, raw = self.reading()
            out["t"].append(self.t), out["T"].append(T), out["raw"].append(raw)

    @staticmethod
    def pack(out):
        return {"t": np.array(out["t"]).reshape(-1), "T": np.array(out["T"]).reshape(-1, 4, 4),
                "raw": np.array(out["raw"]).reshape(-1, 6)}

    def follow_poses(self, poses, mm_s=30.0, deg_s=30.0, label="path"):
        """FriIO.follow_poses here: from where the flange is through `poses`, timed by length at mm_s / deg_s with a
        half-cosine ramp at either end (25% longer than at full speed), every 10 ms block sampled, then settle_ticks."""
        pts = [self.cell.flange()] + [np.asarray(T, dtype=float) for T in poses]
        lin = np.array([np.linalg.norm(b[:3, 3] - a[:3, 3]) for a, b in zip(pts[:-1], pts[1:])]) * 1e3
        ang = np.array([np.degrees(Rotation.from_matrix(b[:3, :3] @ a[:3, :3].T).magnitude()) for a, b in zip(pts[:-1], pts[1:])])
        h = np.maximum(lin / mm_s, ang / deg_s)
        out = {"t": [], "T": [], "raw": []}
        if not len(h) or h.sum() < 1e-6:
            return self.pack(out)
        sp = np.concatenate([[0.0], np.cumsum(h)]) / h.sum()
        dur = max(float(h.sum()) * 1.25, 0.05)
        tt = np.arange(1, max(2, int(np.ceil(dur / D.SAMPLE_DT))) + 1) * D.SAMPLE_DT
        u = 0.5 - 0.5 * np.cos(np.pi * np.minimum(tt / dur, 1.0))
        idx = np.clip(np.searchsorted(sp, u, side="right") - 1, 0, len(pts) - 2)
        w = (u - sp[idx]) / np.maximum(sp[idx + 1] - sp[idx], 1e-12)
        targets = [D.interp_tf(pts[i], pts[i + 1], min(max(x, 0.0), 1.0)) for i, x in zip(idx, w)]
        plan = [None] * len(targets)
        if self.planner is not None:
            plan = self.planner.path(self.q, targets, list(tt))
            if plan[-1] is None:
                raise D.RobotFault(f"{label}: no IK along the path (or it leaves the joint limits)")
            jump = np.max(np.abs(np.diff(np.array([self.q] + plan), axis=0)))
            if jump > np.deg2rad(5.0):
                raise D.RobotFault(f"{label}: a {np.degrees(jump):.1f} deg joint jump along the path (a branch flip)")
        for T_d, q_ref in zip(targets, plan):
            self.tick(T_d, out, q_ref)
        for _ in range(self.settle_ticks):
            self.tick(targets[-1], None, plan[-1])
        smp = self.pack(out)
        if self.live is not None and not self.realtime:
            self.live.path(smp["t"], smp["T"])
        return smp

    def move_path(self, path, speed=None):
        if speed is not None:  # FriIO: a longer path timed by its length
            return self.follow_poses(path, mm_s=float(speed), label="retrace")
        pts = [self.cell.flange()] + list(path)  # from where the flange is (the target restarts there)
        out = {"t": [], "T": [], "raw": []}
        poses = []
        for k in range(1, self.chunk_ticks + 1):
            tau = k / self.chunk_ticks
            s = tau ** 3 * (10 - 15 * tau + 6 * tau ** 2) * (len(pts) - 1)
            i = min(int(s), len(pts) - 2)
            poses.append(D.interp_tf(pts[i], pts[i + 1], s - i))
        plan = [None] * len(poses)
        if self.planner is not None:  # FriIO's joint path, from the arm's joints now
            plan = self.planner.path(self.q, poses, [k * D.SAMPLE_DT for k in range(1, len(poses) + 1)])
            if plan[-1] is None:
                raise D.RobotFault("chunk: no IK along the path (or it leaves the joint limits)")
            jump = np.max(np.abs(np.diff(np.array([self.q] + plan), axis=0)))
            if jump > np.deg2rad(5.0):  # FriIO.follow's check
                raise D.RobotFault(f"chunk: a {np.degrees(jump):.1f} deg joint jump along the path (a branch flip)")
        for T_d, q_ref in zip(poses, plan):
            self.tick(T_d, out, q_ref)
        for _ in range(self.settle_ticks):
            self.tick(T_d, None, plan[-1])
        smp = self.pack(out)
        if self.live is not None and not self.realtime:  # real time: already streamed as it ran
            self.live.path(smp["t"], smp["T"])
        return smp

    def self_motion(self, q_path, deg_s=20.0):
        """The elbow turned through q_path at the flange pose of now (FriIO.self_motion): only the joints change
        here, as the arm's links are not simulated."""
        self.q = np.asarray(q_path[-1], dtype=float)
        if self.live is not None:
            self.live.joints(self.q)

    def move_to(self, T_bf, speed=None):
        """Placed (free-space stations and starts), then settled."""
        self.cell.place(T_bf)
        self.q = self.solve_q(T_bf)
        for _ in range(20):  # 0.2 s
            self.tick(T_bf, None)
        if self.live is not None:
            self.live.joints(self.q)

    def sample_static(self):
        T = self.T_d if self.T_d is not None else self.cell.T_target
        out = {"t": [], "T": [], "raw": []}
        for _ in range(30):  # 0.3 s
            self.tick(T, out)
        return self.pack(out)


def kuka(v):
    return D.kuka_tf(np.asarray(v[:3]) * 1e-3, v[3:])


def jsonable(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


def cmd_run(args):
    from hook_warp_contact import WarpContact

    pol = D.Policy(args.policy)
    T_fh = kuka(args.flange_to_hook)
    T_true = kuka(args.success_flange) @ T_fh
    out_dir = args.out_dir or D.BULK / f"newton_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    logf = open(out_dir / "session.log", "a")
    live = L.from_address(args.live_view)

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()
        if live is not None and msg.strip():
            live.say(msg.strip().splitlines()[-1])

    t0 = time.time()
    cell = NewtonCell(T_fh, T_true, args.table_mm, impedance=args.impedance, mass=args.mass,
                      contact_ke=args.contact_ke, sdf_resolution=args.sdf_resolution)
    log(f"Newton cell: {args.impedance}, mass {args.mass} kg, contact ke {args.contact_ke:g}, SDF {args.sdf_resolution}; "
        f"built in {time.time() - t0:.1f} s; {'as fast as it goes' if args.fast else 'real time'}"
        + (f"; emulated offset {args.emulate_offset}" if args.emulate_offset else "")
        + ("; model matching" if args.model_match else ""))
    io = NewtonIO(cell, live=live, realtime=not args.fast, offset=args.emulate_offset)
    geo = WarpContact(verbose=False)
    guard = D.Guard(pol.bounds_mm, io.q_lo, io.q_hi, args.joint_margin, args.force_limit, args.torque_limit)
    io.clear = D.Clearance(args.arm_points, T_fh, args.table_mm)
    table = (io.clear, args.table_mode, args.table_margin) if args.table_mode != "none" else None
    if args.arm_plan != "chain":  # the robot's joints (FriIO): the arm angle held, or planned
        io.planner = D.ArmPlanner(io.clear, active=args.arm_plan == "plan")
        log(f"arm joints: cable-assembly's analytic ik, the arm angle {'planned (ArmPlanner)' if io.planner.active else 'held'}")
    est, est_cfg = S.start(args, log)
    if est_cfg is not None:  # --chunk-s / --settle-s
        S.apply_timing(io, est_cfg)
    z = np.load(args.eval_set)
    recs = []
    for case in args.cases:
        pos, quat, err = z["pos"][case], z["quat"][case], z["err"][case] * args.error_scale
        T_base_bel = T_true @ D.inv_tf(D.error_tf(err))
        T_bel_hook0 = D.make_tf(Rotation.from_quat(quat, scalar_first=True).as_matrix(), np.asarray(pos) * 1e-3)
        T_start = T_base_bel @ T_bel_hook0 @ D.inv_tf(T_fh)
        rec = {"case": int(case), "belief_error": np.round(err, 2).tolist()}
        if live is not None:
            live.belief(T_base_bel)
        log(f"\n=== episode {len(recs)} (eval case {case}): belief error {np.round(err, 1)} (mm, deg)")
        H0 = D.inv_tf(T_true) @ T_start @ T_fh
        sep0 = float(geo.separation(np.concatenate([H0[:3, 3] * 1e3, np.degrees(Rotation.from_matrix(H0[:3, :3]).as_rotvec())])[None])[0])
        if sep0 < 0.0:
            log(f"start in collision ({sep0:.1f} mm)")
            recs.append({**rec, "outcome": "start in collision", "success": False})
            continue
        io.q = np.deg2rad(SEED_Q_DEG)
        io.move_to(T_start)
        if io.planner is not None and io.planner.active:  # the robot's per-trial elbow reconfiguration
            D.reconfigure(io, io.planner, T_start, D.path_ahead(pol, T_base_bel, T_fh, T_start, T_start), log)
        match = D.model_match(args, log)
        if match is not None:
            misses = match.approach(io, T_start)
            log(f"approach: landed {misses[0][0]:.1f} mm, {misses[0][1]:.2f} deg from the start; {len(misses) - 1} "
                f"re-send(s), now {misses[-1][0]:.1f} mm, {misses[-1][1]:.2f} deg")
        wm = D.WrenchModel(sign=1.0)
        size, ok, smp0 = D.tare(io, wm)
        start_table = io.clear(io.joints())
        io.min_table_mm = start_table
        if table is not None and start_table < args.table_margin:
            log(f"start too close to the table ({start_table:.0f} mm)")
            recs.append({**rec, "outcome": "start too close to the table", "success": False})
            continue
        t_ep, w0 = io.t, time.time()
        info = {}
        try:
            if est is not None:
                end, steps, chunks, info = S.explore_episode(
                    pol, io, T_fh, T_base_bel, wm, guard, args.max_steps, smp0, est, est_cfg, case, log, table, match,
                    live, T_true, S.plot_paths(out_dir, f"episode_{len(recs):03d}", f"episode {len(recs)} (eval case "
                                               f"{case}): belief error {np.round(err, 1)} (x, y, z mm, rotation vector deg)", est_cfg),
                    clock=lambda: io.t)  # the cell's time: --fast runs ~3x the wall clock
            else:
                end, steps, chunks = D.run_episode(pol, io, T_fh, T_base_bel, wm, guard, args.max_steps, smp0, log=log,
                                                   table=table, match=match, clock=lambda: io.t,
                                                   deadline=None if args.trial_s is None else io.t + args.trial_s)
        except D.RobotFault as e:
            end, steps, chunks = f"robot fault: {e}", [], []
        seated, seat, rot, link = pol.judge(D.inv_tf(T_true) @ io.flange() @ T_fh)
        rec.update(end=end, steps=sum("n_samples" in s for s in steps), seated=bool(seated), seat_mm=seat,
                   rotation_deg=rot, linking=link, sim_s=io.t - t_ep, wall_s=time.time() - w0,
                   min_table_mm=io.min_table_mm, start_table_mm=start_table,
                   peak_force=max([s.get("peak_force", 0.0) for s in steps] + [0.0]), **S.est_record(info))
        if end == "declared done":
            rec["pull_caught"], rec["pull_moved_mm"], rec["pull_fz_n"] = D.pull_test(io, wm, T_fh)
        rec["success"] = bool(end == "declared done" and rec.get("pull_caught"))
        rec["outcome"] = "assembled" if rec["success"] else end
        log(json.dumps(rec, default=jsonable))
        recs.append(rec)
        if steps:
            np.savez(out_dir / f"episode_{len(recs) - 1:03d}.npz",
                     **{k: np.array([s[k] for s in steps]) for k in ("T_bf", "q", "x", "action", "w_hook", "wall")},
                     **({f"chunk_{k}": np.concatenate([c[k] for c in chunks]) for k in ("t", "T", "raw", "w_hook", "step")}
                        if chunks else {}),
                     **S.episode_arrays(steps), T_base_bel=T_base_bel, T_true=T_true, T_fh=T_fh,
                     corr=D.corr_array(steps))
    if est is not None:
        est.close()
    ok = [r["success"] for r in recs]
    summary = {"policy": str(args.policy), "cases": [int(c) for c in args.cases], "error_scale": args.error_scale,
               "estimator": args.estimator, **({"protocol": est_cfg.describe(), "est_sigma": args.est_sigma,
                                                "est_robust": args.est_robust} if est_cfg is not None else {}),
               "impedance": args.impedance, "realtime": not args.fast,
               "table_mode": args.table_mode, "table_margin": args.table_margin, "episodes": len(recs),
               "success": float(np.mean(ok)) if ok else None,
               "outcomes": {o: sum(r["outcome"] == o for r in recs) for o in sorted({r["outcome"] for r in recs})}}
    (out_dir / "summary.json").write_text(json.dumps({"summary": summary, "episodes": recs}, indent=1, default=jsonable))
    log(json.dumps(summary, default=jsonable))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="the policy on the Newton cell, eval-set cases")
    r.add_argument("--policy", type=Path, default=D.BULK / "policy_T20z_k.npz")
    r.add_argument("--flange-to-hook", type=float, nargs=6, required=True, help="KUKA mm, deg")
    r.add_argument("--success-flange", type=float, nargs=6, required=True, help="KUKA mm, deg (calibrated)")
    r.add_argument("--eval-set", type=Path, default=D.BULK.parent / "bench_nominal" / "eval_set_T20z_500.npz")
    r.add_argument("--cases", type=D.parse_cases, default=D.parse_cases("0-9"))
    r.add_argument("--error-scale", type=float, default=0.0, help="times the case's belief error (0: exact)")
    r.add_argument("--impedance", choices=sorted(IMPEDANCE), default="HOOK_LOW")
    r.add_argument("--mass", type=float, default=3.0, help="the arm's reflected mass at the flange, kg")
    r.add_argument("--contact-ke", type=float, default=1.0e6)
    r.add_argument("--sdf-resolution", type=int, default=256)
    r.add_argument("--max-steps", type=int, default=150)
    r.add_argument("--trial-s", type=float, help="the trial's time limit, s of the cell's time (all phases); default none")
    r.add_argument("--joint-margin", type=float, default=D.JOINT_MARGIN_DEG)
    r.add_argument("--force-limit", type=float, default=30.0)
    r.add_argument("--torque-limit", type=float, default=3.0)
    r.add_argument("--table-mm", type=float, default=33.0)
    r.add_argument("--table-mode", choices=["none", "clamp", "project", "stop"], default="project")
    r.add_argument("--table-margin", type=float, default=30.0)
    r.add_argument("--arm-points", type=Path, default=D.ARM_POINTS)
    r.add_argument("--live-view", default="127.0.0.1:6009", help="stream to kuka_hook_newton_view.py (off: don't)")
    r.add_argument("--fast", action="store_true", help="as fast as it goes (~3x real time), not held to the wall clock")
    r.add_argument("--model-match", action="store_true", help="kuka_hook_deploy.ModelMatch on every chunk")
    r.add_argument("--arm-plan", choices=["chain", "hold", "plan"], default="chain",
                   help="the arm's joints: Chain.ik from the last (chain), or FriIO's: the analytic ik with the arm angle "
                        "held (hold, the robot without --arm-plan) or planned (plan: kuka_hook_deploy.ArmPlanner)")
    r.add_argument("--emulate-offset", type=float, nargs=6, metavar=("X", "Y", "Z", "RX", "RY", "RZ"),
                   help="a settled offset the reading misses (mm, deg, base), as the robot's under LBRServer")
    r.add_argument("--out-dir", type=Path)
    r.add_argument("--policy-envelope", type=Path, help="the policy's training envelope json, as kuka_hook_campaign "
                   "--policy-envelope: a step that would leave it is undone (<= D.ENVELOPE_UNDO_MAX in a row)")
    S.add_args(r, contact_n=3.0, sigma=0.3, robust=4.0, axes="xyz")  # Newton: kuka_hook_smc CONTACT LABELS
    args = p.parse_args()
    if getattr(args, "policy_envelope", None):  # the robot campaign's guard (kuka_hook_campaign does the same)
        D.ENVELOPE = D.load_envelope(args.policy_envelope)
        print(f"policy envelope {args.policy_envelope}: lo {np.round(D.ENVELOPE['lo'], 1).tolist()} hi "
              f"{np.round(D.ENVELOPE['hi'], 1).tolist()} (mm / deg, with the margin)", flush=True)
    {"run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
