"""The KUKA cell in the hook RL's task-space training (hook_rl_env's holder= and arm=): the hook's holder on the
flange (kuka_hook_holder) as cylinders in the hook frame, and the arm's joints for the poses the policy sends.

The policy still acts in the eyelet frame. Each step its target hook pose, in the true eyelet frame, is placed in
the robot's base through this cell's calibration (CELL_V7: the eyelet at the success flange pose times the mount,
hardware_v7.sh) and solved for the joints as the robot's FRI backend solves its moves (cable-assembly's iiwa14.ik):
the solution nearest the last joints inside the mechanical limits less JOINT_MARGIN_DEG, the arm angle held unless
no branch fits there. When none fits, the robot rejects the move and the episode ends; so does a training episode.
Starts are solved from the cell's start configuration (SEED_Q_DEG).

The real arm's elbow drifts under its impedance: in the exact campaign (campaign_v7/20261103_032703) the arm angle
moved 0.36 deg per step (median; p95 1.3) and 3.3 deg over an episode, and with the measured arm angle the IK gives
the measured joints exactly. So the held arm angle takes a random walk, PSI_WALK_DEG per step.
"""

import importlib.util

import numpy as np

import kuka_hook_deploy as D
import kuka_hook_holder as H

# the robot's own IK, loaded from its file: cable_assembly's package __init__s pull in hardware drivers
IIWA14 = "/home/rp/abhay_ws/cable-assembly/cable_assembly/robot/kinematics/iiwa14.py"
CELL_V7 = {"flange_to_hook": (-22.13, -22.13, 112.24, 0.0, 180.0, 0.0),  # hardware_v7.sh MOUNT and SUCC (KUKA mm,
           "success_flange": (546.04, -259.61, 206.34, -94.03, 1.24, -179.90)}  # deg; calibrated 2026-11-02)
SEED_Q_DEG = (-17.7, 74.6, 21.0, -80.1, -99.3, 108.0, -12.5)  # kuka_hook_newton's: the arm at the cell's start
JOINT_MARGIN_DEG = 2.0  # cable-assembly's joint_limit_margin_deg, as D.JOINT_MARGIN_DEG
PSI_WALK_DEG = 0.5  # sd per step: a median step of 0.34 deg, as the robot's 0.36


def kinematics():
    spec = importlib.util.spec_from_file_location("iiwa14_kinematics", IIWA14)
    k = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(k)
    return k


def cell_frames(cell=CELL_V7):
    """(T_flange_hook, T_base_eyelet) of a cell (m): the eyelet frame is the hook's at the success pose."""
    T_fh = D.kuka_tf(np.asarray(cell["flange_to_hook"][:3]) * 1e-3, cell["flange_to_hook"][3:])
    return T_fh, D.kuka_tf(np.asarray(cell["success_flange"][:3]) * 1e-3, cell["success_flange"][3:]) @ T_fh


def holder_in_hook(cell=CELL_V7, adapter_mm=None):
    """The holder's cylinders in the hook frame, [(name, end a, end b, radius)] (m, lists)."""
    T_fh, _ = cell_frames(cell)
    T_hf = D.inv_tf(T_fh)
    return [(n, (T_hf[:3, :3] @ a + T_hf[:3, 3]).tolist(), (T_hf[:3, :3] @ b + T_hf[:3, 3]).tolist(), float(r))
            for n, a, b, r in H.cylinders(T_fh, adapter_mm)]


class Arm:
    """The cell's joints for hook poses in the true eyelet frame (mm, rotation matrix)."""

    def __init__(self, cell=CELL_V7, margin_deg=JOINT_MARGIN_DEG, seed_q_deg=SEED_Q_DEG, psi_walk_deg=PSI_WALK_DEG,
                 seed=0):
        self.k = kinematics()
        self.T_fh, self.T_be = cell_frames(cell)
        self.T_hf = D.inv_tf(self.T_fh)
        self.limits = self.k.JOINT_LIMITS + np.radians(margin_deg) * np.array([1.0, -1.0])
        self.seed_q = np.radians(seed_q_deg)
        self.psi_walk = np.radians(psi_walk_deg)
        self.rng = np.random.default_rng(seed)

    def flange(self, pos_mm, rot):
        return self.T_be @ D.make_tf(rot, np.asarray(pos_mm) * 1e-3) @ self.T_hf

    def solve(self, pos_mm, rot, q_near=None):
        """The joints nearest q_near inside the limits, its arm angle moved by the walk, or None. Without q_near:
        from the start configuration, its arm angle held."""
        T = self.flange(pos_mm, rot)
        if q_near is None:
            return self.k.ik(T, self.seed_q, self.limits)
        psi = self.k.arm_angle(q_near)
        if psi is not None and self.psi_walk:
            psi += self.rng.normal(0.0, self.psi_walk)
        return self.k.ik(T, q_near, self.limits, psi=psi)
