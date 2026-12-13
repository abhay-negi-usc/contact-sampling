# Does the hook RL policy estimate pose implicitly, and does it represent contact modes?

2026-12-12. Policy `policy_T15y_v7cell_it500` (the one tested on the robot without an estimator). Code and raw output:
mm `~/jobs_scratch/probe_rl/` (copied here: `analysis/results.json`, `analysis/h3_pca.png`); log
`sunrise-wrapper-a0/simmap_study/LOG.md` (2026-12-12 ~20:32 onward).

## What the network can do
A feed-forward MLP, 21 inputs → 256 → 256 → 128 → 7 (ELU). Inputs: the hook pose in the **believed** eyelet frame (9),
the hook-frame wrench (6), its previous action (6). No memory beyond the previous action, so any estimate has to be
recomputed each step from the current contact.

## Data with ground truth
- **Simulation** (Newton 1.7 / MuJoCo-Warp hook cell, the robot test's calibration, stiffness and guards), 560 episodes:
  300 at the experiment's offsets (x ±5, y ±15 mm, ±5°), 100 at the training range, and the first 80 of the
  experiment set again with the force input zeroed and with a random constant force bias.
- **Robot**: the 68 RL test episodes (paired 40 + the paper run's offsets, 28).
- Per step: the belief error E (true eyelet in the believed frame), the true hook pose, CAD clearance (contact if
  < 0.5 mm, 60 % of steps) and the contact mode (nearest labelled simulated contact state, constraint-cone + HDBSCAN
  c0–c5). Activations are recomputed from the saved inputs (they reproduce the saved actions to 4e-14).
- Decoders are fitted on the 400 nominal simulated episodes and tested on held-out episodes (5-fold, by episode),
  with two controls: the same decoder on the raw inputs, and on an untrained network of the same shape.

## Results

**1. The lane offset is encoded in contact; the other axes much less.** Decodability of E (R², held-out episodes):

| States | Features | x | y | z | rx | ry | rz |
|---|---|---|---|---|---|---|---|
| contact | raw input, linear | 0.19 | 0.77 | 0.52 | 0.0 | 0.19 | 0.0 |
| contact | trained layer 1 | 0.41 | 0.88 | 0.64 | -0.08 | 0.28 | 0.16 |
| contact | trained layer 3 | 0.27 | 0.87 | 0.52 | -0.06 | 0.26 | -0.04 |
| contact | untrained layer 1 | 0.55 | 0.89 | 0.63 | 0.01 | 0.27 | 0.20 |
| contact | raw input, small MLP | 0.62 | 0.88 | 0.66 | 0.02 | 0.32 | 0.25 |
| free | trained layer 3 | 0.0 | 0.40 | 0.05 | -0.01 | 0.24 | -0.05 |

The last layer's main structure (figure `analysis/h3_pca.png`) is one curve, progress along the path, split into two
strands by the sign of the lane offset.

**2. But the network does not build an estimate of its own.** The same information is just as decodable from an
untrained network with the same inputs, and from the raw inputs with a small nonlinear decoder. In contact, the true
eyelet pins the hook, so its pose in the believed frame (and the force) already carries the offset. Through the layers
the network keeps the lane offset and discards x and rotation (x: 0.41 → 0.27). In free space little is decodable, as
expected from a policy without memory.

**3. Its actions do use the offset, mostly through the lane.** In contact, the true offset adds to how well the action
is predicted from the inputs it was shown (pose + previous action): y 0.44 → 0.57, rx 0.54 → 0.65, rz 0.53 → 0.67.
Adding the force instead helps about as much. The lateral action correlates with the lane offset (r 0.44 in contact,
0.31 in free space). In free space the offset adds nothing.

**4. Force information matters for about one trial in seven.** Same 80 offsets: as deployed 77 assembled; force input
zeroed 66; force biased 66. In both cases 11 trials were lost and none gained (exact McNemar p = 0.001). So 83 % of
trials succeed with no force input at all: most of the implicit correction is the geometry funnelling a compliant hook,
plus pose feedback. By input sensitivity the action depends mostly on the pose inputs (≈84 %), the previous action
(≈12 %) and the force (≈4 %), and that split is the same in every contact mode.

**5. No contact-mode representation.** Modes are linearly decodable above chance (balanced accuracy 0.40, chance 0.17;
raw input 0.35) but no better than from the untrained network (0.41). Clustering the last layer does not recover the
modes (ARI 0.08, the same as the untrained network), and the policy's input sensitivity does not change between modes.

**6. Simulation to robot.** A last-layer decoder fitted in simulation reads the robot's lane offset in contact with
R² 0.63 (the raw-input decoder fails, −0.18). The other axes do not transfer.

## Answer
The policy corrects the lane offset implicitly and reactively: in contact, its inputs reveal the offset and its
actions move toward the true lane. It does not hold a pose estimate (nothing persists outside contact, and its layers
encode the offset no better than an untrained network would), and it has no internal representation of contact
modes. Most of its robustness comes from the compliant contact itself: 83 % of trials assemble with the force input
removed.

## Caveats
- The analysis simulator (Newton, MuJoCo-Warp) is not the training simulator (MuJoCo CPU) nor the robot; nominal sim
  success 93 % (279 / 300), training range 74 %.
- Decoders are linear or small MLPs; E is constant per episode (400 independent values).
- 1,996 contact steps had no mode label within 8 mm-eq of a labelled state, and mode c0 has almost no samples.
- A policy with memory (the clip policy keeps 3 steps) would be the natural contrast for "does memory create a
  persistent estimate".
