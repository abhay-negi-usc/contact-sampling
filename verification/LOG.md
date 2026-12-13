# Post-training verification of the true-pose hook RL policy — running log

Goal (user, 2026-12-08): a convergence guarantee for an RL assembly policy given the TRUE pose: from every start in
a set S, reach the labelled assembled region G (all pose points within 2 mm of assembled, linking > 0.9). It may be
a post-training certificate, and the policy may be a different RL policy.

Code: /home/rp/abhay_ws/contact-sampling/verification/. Outputs: /home/rp/abhay_ws/sim_local/verification/.
Policy under test: /media/rp/Elements1/abhay_ws/contact-sampling/hook_rl/final_policy/policy.pt. It is the wide
task (P2), pose-only actor 9→256→256→128→6 with ELU and running observation normalisation; its action is clipped
to ±1 and scaled by max_delta (4, 2, 6 mm; 5, 10, 5 deg).

## Current conclusions
- The existing true-pose policy relies on contact: 100% of episodes touch the eyelet before entering G, sliding along
  the wire for about 8–19 steps; the steps just before G sit at −0.1 to −0.2 mm separation. A free-space (kinematic)
  certificate therefore cannot cover this policy; verifying it formally needs a contact model.
- Contact-free steps follow x' = x ⊕ κ·Δ closely (κ 0.93–0.97; residual ≤ 0.17 mm / 0.055°, ≤ 0.05 mm with the
  carried-over velocity in the nominal set), so the kinematic abstraction is tight wherever it applies.
- Free-space step model v2 (COM-offset physics: the hook origin is welded, its centre of mass sits ~24 mm away):
  p' = p + kp Dp + beta (Dth x v) + beta2 (Dth x (Dth x v)),  w = kr Dth + gam (v x Dp) + delta (v x (v x Dth)),
  v = R c. Largest residual over 7.6k free MuJoCo steps: 0.011 mm and 0.0075 deg (v1 without the v-terms: 0.16 mm
  and 0.055 deg). The certificate charges rho = 1.5x that every step, worst case.
- Verifier (crown_reach.py): CROWN through obs-normalisation clamp, ELU and action clip, plus zonotope sets in a
  local SE(3) chart, with explicit second-order SO(3) remainders; clearance from the exact mesh separation along the
  centre's step plus a Lipschitz deviation bound (r_max 67.95 mm). Self-tests: network reproduced to 8e-7; 0 of 660
  sampled trajectories outside their zonotope (exact LP membership). With rho = 0 the sets track the true spread
  (0.24 vs 0.18 mm after 15 steps); with rho the worst-case model-error budget dominates (0.7 mm, 1.1 deg after 15
  steps).
- Weighted clearance (weighted_sep.py): min over hook points q of sdf(X q) - th|q|, instead of charging every point
  r_max. It is about 10x tighter at the gate (1.15 deg costs a median of 0.14 mm instead of 1.36).
- RESULT, multi-step reachability (crown_reach.py certify / box_size_probe.py) on the clearance policy c2 over the
  nominal start set: does NOT scale.
  (a) Start boxes must be <= ~0.05-0.125 mm/deg half-width to survive ~13 steps (5 mm/5 deg boxes explode in 2 steps:
  the policy's turn varies by more than 4 deg across them). Covering ±10 mm × ±15 deg at that size takes 1e12–1e14 boxes.
  (b) Even single start points certify only 10.5% (margin 0.5 mm) / 21% (0.25) / 35.5% (0) / 48% (0 and rho = 0):
  c2 itself is not contact-free before G in about half of its model trajectories (64% of MuJoCo episodes touch on
  the step that enters G).
- The c2 tube funnels hard: across the whole start set, 12 steps before G the poses span 11–23 mm and 24–39 deg;
  one step before they span 0.4–1.6 mm and 0.4–0.6 deg, except 8.8 deg in ry (the phase of the threading swing).
- Way forward: (i) a one-step, time-indexed funnel certificate: sets X_k from the sampled reachable sets
  (inflated), check F(cell) ⊂ X_{k+1} for each cell of X_k (one CROWN step, so the looseness does not compound;
  coarse cells early, fine at the gate), X_0 ⊇ S, and every cell ends in G; (ii) a policy with real clearance at
  the gate (larger margin and stronger penalty; the gate allows up to 1.84 mm).

## Log
### 2026-12-08 13:50 diagnostics (diag_rollouts.py)
- Nominal task, 500 episodes, exact belief: 500/500 reach G and stay. First G entry at step 12–14; first touch at
  step 2–6 (p10–p90); 8–12 touching steps before G; smallest separation before G −0.25 to −0.08 mm (p1–p90).
- Wide task, 300 episodes: 300/300. First G at step 20–37; first touch at step 11–29; 8–19 touching steps before G.
  Separation before G: p50 is +1.65 mm ten steps before entry and −0.03 to −0.08 mm in the last 1–5 steps.
- Holding inside G: contact in 100% of steps (the crook pressed onto the wire), as expected for the seat.
- Free-step model (separation > 1 mm, no force; 1904 nominal / 5996 wide steps): κ = [0.95 0.97 0.96 | 0.93 0.93 0.93]
  (x y z | rx ry rz). Largest |residual| without velocity: 0.16, 0.09, 0.15 mm; 0.049, 0.055, 0.040 deg (wide).
  With the incoming velocity as a regressor: ≤ 0.05/0.014/0.03 mm (nominal), ≤ 0.18/0.12/0.22 mm (wide; the larger
  values are probably rotation-translation coupling at large turns).

### 2026-12-08 14:10–15:00 clearance fine-tuning, verifier
- clearance_env.ClearanceBatch: hook and eyelet geoms get margin = gap = 1 mm, so MuJoCo reports their distance
  without applying force; the physics is unchanged (7.5 um after 60 steps). The penalty per step before G is
  0.3 [touch] + 0.3 clip((1 - d)/1, 0, 1).
- train_c1 (from final_policy, nominal task, 215 iterations): touching steps before G dropped from 8–12 to 1–2.
  The remaining touch was on the step that ENTERS G, because the penalty was waived once the step ended in G.
  Fixed: the penalty is now waived only when the step STARTS in G. train_c2 continues from c1.
- Step-model residual analysis: the previous action (gamma ~ 0) and the incoming velocity explain nothing. The v-terms
  explain most of it: v x (v x Dth) takes the rotation residual from 0.033 to 0.0075 deg; Dth x (Dth x v) takes the
  translation residual from 0.019 to 0.011 mm.
- Boxes, first version: sound but blew up (wrapping: the chart's conjugation and the policy's rotation-translation
  coupling re-boxed every step). The true closed loop does not spread (0.2 mm / 0.3 deg over 20 steps). Switching
  to zonotopes fixed most of it; order reduction (60 vs 160 generators) does not matter.

### 2026-12-08 14:20–15:00 certification attempts
- train_c2 (500 iterations from c1, penalty waived only when the step starts in G): 100% success; touches before G
  dropped to 1 step, but 64% of episodes still touch on the entering step; separation 2 steps before G is
  1.37/1.65/2.04 mm (p1/p10/p50).
- Pooled step-model fit (13,910 free steps, three policies): coefficients agree across policies (it is physics);
  rho = 0.016 mm, 0.0136 deg.
- certify c2 with 13,824 start boxes of 5 mm × 5 deg: every box fails (clearance, or the remainder range) by step 2;
  the sets blow up. Widened the remainder ranges (TH 0.35, OM 0.30 rad; K3 0.025, BCH ratio 0.50).
- Added the along-step goal check (G entered at a sample of the step, clear up to there) and the weighted clearance.
- box_size_probe (200 random nominal starts): see the conclusions above. Outputs: sim_local/verification/box_probe_c2*.json.
