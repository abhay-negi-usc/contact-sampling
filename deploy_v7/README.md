# v7 deploy folder, snapshot 2026-12-12 23:10

A copy of `~/abhay_ws/sim_local/v7_deploy/deploy` (the working folder; its scripts use that absolute path): the
hook v7 robot launcher (`hardware_v7.sh`), the RL-without-estimator tests (`policy_noest_v7.sh`,
`policy_noest_corners_v7.sh`), the paired offset sets shared with the paper pipeline (`make_paired_eval_set.py`,
`paired_paper_40`, `paper_simonly_80`, `paper_corners_32/64`), the comparison scorer, the policy that was tested
(`policy_T15y_v7cell_it500.npz`), its envelopes (`policy_envelope*.json`; `_corners` = the corner-test envelope), the
gravity correction, the arm model and the evaluation sets. Not copied: run folders (`campaign_v7/`), backups, the
56 MB goal field. Handoff: sunrise-wrapper-a0 `simmap_study/HANDOFF_hook_v7_corners_20261212.md`.
