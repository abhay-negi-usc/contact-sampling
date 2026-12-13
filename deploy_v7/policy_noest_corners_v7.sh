#!/bin/bash
# The RL policy AS IS (no estimator) on the range bounds, 2026-12-12: the paper's hook bound test (every trial at a corner of
# x +-5, y +-15, z 0 mm, abc +-5 deg), on the SAME 32 corners as CODA's corner test (sunrise-wrapper-a0 geometry
# hook_v7_coda_corners, replaying paper_corners_32.csv), in the same order and from the same start.
# Pendant: LBRServer (FRI), Cartesian stiffness set to HOOK_LOW (1000 N/m, 25 N m/rad) as for the paper pipeline.
#   ./policy_noest_corners_v7.sh            all 32 corners
#   ./policy_noest_corners_v7.sh --cases 20-31   resume from case 20 (later options win)
#   FAKE=1 ./policy_noest_corners_v7.sh     rehearsal with the fake arm (no robot)
exec "$(dirname "$(readlink -f "$0")")/policy_noest_v7.sh" paper_corners_32 --kuka-stiffness 1000 1000 1000 25 25 25 "$@"
