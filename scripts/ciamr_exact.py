#!/usr/bin/env python3
"""The exact counterpart of CIAMR's objective, with ciamr_warp.Objective's interface: J(xi) = sum_k sep_k^2 (mm^2),
the separations of the online poses Z_k (trial frame, m) from the hole at X = Exp(xi), from the models that generated
the contacts (ciamr_contacts' Peg: peg_warp_model; Hook: contact_gpu). It is CIAMR's objective with an infinitely
dense reference and without the exploration's distribution: only contact itself informs X.

    obj = ExactObjective("peg")
    J = obj.cost(xi, Z)          # torch (P,)
"""

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import ciamr as C
from ciamr_contacts import Hook, Peg, to_wxyz


class ExactObjective:
    def __init__(self, geometry):
        self.tdev = torch.device("cuda")
        self.geo = Peg() if geometry == "peg" else Hook()
        self.Finv = C.se3_inv(self.geo.frame)  # the model's hole frame from the CIAMR frame (mm)
        self._z = None

    def _points(self, Z):
        if self._z is None or self._z[0] is not Z:
            P = np.asarray(Z, float).copy()
            P[:, :3, 3] *= 1e3
            self._z = (Z, self.geo.model.hook_points(to_wxyz(P)))
        return self._z[1]

    def residuals(self, xi, Z):
        """Separations (P, K) mm, torch."""
        xi = np.asarray(torch.as_tensor(xi).detach().cpu(), float)
        H = C.se3_exp(xi)
        H[:, :3, 3] *= 1e3
        H = H @ self.Finv
        g = np.concatenate([H[:, :3, 3], Rotation.from_matrix(H[:, :3, :3]).as_rotvec(degrees=True)], 1)
        return self.geo.model.fast_separations(torch.as_tensor(g, dtype=torch.float32, device=self.tdev),
                                               self._points(Z))

    def cost(self, xi, Z, chunk=2 ** 18):
        xi = torch.as_tensor(xi)
        return torch.cat([self.residuals(xi[a:a + chunk], Z).square().sum(1) for a in range(0, len(xi), chunk)]) \
            if len(xi) else torch.empty(0, device=self.tdev)
