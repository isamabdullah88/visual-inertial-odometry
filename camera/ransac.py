import logging
import numpy as np
from numpy.typing import NDArray
from sensors import CameraSensor
from .constants import RANSAC_NUM_ITERATIONS, TAU_THRESH

class TwoPointRANSAC:
    def __init__(self):
        # tau_thresh: Threshold for inlier classification (in pixels).
        self._tau_thresh = TAU_THRESH 
        self._f = CameraSensor().getintrinsics()[0, 0]
        self._numiter = RANSAC_NUM_ITERATIONS

        self._logger = logging.getLogger(name=__class__.__name__)

    def skew(self, v: NDArray[np.float64]) -> NDArray[np.float64]:
        # Returns the skew-symmetric matrix of a 3D vector.
        # v (NDArray[np.float64]): 3D vector (3,).
        return np.array([[0, -v[2], v[1]],
                         [v[2], 0, -v[0]],
                         [-v[1], v[0], 0]], dtype=np.float64)

    def fit(self, ptsC1: NDArray[np.float64], ptsC2: NDArray[np.float64], valid: NDArray[np.bool], C2_C1_R: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        # Fit a model using the two-point RANSAC algorithm.
        # pts1 (NDArray[np.float64]): First set of points (N x 2).
        # pts2 (NDArray[np.float64]): Second set of points (N x 2).
        # C2_C1_R (NDArray[np.float64]): Rotation that rotates C1 to C2 (3 x 3).

        ptsC1 = np.hstack((ptsC1, np.ones((ptsC1.shape[0], 1))))
        ptsC2 = np.hstack((ptsC2, np.ones((ptsC2.shape[0], 1))))

        idxs = np.random.randint(0, ptsC1.shape[0], size=2)
        ptC1_1, ptC1_2 = ptsC1[idxs]
        ptC2_1, ptC2_2 = ptsC2[idxs]

        ptC2_1tilde = C2_C1_R @ ptC1_1
        ptC2_1tilde = ptC2_1tilde * (1.0 / ptC2_1tilde[2])
        ptC2_2tilde = C2_C1_R @ ptC1_2
        ptC2_2tilde = ptC2_2tilde * (1.0 / ptC2_2tilde[2])

        n1 = np.cross(ptC2_1tilde, ptC2_1)
        n2 = np.cross(ptC2_2tilde, ptC2_2)

        t = np.cross(n1, n2)

        if np.linalg.norm(t) < 1.0e-10:
            self._logger.debug(f"Estimated translation vector is too small. Returning zero vector.")
            return np.zeros(3), np.zeros(ptsC2.shape[0], dtype=bool)

        t_hat = t * (1.0 / (np.linalg.norm(t) + 1.0e-8))

        t_hatx = self.skew(t_hat)

        # Sampson's error on all points
        ptsC2_tilde = (C2_C1_R @ ptsC1.T)
        
        Epts_tilde_C2 = (t_hatx @ ptsC2_tilde)
        Epts_C2 = (t_hatx @ ptsC2.T)

        inliers = np.zeros(ptsC2.shape[0], dtype=bool)

        numerator = np.sum(ptsC2 * Epts_tilde_C2.T, axis=1)**2
        denominator1 = Epts_tilde_C2[0, :]**2
        denominator2 = Epts_tilde_C2[1, :]**2
        denominator3 = Epts_C2[0, :]**2
        denominator4 = Epts_C2[1, :]**2
        dk = numerator / (denominator1 + denominator2 + denominator3 + denominator4 + 1.0e-8)

        dk[~valid] = np.inf
        inliers[dk < (self._tau_thresh / self._f)**2] = True

        return t_hat, inliers

    def ransac(self, ptsC1: NDArray[np.float64], ptsC2: NDArray[np.float64], valid: NDArray[np.bool], C2_C1_R: NDArray[np.float64]) -> NDArray[np.bool]:
        # Run RANSAC to find the best translation vector.
        # pts1 (NDArray[np.float64]): First set of points (N x 2).
        # pts2 (NDArray[np.float64]): Second set of points (N x 2).
        # C2_C1_R (NDArray[np.float64]): Rotation that rotates C1 to C2 (3 x 3).
        bestinliers = np.zeros(ptsC1.shape[0], dtype=bool)

        self._logger.info(f"Running RANSAC with {self._numiter} iterations on {ptsC1.shape[0]} points.")

        for iter in range(self._numiter):
            t_hat, inliers = self.fit(ptsC1, ptsC2, valid, C2_C1_R)

            if np.sum(inliers) > np.sum(bestinliers):
                bestinliers = inliers

        self._logger.info(f"RANSAC completed. Best model has {np.sum(bestinliers)} inliers out of {ptsC1.shape[0]} points.")

        return bestinliers
        







