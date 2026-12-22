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
        self._logger.debug(f"Input points shape: ptsC1: {ptsC1.shape}, ptsC2: {ptsC2.shape}, valid mask shape: {valid.shape}, rotation matrix shape: C2_C1_R: {C2_C1_R.shape}")

        idxs = np.random.randint(0, ptsC1.shape[0], size=2)
        ptC1_1, ptC1_2 = ptsC1[idxs]
        ptC2_1, ptC2_2 = ptsC2[idxs]

        self._logger.debug(f"Random points: ptC1_1: {ptC1_1}, ptC1_2: {ptC1_2}, ptC2_1: {ptC2_1}, ptC2_2: {ptC2_2}")

        ptC2_1tilde = C2_C1_R @ ptC1_1
        ptC2_1tilde = ptC2_1tilde * (1.0 / ptC2_1tilde[2])
        ptC2_2tilde = C2_C1_R @ ptC1_2
        ptC2_2tilde = ptC2_2tilde * (1.0 / ptC2_2tilde[2])

        self._logger.debug(f"Transformed points shape: ptC2_1tilde: {ptC2_1tilde}, ptC2_2tilde: {ptC2_2tilde}")

        n1 = np.cross(ptC2_1tilde, ptC2_1)
        n2 = np.cross(ptC2_2tilde, ptC2_2)

        self._logger.debug(f"Normal vectors shape: n1: {n1}, n2: {n2}")

        t = np.cross(n1, n2)
        self._logger.debug(f"Estimated translation vector shape: t: {t.shape}, values: {t}")

        if np.linalg.norm(t) < 1.0e-10:
            self._logger.info(f"Estimated translation vector is too small. Returning zero vector.")
            return np.zeros(3), np.zeros(ptsC2.shape[0], dtype=bool)

        t_hat = t * (1.0 / (np.linalg.norm(t) + 1.0e-8))
        self._logger.debug(f"Normalized translation vector shape: t_hat: {t_hat.shape}, values: {t_hat}")

        t_hatx = self.skew(t_hat)
        self._logger.debug(f"Estimated translation vector shape: t_hat: {t_hat.shape}, skew-symmetric matrix shape: t_hatx: {t_hatx}")

        # Sampson's error on all points
        ptsC2_tilde = (C2_C1_R @ ptsC1.T)
        # ptsC2_tilde[:, 0] = ptsC2_tilde[:, 0] * (1.0 / ptsC2_tilde[:, 2])
        # ptsC2_tilde[:, 1] = ptsC2_tilde[:, 1] * (1.0 / ptsC2_tilde[:, 2])
        self._logger.debug(f"Transformed points for Sampson's error shape: ptsC2_tilde: {ptsC2_tilde[:, :5]}")
        # self._logger.debug(f"Transformed points for Sampson's error values: ptsC2_tilde: {ptsC2_tilde}")
        # exit()
        
        Epts_tilde_C2 = (t_hatx @ ptsC2_tilde)
        Epts_C2 = (t_hatx @ ptsC2.T)
        self._logger.debug(f"Sampson's error computation shape: Epts_tilde_C2: {Epts_tilde_C2[:, :5]}, Epts_C2: {Epts_C2[:, :5]}")

        inliers = np.zeros(ptsC2.shape[0], dtype=bool)

        numerator = np.sum(ptsC2 * Epts_tilde_C2.T, axis=1)**2
        denominator1 = Epts_tilde_C2[0, :]**2
        denominator2 = Epts_tilde_C2[1, :]**2
        denominator3 = Epts_C2[0, :]**2
        denominator4 = Epts_C2[1, :]**2
        dk = numerator / (denominator1 + denominator2 + denominator3 + denominator4 + 1.0e-8)
        self._logger.debug(f"Sampson's error for all points: {dk[:5]}, shape: {dk.shape}")

        dk[~valid] = np.inf
        inliers[dk < (self._tau_thresh / self._f)**2] = True

        # for k in range(ptsC2.shape[0]):

        #     if not valid[k]:
        #         # inliers[k] = False
        #         continue

        #     numerator = (ptsC2[k, :].reshape(1, 3) @ t_hatx @ ptsC2_tilde[:, k].reshape(3, 1)).item()**2
        #     # self._logger.debug(f"Sampson's error numerator for point {k}: {numerator}")
        #     denominator1 = (t_hatx @ Epts_tilde_C2[:, k].reshape(3, 1))[0]**2
        #     # self._logger.debug(f"Denominator1 values: {denominator1}")
        #     denominator2 = (t_hatx @ Epts_tilde_C2[:, k].reshape(3, 1))[1]**2
        #     # self._logger.debug(f"Denominator2 values: {denominator2}")
        #     denominator3 = (t_hatx @ Epts_C2[:, k].reshape(3, 1))[0]**2
        #     # self._logger.debug(f"Denominator3 values: {denominator3}")
        #     denominator4 = (t_hatx @ Epts_C2[:, k].reshape(3, 1))[1]**2
        #     # self._logger.debug(f"Denominator4 values: {denominator4}")
        #     # self._logger.debug(f"Sampson's error denominator for point {k}: {denominator1}, {denominator2}, {denominator3}, {denominator4}")
        #     dk = numerator / (denominator1 + denominator2 + denominator3 + denominator4 + 1.0e-8)
        #     self._logger.debug(f"Sampson's error for point {k}: {dk}")
            # exit()

            # if dk < (self._tau_thresh / self._f)**2:
            # if dk < self._tau_thresh**2:
                # inliers[k] = True


        self._logger.debug(f"Threshold valud: {(self._tau_thresh / self._f)**2}")
        self._logger.debug(f"Inliers shape: {inliers.shape}, number of inliers: {np.sum(inliers)}")
        # exit()

        return t_hat, inliers

    def ransac(self, ptsC1: NDArray[np.float64], ptsC2: NDArray[np.float64], valid: NDArray[np.bool], C2_C1_R: NDArray[np.float64]) -> NDArray[np.bool]:
        # Run RANSAC to find the best translation vector.
        # pts1 (NDArray[np.float64]): First set of points (N x 2).
        # pts2 (NDArray[np.float64]): Second set of points (N x 2).
        # C2_C1_R (NDArray[np.float64]): Rotation that rotates C1 to C2 (3 x 3).
        bestinliers = np.zeros(ptsC1.shape[0], dtype=bool)

        for iter in range(self._numiter):
            t_hat, inliers = self.fit(ptsC1, ptsC2, valid, C2_C1_R)

            if np.sum(inliers) > np.sum(bestinliers):
                bestinliers = inliers
                self._logger.debug(f"Iteration {iter}: Found new best model with {np.sum(bestinliers)} inliers.")


        self._logger.info(f"RANSAC completed. Best model has {np.sum(bestinliers)} inliers out of {ptsC1.shape[0]} points.")

        return bestinliers
        







