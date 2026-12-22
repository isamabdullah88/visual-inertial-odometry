import logging
import numpy as np
from numpy.typing import NDArray
from sensors import CameraSensor

class TwoPointRANSAC:
    def __init__(self, tau_thresh: float = 2.0, numiter: int = 100):
        # tau_thresh: Threshold for inlier classification (in pixels).
        self._tau_thresh = tau_thresh 
        self._f = CameraSensor().getintrinsics()[0, 0]
        self._numiter = numiter

        self._logger = logging.getLogger(name=__class__.__name__)

    def skew(self, v: NDArray[np.float64]) -> NDArray[np.float64]:
        # Returns the skew-symmetric matrix of a 3D vector.
        # v (NDArray[np.float64]): 3D vector (3,).
        return np.array([[0, -v[2], v[1]],
                         [v[2], 0, -v[0]],
                         [-v[1], v[0], 0]], dtype=np.float64)

    def fit(self, ptsC1: NDArray[np.float32], ptsC2: NDArray[np.float32], C2_C1_R) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        # Fit a model using the two-point RANSAC algorithm.
        # pts1 (NDArray[np.float32]): First set of points (N x 2).
        # pts2 (NDArray[np.float32]): Second set of points (N x 2).
        # C2_C1_R (NDArray[np.float64]): Rotation that rotates C1 to C2 (3 x 3).

        idxs = np.random.randint(0, ptsC1.shape[0], size=2)
        ptC1_1, ptC1_2 = ptsC1[idxs]
        ptC2_1, ptC2_2 = ptsC2[idxs]

        ptC2_1tilde = C2_C1_R @ np.hstack((ptC1_1, 1.0))
        ptC2_2tilde = C2_C1_R @ np.hstack((ptC1_2, 1.0))

        n1 = np.cross(ptC2_1tilde, np.hstack((ptC2_1, 1.0)))
        n2 = np.cross(ptC2_2tilde, np.hstack((ptC2_2, 1.0)))

        t = np.cross(n1, n2)

        t_hat = t / np.linalg.norm(t)

        t_hatx = self.skew(t_hat)

        # Sampson's error on all points
        ptsC2_tilde = C2_C1_R @ np.hstack((ptsC1, np.ones((ptsC1.shape[0], 1)))).T
        
        Epts_tilde_C2 = t_hatx @ ptsC2_tilde
        Epts_C2 = np.hstack((ptsC2, np.ones((ptsC2.shape[0], 1)))).T

        dk = ptsC2 @ t_hatx @ ptsC2_tilde * 1.0/(Epts_tilde_C2[0,:]**2 + Epts_tilde_C2[1,:]**2 + Epts_C2[0,:]**2 + Epts_C2[1,:]**2)

        inliers = np.sqrt(dk) < (self._tau_thresh / self._f)

        return t_hat, inliers

    def ransac(self, ptsC1: NDArray[np.float32], ptsC2: NDArray[np.float32], C2_C1_R) -> NDArray[np.bool]:
        # Run RANSAC to find the best translation vector.
        # pts1 (NDArray[np.float32]): First set of points (N x 2).
        # pts2 (NDArray[np.float32]): Second set of points (N x 2).
        # C2_C1_R (NDArray[np.float64]): Rotation that rotates C1 to C2 (3 x 3).
        bestinliers = np.zeros(ptsC1.shape[0], dtype=bool)

        for iter in range(self._numiter):
            t_hat, inliers = self.fit(ptsC1, ptsC2, C2_C1_R)

            if np.sum(inliers) > np.sum(bestinliers):
                bestinliers = inliers

        # ptsC1_inliers = ptsC1[bestinliers]
        # ptsC2_inliers = ptsC2[bestinliers]

        return bestinliers
        







