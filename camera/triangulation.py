import numpy as np
from numpy.typing import NDArray

from .constants import CAM_STATE_DIMS, MAX_OPTIMIZER_ITERATIONS, RMSE_NORM_CONV_TRESHOLD, PARALLAX_THRESHOLD
from imu import Position, IMU_STATE_DIMS
from .camera_state import CameraState
from .optimizer import Optimizer
from .feature_track import FeatureTrack
from .utilities import id2state, id2state_idx
import logging


class Triangulation:
    def __init__(self):
        self._logger = logging.getLogger(name=__class__.__name__)

    def parallax_gate(self, feature_track: FeatureTrack, camstates: list[CameraState]) -> bool:
        # Check if the atleast two features in the feature track have sufficient ROTATION-compensated parallax for triangulation.
        # point0 = feature_track.get_point(0).undistort().pixel2normalized()
        point0 = feature_track.get_point(0).pixel2normalized()
        cam0 = id2state(feature_track.get_point(0).camid, camstates)
        G_C0_R = cam0.quaternion.rotationmat()
        for i in range(1, feature_track.numpoints):
            # pointi = feature_track.get_point(i).undistort().pixel2normalized()
            pointi = feature_track.get_point(i).pixel2normalized()
            cami = id2state(feature_track.get_point(i).camid, camstates)

            Ci_C0_R = cami.quaternion.rotationmat() @ G_C0_R.T
            zi_rot = Ci_C0_R @ np.array([point0[0], point0[1], 1.0])
            zi_rot /= zi_rot[2]

            parallax = np.linalg.norm(pointi - zi_rot[0:2])
            if parallax > PARALLAX_THRESHOLD:
                #self._logger.info(f"Feature track {feature_track.featid} has sufficient parallax ({parallax}) for triangulation.")
                return True

        #self._logger.warning(f"Feature track {feature_track.featid} does not have sufficient parallax for triangulation.")
        return False


    def get_zoned_camstates(self, feature_track: FeatureTrack, camstates: list[CameraState]) -> list[CameraState]:
        # Returns a list of camera states that correspond to the camera IDs in the feature track.
        zonedcamstates = []
        for point in feature_track.points:
            camstate = id2state(point.camid, camstates)
            if camstate is not None:
                zonedcamstates.append(camstate)
            else:
                self._logger.warning(f"Camera state with ID {point.camid} not found for feature track {feature_track.featid}.")
        return zonedcamstates


    def triangulate(self, camstates: list[CameraState], feature_track: FeatureTrack) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        # Triangulates a feature track using the camera states it is observed in and returns the residuals and Jacobians for the update step.
        # camstates: All camera states available in the MSCKF state.


        self._logger.info(f"All available features points: {[point.camid for point in feature_track.points]}")
        self._logger.info(f"All avaialble camera states: {[camstate.id for camstate in camstates]}")

        zonedcamstates = self.get_zoned_camstates(feature_track, camstates)
        #self._logger.info(f"Triangulating feature track {feature_track.featid} with {feature_track.numpoints} points across {len(camstates_zoned)} observed camera states.")

        optimizer = Optimizer(num_iterations=MAX_OPTIMIZER_ITERATIONS, rmse_norm_conv_threshold=RMSE_NORM_CONV_TRESHOLD)

        # Use the Gauss-Newton method to estimate the 3D position of the feature in the global frame and anchor camera frame {C_0}.
        C0_posf = optimizer.gauss_newton(feature_track, zonedcamstates)
        if C0_posf is None:
            self._logger.warning(f"Gauss-Newton optimization failed for feature track {feature_track.featid}. Discarding feature.")
            return np.array([]), np.array([])
        G_posf = camstates[0].quaternion.rotationmat().T @ C0_posf + camstates[0].position.array

        #self._logger.info(f"Triangulated feature {feature_track.featid} at global position: {G_posf}")
        #self._logger.info(f"Running residual and Jacobian computation for feature {feature_track.featid}.")

        N = len(camstates)
        r_j = np.zeros((2*feature_track.numpoints,), np.float64)
        Hf_j = np.zeros((2*feature_track.numpoints, 3), np.float64)
        Hx_j = np.zeros((2*feature_track.numpoints, IMU_STATE_DIMS + CAM_STATE_DIMS * N), np.float64)

        residx = 0
        for i, camstate in enumerate(camstates):
            
            Ci_G_R = camstate.quaternion.rotationmat()
            G_pos_Ci = camstate.position.array

            Ci_posf = Ci_G_R @ (G_posf - G_pos_Ci)
            xhat, yhat, zhat = Ci_posf

            if zhat <= 0:
                self._logger.warning(f"Feature track {feature_track.featid} is behind camera {camstate.id}. Skipping this camera state.")
                return np.array([]), np.array([])

            pointi = feature_track.camid2point(camstate.id)

            if pointi is None:
                # self._logger.warning(f"Feature track {feature_track.featid} does not have a point for camera {camstate.id}. Skipping this camera state.")
                continue

            zi = pointi.undistort().pixel2normalized()
            zihat = np.array([xhat/zhat, yhat/zhat])

            ri = zi - zihat

            Jproj_i = 1/zhat*np.array([[1, 0, -xhat/zhat], [0, 1, -yhat/zhat]])
            
            Hf_i = Jproj_i @ Ci_G_R
            Htheta_i = Jproj_i @ Position(Ci_posf).skew()
            Hpos_i = -Hf_i
            
            Hx_i = np.hstack((Htheta_i, Hpos_i))

            r_j[residx*2:(residx+1)*2] = ri
            Hf_j[residx*2:(residx+1)*2, :] = Hf_i
            Hx_j[residx*2:(residx+1)*2, IMU_STATE_DIMS + i*CAM_STATE_DIMS: IMU_STATE_DIMS + (i+1)*CAM_STATE_DIMS] = Hx_i
            residx += 1

        U, Sigma, Vt = np.linalg.svd(Hf_j)
        Aj = U[:, 3:]
        
        r0 = (Aj.T @ r_j).reshape(-1)
        H0 = Aj.T @ Hx_j
        
        return r0, H0