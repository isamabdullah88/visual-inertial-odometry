import numpy as np
from numpy.typing import NDArray
from camera import CameraState, FeatureTrack
from .camera_state_sim import CameraStateSim
from imu import Position, quat2euler
from camera.constants import MAX_OPTIMIZER_ITERATIONS, RMSE_NORM_CONV_TRESHOLD, CAM_STATE_DIMS
from imu.constants import IMU_STATE_DIMS

from camera.triangulation import Triangulation
from camera.optimizer import Optimizer
from camera.utilities import id2state, id2state_idx

class TriangulationSim(Triangulation):
    def __init__(self):
        super().__init__()

    def get_zoned_camstates(self, feature_track: FeatureTrack, camstates: list[CameraStateSim]) -> list[CameraStateSim]:
        # Returns a list of camera states that correspond to the camera IDs in the feature track.
        zonedcamstates = []
        for point in feature_track.points:
            camstate = id2state(point.camid, camstates)
            if camstate is not None:
                zonedcamstates.append(camstate)
            else:
                self._logger.warning(f"Camera state with ID {point.camid} not found for feature track {feature_track.featid}.")
        return zonedcamstates

    def triangulate(self, camstates: list[CameraStateSim], feature_track: FeatureTrack, G_landmark3D: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        # Triangulates a feature track using the camera states it is observed in and returns the residuals and Jacobians for the update step.
        # camstates: All camera states available in the MSCKF state.
        zonedcamstates = self.get_zoned_camstates(feature_track, camstates)
                
        self._logger.info(f"Camera States Zoned: {len(zonedcamstates)} vs Total Camera States: {len(camstates)}")
        #self._logger.info(f"Triangulating feature track {feature_track.featid} with {feature_track.numpoints} points across {len(zonedcamstates)} observed camera states.")

        optimizer = Optimizer(num_iterations=MAX_OPTIMIZER_ITERATIONS, rmse_norm_conv_threshold=RMSE_NORM_CONV_TRESHOLD)

        # Use the Gauss-Newton method to estimate the 3D position of the feature in the global frame and anchor camera frame {C_0}.
        # TODO: Pass alpha, beta as the actual 3d X, Y values not just x, y normalized coordinates
        C0_posf = optimizer.gauss_newton(feature_track, zonedcamstates)
        if C0_posf is None:
            self._logger.warning(f"Gauss-Newton optimization failed for feature track {feature_track.featid}. Discarding feature.")
            return np.array([]), np.array([])
        G_posf = camstates[0].quaternion.rotationmat().T @ C0_posf + camstates[0].position.array
        # G_posf = G_landmark3D.copy()
        # self._logger.warning(f"Using ground truth landmark position for feature track {feature_track.featid}: {G_posf}")

        if np.allclose(G_posf, G_landmark3D, atol=1e-1):
            self._logger.info(f"Triangulated feature {feature_track.featid} at global position: {G_posf}, matches ground truth: {G_landmark3D}")
        else:
            self._logger.warning(f"Triangulated feature {feature_track.featid} at global position: {G_posf}, does not match ground truth: {G_landmark3D}")

        #self._logger.info(f"Triangulated feature {feature_track.featid} at global position: {G_posf}")
        #self._logger.info(f"Running residual and Jacobian computation for feature {feature_track.featid}.")

        N = len(camstates)
        r_j = np.zeros((2*feature_track.numpoints,), np.float64)
        Hf_j = np.zeros((2*feature_track.numpoints, 3), np.float64)
        Hx_j = np.zeros((2*feature_track.numpoints, IMU_STATE_DIMS + CAM_STATE_DIMS * N), np.float64)
        self._logger.info(f"Hx_j shape: {Hx_j.shape}")

        # Index for residuals is tracked independently because the feature track may not have points for all camera states in the MSCKF state.
        residx = 0
        # for i in range(feature_track.numpoints):
        for i, camstate in enumerate(camstates):
            # camstate = camstates[i]
            Ci_G_R = camstate.quaternion.rotationmat()
            G_pos_Ci = camstate.position.array
            orientation = quat2euler(camstate.quaternion).array*180/np.pi
            # self._logger.info(f"Camera {i} State orientation: {orientation[0]:.04f}, {orientation[1]:.04f}, {orientation[2]:.04f} degrees")
            self._logger.info(f"Camera {i} State position: {G_pos_Ci[0]:.03f}, {G_pos_Ci[1]:.03f}, {G_pos_Ci[2]:.03f}")
            # self._logger.info(f"Camera {i} State orientation: {orientation[0]:.04f}, {orientation[1]:.04f}, {orientation[2]:.04f} degrees")
            gtpos = camstate.gtpos.array
            self._logger.info(f"Camera {i} Ground truth position: {gtpos[0]:.03f}, {gtpos[1]:.03f}, {gtpos[2]:.03f}")
            gtquat = quat2euler(camstate.gtquat).array*180/np.pi
            # self._logger.info(f"Camera {i} Ground truth orientation: {gtquat[0]:.03f}, {gtquat[1]:.03f}, {gtquat[2]:.03f} degrees")

            Ci_posf = Ci_G_R @ (G_posf - G_pos_Ci)
            # self._logger.info(f"Landmark in Camera {i}: {Ci_posf[0]:.03f}, {Ci_posf[1]:.03f}, {Ci_posf[2]:.03f}")

            Ci_landmark3D = Ci_G_R @ (G_landmark3D - G_pos_Ci)
            # self._logger.info(f"Landmark in Camera (GT) {i}: {Ci_landmark3D[0]:.03f}, {Ci_landmark3D[1]:.03f}, {Ci_landmark3D[2]:.03f}")
            xhat, yhat, zhat = Ci_posf

            if zhat <= 0:
                self._logger.warning(f"Feature track {feature_track.featid} is behind camera {camstate.id}. Skipping this camera state.")
                return np.array([]), np.array([])

            # pointi = feature_track.get_point(i)
            pointi = feature_track.camid2point(camstate.id)

            # self._logger.info(f"Camera id: {camstate.id}, Point camid: {pointi.camid if pointi else 'None'}")
            if pointi is None:
                # self._logger.warning(f"Feature track {feature_track.featid} does not have a point for camera {camstate.id}. Skipping this camera state.")
                continue

            # zi = pointi.undistort().pixel2normalized()
            zi = pointi.pixel2normalized()
            zihat = np.array([xhat/zhat, yhat/zhat])

            ri = zi - zihat
            # self._logger.info(f"Zi: ({zi[0]:.03f}, {zi[1]:.03f}), Zihat: ({zihat[0]:.03f}, {zihat[1]:.03f}), Residual: ({ri[0]:.03f}, {ri[1]:.03f})")

            Jproj_i = 1/zhat*np.array([[1, 0, -xhat/zhat], [0, 1, -yhat/zhat]])

            Hf_i = Jproj_i @ Ci_G_R
            Htheta_i = Jproj_i @ Position(Ci_posf).skew()
            # Htheta_i = np.zeros((2, 3), np.float64)
            Hpos_i = -Hf_i
            
            Hx_i = np.hstack((Htheta_i, Hpos_i))
            # self._logger.info(f"Iteration {i}: Hx_i shape: {Hx_i.shape}, Hf_i shape: {Hf_i.shape}, Htheta_i shape: {Htheta_i.shape}, Hpos_i shape: {Hpos_i.shape}")

            # r_j.append(ri)
            # Hf_j.append(Hf_i)
            r_j[residx*2:(residx+1)*2] = ri
            Hf_j[residx*2:(residx+1)*2, :] = Hf_i
            Hx_j[residx*2:(residx+1)*2, IMU_STATE_DIMS + i*CAM_STATE_DIMS: IMU_STATE_DIMS + (i+1)*CAM_STATE_DIMS] = Hx_i
            residx += 1

        # r_j = np.array(r_j).reshape(-1)
        # Hf_j = np.array(Hf_j).reshape(-1, 3)
        # Hx_j = np.array(Hx_j).reshape(-1, IMU_STATE_DIMS + CAM_STATE_DIMS * len(camstates))

        U, Sigma, Vt = np.linalg.svd(Hf_j)
        Aj = U[:, 3:]
        # Q, R_qr = np.linalg.qr(Hf_j, mode='complete')
        # Aj = Q[:, :-3]

        # zeros = Aj.T @ Hf_j
        #self._logger.debug(f"Aj is left null space of Hf_j: {np.sum(zeros)}")
        
        # TODO: Enable this
        r0 = (Aj.T @ r_j).reshape(-1)
        H0 = Aj.T @ Hx_j

        # r0 = r_j
        # H0 = Hx_j

        # if (np.max(np.abs(r_j)) < 1e-6) and (np.max(np.abs(r0)) < 1e-6):
        #     self._logger.info(f"Feature track {feature_track.featid} has negligible residuals. {r_j.shape}, {r0.shape}")
        # else:
        #     self._logger.warning(f"Feature track {feature_track.featid} has non-zero residuals. Maximum: {np.max(np.abs(r_j))}, {np.max(np.abs(r0))}")

        # if np.max(np.abs(Aj.T @ Hf_j)) < 1e-6:
        #     self._logger.info(f"Feature track {feature_track.featid} has negligible Jacobians. {Hf_j.shape}, {Hx_j.shape}, {H0.shape}")
        # else:
        #     self._logger.warning(f"Feature track {feature_track.featid} has non-zero Jacobians. Maximum: {np.max(np.abs(Aj.T @ Hf_j))}")

        # if np.max(np.abs(Aj.T @ Aj - np.eye(Aj.shape[1]))) < 1e-6:
        #     self._logger.info(f"Feature track {feature_track.featid} has orthonormal left null space. {Aj.shape}, {Aj.shape}")
        # else:
        #     self._logger.warning(f"Feature track {feature_track.featid} has non-orthonormal left null space. {Aj.shape}, {Aj.shape}")
        # exit()
        
        return r0, H0