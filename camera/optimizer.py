import numpy as np
from numpy.typing import NDArray
import logging

from .camera_state import CameraState
from .feature_track import FeatureTrack, Point
from .utilities import id2state
from .constants import RMSE_NORM_CONV_TRESHOLD, PSI_CONV_THRESHOLD, DAMPING_FACTOR

class Optimizer:
    def __init__(self, num_iterations: int, rmse_norm_conv_threshold: float):
        self._num_iterations = num_iterations
        self._cost_conv_threshold = rmse_norm_conv_threshold

        self._logger = logging.getLogger(name=__class__.__name__)

    def least_squares2(self, point0: Point, pointm: Point, camstate0: CameraState, camstatem: CameraState) -> NDArray[np.float64]:
        # u0, v0 = point0.undistort().pixel2normalized()
        # um, vm = pointm.undistort().pixel2normalized()
        #self._logger.debug(f"Computing least squares estimate of inverse depth for points: ({point0.array[0]}, {point0.array[1]}) and ({pointm.array[0]}, {pointm.array[1]}).")
        G_pos_C0 = camstate0.position.array
        G_pos_Cm = camstatem.position.array
        C0_G_R = camstate0.quaternion.rotationmat()
        Cm_G_R = camstatem.quaternion.rotationmat()
        u0, v0 = point0.pixel2normalized()
        um, vm = pointm.pixel2normalized()

        d0 = (C0_G_R.T @ np.array([u0, v0, 1.0])).reshape(3, 1)
        d1 = (Cm_G_R.T @ np.array([um, vm, 1.0])).reshape(3, 1)

        A = np.hstack((d0, -d1))
        b = G_pos_Cm - G_pos_C0
        # self._logger.debug(f"Shapes: A: {A.shape}, b: {b.shape}, d0: {d0.shape}, d1: {d1.shape}")

        Z = np.linalg.solve(A.T @ A, A.T @ b)

        G_posf0 = G_pos_C0.reshape(3, 1) + Z[0] * d0
        G_posfm = G_pos_Cm.reshape(3, 1) + Z[1] * d1

        G_posf = ((G_posf0 + G_posfm) / 2.0).reshape(-1)
        # self._logger.info(f"Shapes: G_posf0: {G_posf0.shape}, G_posfm: {G_posfm.shape}, G_posf: {G_posf.shape}, Z: {Z.shape}, A: {A.shape}, b: {b.shape}")

        self._logger.debug(f"Least squares ray-intersection estimate: {G_posf[0]:.03f}, {G_posf[1]:.03f}, {G_posf[2]:.03f}.")
        self._logger.debug(f"Normalized points: ({u0:.03f}, {v0:.03f}) and ({um:.03f}, {vm:.03f}).")
        
        return G_posf

    def gauss_newton_step(self, feature_track:FeatureTrack, camstates: list[CameraState], alpha: float, beta: float, rho0: float):
        # alpha, beta and rho0 are in {C0} frame

        H = np.zeros((3, 3))
        g = np.zeros((3,))
        cost = 0.0

        # Ci_C0_R = Rotation from camera 1 to camera i
        # Ci_pos_C0 = Position of camera 1 in camera i frame
        G_pos_C0 = camstates[0].position
        C0_G_R = camstates[0].quaternion.rotationmat()

        for i in range(len(camstates)):
            Ci_G_R = camstates[i].quaternion.rotationmat()
            G_pos_Ci = camstates[i].position

            Ci_C0_R = Ci_G_R @ C0_G_R.T
            Ci_pos_C0 = Ci_G_R @ (G_pos_C0 - G_pos_Ci).array

            hi = Ci_C0_R @ np.array([alpha, beta, 1.0]) + rho0 * Ci_pos_C0
            # zi = feature_track.get_point(i).undistort().pixel2normalized()
            zihat = hi[0:2].copy() / hi[2]
            zi = feature_track.get_point(i).pixel2normalized()

            # if hi[2] < 0.2 or hi[2] > 20.0:
                # self._logger.warning(f"Feature {feature_track.featid} has invalid depth {hi[2]} in camera {camstates[i].id}. Skipping this observation.")
                # continue

            ei = zi - zihat
            #self._logger.debug(f"Gauss-Newton reprojection error={ei} for measurement ({zi[0]}, {zi[1]}) against predicted ({hi[0]/hi[2]}, {hi[1]/hi[2]}).")

            # Projection Jacobian
            Jleft = (1/hi[2])*np.array([[1, 0, -zihat[0]], [0, 1, -zihat[1]]])

            # Transformation Jacobian
            r1 = Ci_C0_R[:, 0].reshape(3, 1)
            r2 = Ci_C0_R[:, 1].reshape(3, 1)
            Jright = np.hstack((r1, r2, Ci_pos_C0.reshape(3, 1)))

            # 2x3 Jacobian of the predicted measurement w.r.t the inverse depth parameters (alpha, beta, rho0)
            Ji = Jleft @ Jright

            H += Ji.T @ Ji
            g += Ji.T @ ei
            # self._logger.info(f"Shapes: Ji: {Ji.shape}, ei: {ei.shape}, H: {H.shape}, g: {g.shape}")

            cost += np.linalg.norm(ei)**2 / 2.0

        Hdamped = H + DAMPING_FACTOR * np.eye(3)

        delpsi = np.linalg.solve(Hdamped, g)
        # self._logger.debug(f"Gauss-Newton Step: cost={cost}")
        # delpsi = np.linalg.solve(H, g)
        #self._logger.debug(f"Gauss-Newton step: delpsi={delpsi}, cost={cost}")

        return delpsi, cost

            

    def gauss_newton(self, feature_track: FeatureTrack, camstates: list[CameraState]) -> NDArray[np.float64]:
        # Estimate the 3D position of a feature in the first camera frame using Gauss-Newton optimization.
        # Initial guess by triangulation of largest baseline features (first and last)
        # camstates: list of camera states where feature is observed
        # camid_first, camid_last = feature_track.baseline_camids()
        # point0 = feature_track.camid2point(camid_first)
        # pointm = feature_track.camid2point(camid_last)

        # if point0 is None:
        point0 = feature_track.get_point(0)
        # if pointm is None:
        pointm = feature_track.get_last_point()

        cam0 = id2state(point0.camid, camstates)
        camm = id2state(pointm.camid, camstates)
        # self._logger.info(f"point0 camid: ({point0.camid}, camstate id: {cam0.id}), pointm (camid: {pointm.camid}, camsate id: {camm.id})")
        
        # Cm_C0_R = camlast.quaternion.rotationmat() @ camfirst.quaternion.rotationmat().T
        # C0_pos_Cm = camfirst.quaternion.rotationmat() @ (camfirst.position.array - camlast.position.array)

        G_posf = self.least_squares2(point0, pointm, cam0, camm)

        G_pos_C0 = camstates[0].position.array
        C0_G_R = camstates[0].quaternion.rotationmat()
        C0_posf = C0_G_R @ (G_posf - G_pos_C0)
        # z = feature_track.get_point(0).undistort().pixel2normalized()
        # z = feature_track.get_point(0).pixel2normalized()
        X0, Y0, Z0 = C0_posf[0], C0_posf[1], C0_posf[2]
        alpha0, beta0, rho0 = X0/Z0, Y0/Z0, 1.0/Z0

        cost = np.inf
        for k in range(self._num_iterations):
            delpsi, cost = self.gauss_newton_step(feature_track, camstates, alpha0, beta0, rho0)
            
            # if cost_ > cost:
            #     break
            # else:
            #     cost = cost_
            # if cost > 10:
            #     #self._logger.warning(f"Gauss-Newton optimization for feature {feature_track.featid} diverged with cost {cost}. Aborting optimization.")
                # return None

            alpha0 += delpsi[0]
            beta0 += delpsi[1]
            rho0 += delpsi[2]
    
            # if np.linalg.norm(delpsi) < PSI_CONV_THRESHOLD:
            #     break

            # self._logger.info(f"Gauss-Newton iteration {k+1}: cost={cost}, delpsi={delpsi}, parameters: alpha0={alpha0}, beta0={beta0}, rho0={rho0}")
            # if cost < self._cost_conv_threshold:
            #     break

        rmse = np.sqrt(cost / feature_track.numpoints)
        # if cost > self._cost_conv_threshold: #or np.linalg.norm(delpsi) > PSI_CONV_THRESHOLD:
        if rmse > self._cost_conv_threshold:
            self._logger.warning(f"Gauss-Newton optimization for feature {feature_track.featid} diverged with final cost {cost}. Aborting optimization.")
            return None

        # if np.linalg.norm(delpsi) > PSI_CONV_THRESHOLD:
        #     self._logger.warning(f"Gauss-Newton optimization for feature {feature_track.featid} did not converge. Final parameter change: {np.linalg.norm(delpsi)}. Aborting optimization.")
        #     return None
        
        self._logger.info(f"Gauss-Newton completed. Final reprojection error: {cost}, with parameters: alpha0={alpha0}, beta0={beta0}, rho0={rho0}")

        return np.array([alpha0/rho0, beta0/rho0, 1/rho0])