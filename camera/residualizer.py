import numpy as np
from numpy.typing import NDArray

from core import AngularVelocity, LinearAcceleration
from imu import IMUState
from .triangulation import Triangulation
from .constants import CAM_STATE_DIMS, MIN_NUM_POINTS_FOR_TRIANGULATION
from imu.constants import IMU_STATE_DIMS, ZUPT_VEL_NOISE
from .camera_state import CameraState
from .feature_track import FeatureTrack
from sensors import IMUSensor
import logging

class Residualizer:
    def __init__(self):

        self.triangulator = Triangulation()

        self._imu_sensor = IMUSensor()

        self._logger = logging.getLogger(name=__class__.__name__)

    
    def residualize(self, features: list[FeatureTrack], camstates: list[CameraState], P: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        # Triangulate all complete features and return the residuals and Jacobians for the update step

        r0 = []
        H0 = []

        # self._logger.debug(f"Available feature ids: {', '.join(str(f.featid) for f in features)}")
        # self._logger.debug(f"Avaialble camera state ids: {', '.join(str(c.id) for c in camstates)}")

        residualizedcount = 0
        for feature in features:
            # Make sure the feature has enough points for triangulation
            if not feature.minpoints():
                # self._logger.warning(f"Feature track {feature.featid} does not have enough points for triangulation. Required: {MIN_NUM_POINTS_FOR_TRIANGULATION}, Found: {feature.numpoints}.")
                continue

            # Camera baseline gate
            if not feature.camera_baseline(camstates):
                self._logger.warning(f"Feature track {feature.featid} does not have sufficient camera baseline for triangulation.")
                continue

            # Rotation-compensated parallax gate
            if not self.triangulator.parallax_gate(feature, camstates):
                self._logger.warning(f"Feature track {feature.featid} does not have sufficient parallax for triangulation.")
                continue
            
            r0_, H0_ = self.triangulator.triangulate(camstates, feature)

            if r0_.shape[0] == 0 or H0_.shape[0] == 0:
                self._logger.warning(f"Triangulation failed for feature track {feature.featid}.")
                continue

            if not feature.mahalanobis_gate(r0_, H0_, P, confidence=0.95):
                    self._logger.warning(f"Feature track {feature.featid} failed Mahalanobis gating. Discarding feature.")
                    continue

            if (r0_.shape[0] > 0) and (H0_.shape[0] > 0):
                r0.append(r0_)
                H0.append(H0_)

                residualizedcount += 1


        if r0 and H0:
            r0 = np.concatenate(r0).reshape(-1)
            H0 = np.concatenate(H0).reshape(-1, IMU_STATE_DIMS + CAM_STATE_DIMS * len(camstates))
        else:
            r0 = np.array([], np.float64)
            H0 = np.array([], np.float64)

        self._logger.info(f"Residualized {residualizedcount} features out of {len(features)} complete features.")
        
        return H0, r0

    def R0_ZUPT(self) -> NDArray[np.float64]:
        # Return the measurement noise covariance for ZUPT constraint
        R0 = np.zeros((9, 9))
        R0[0:3, 0:3] = ZUPT_VEL_NOISE
        R0[3:6, 3:6] = self._imu_sensor.NOISE_OMEGA * np.eye(3)
        R0[6:9, 6:9] = self._imu_sensor.NOISE_ACC * np.eye(3)

        return R0

    def residualize_ZUPT(self, imustate: IMUState, angularvel: AngularVelocity, linacc: LinearAcceleration, num_camstates: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        # Residualize the ZUPT constraint when IMU is stationary or hovering.
        def _skew(v: NDArray[np.float64]) -> NDArray[np.float64]:
            return np.array([[0, -v[2], v[1]],
                             [v[2], 0, -v[0]],
                             [-v[1], v[0], 0]])

        imu_quat = imustate.quaternion
        imu_velocity = imustate.velocity
        imu_omegabias = imustate.omegabias
        imu_accbias = imustate.accbias

        rv = -imu_velocity.array
        
        rw = angularvel.array - imu_omegabias.array

        I_g = imu_quat.rotationmat() @ np.array([0, 0, 9.81])
        ra = linacc.array - (I_g + imu_accbias.array)

        r = np.vstack((rv.reshape(-1, 1), rw.reshape(-1, 1), ra.reshape(-1, 1))).reshape(-1)

        HI = np.zeros((9, IMU_STATE_DIMS))
        HI[0:3, 6:9] = _skew(I_g.copy())
        HI[0:3, 6:9] = np.eye(3)
        HI[3:6, 3:6] = np.eye(3)
        HI[6:9, 9:12] = np.eye(3)

        H = np.zeros((9, IMU_STATE_DIMS + CAM_STATE_DIMS * num_camstates))
        H[:, :IMU_STATE_DIMS] = HI

        return H, r