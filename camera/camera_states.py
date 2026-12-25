
import numpy as np
from numpy.typing import NDArray
from imu import IMUState, Position, Quaternion, IMU_STATE_DIMS
from imu.constants import ZUPT_VEL_NOISE
from .constants import CAM_STATE_DIMS, NUM_RUNNING_CAMERA_STATES, NUM_STATES_TO_MARGINALIZE
from sensors import CameraSensor, IMUSensor
from .residualizer import Residualizer
from .feature_manager import FeatureManager
from .camera_state import CameraState
from core import AngularVelocity, LinearAcceleration
import logging


class CameraStates:
    def __init__(self):
        self._IMU_STATE_DIM = IMU_STATE_DIMS
        self.STATE_DIM = CAM_STATE_DIMS
        self.numstates = 0
        self.camera_sensor = CameraSensor()
        self.sigma_noise = CameraSensor().NOISE_STD**2
        self.imu_sensor = IMUSensor()


        self.quaternion_IMU2C = self.camera_sensor.getquaternion()
        self.position_CinIMU = Position(self.camera_sensor.getposition())
        self.states: list[CameraState] = []
        self.previmg: NDArray[np.uint8] | None = None
        self._camid = 0

        self._delete_camstates = None

        self.feature_manager = FeatureManager()
        self.residualizer = Residualizer()

        self._logger = logging.getLogger(name=__class__.__name__)

    def addstate(self, quaternion: Quaternion, position: Position, img: NDArray[np.uint8]):
        # First: the camera position in world frame
        # Second: quaternion composition (world to camera)
        position = Position(position.array + quaternion.rotationmat().T @ self.camera_sensor.getposition())
        quaternion = Quaternion((self.quaternion_IMU2C * quaternion).array)

        camstate = CameraState(self._camid, quaternion, position)
        self.states.append(camstate)

        C2_C1_R = self.states[-1].quaternion.rotationmat() @ self.states[-2].quaternion.rotationmat().T if self.numstates > 0 else np.eye(3)
        self.feature_manager.track(camstate.id, self.previmg, img, C2_C1_R)

        # TODO: Move img and previmg handling into feature tracks class
        self.previmg = img
        self._camid += 1
        self.numstates += 1

    def delete_states(self):
        if self.numstates == 0 or self._delete_camstates is None:
            #self._logger.warning("No camera states to delete.")
            return None

        deleteidxs = []
        for i, camstate in enumerate(self.states):
            for dcamstate in self._delete_camstates:
                if camstate.id == dcamstate.id:
                    deleteidxs.append(i)

        for idx in sorted(deleteidxs, reverse=True):
            del self.states[idx]
            self.numstates -= 1

        return deleteidxs

    def exceeds_window(self) -> bool:
        # self._logger.debug(f"Number of camera states: {self.numstates}. Maximum allowed: {NUM_RUNNING_CAMERA_STATES}.")
        return self.numstates > NUM_RUNNING_CAMERA_STATES

    def jacobian(self, quaternion: Quaternion):
        # Jacobian of the new camera state w.r.t. the current filter state
        # Original Mourikis MSCKF IMU error-state ordering:
        # [0:3] dtheta_I, [3:6] db_g, [6:9] dv_I, [9:12] db_a, [12:15] dp_I
        J = np.zeros((self.STATE_DIM, self._IMU_STATE_DIM + self.STATE_DIM * (self.numstates - 1)))
        J[0:3, 0:3] = self.quaternion_IMU2C.rotationmat()
        J[3:6, 0:3] = -quaternion.rotationmat().T @ self.position_CinIMU.skew()
        J[3:6, 12:15] = np.eye(3)

        return J

    def update(self, P: NDArray[np.float64], marginalize: bool) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if marginalize:
            #self._logger.info("Marginalizing the oldest camera state to maintain {NUM_RUNNING_CAMERA_STATES} sliding window of states.")
            # self._deleteidx = self.numstates - 1
            # mstate = self.states[self._deleteidx]
            features, self._delete_camstates = self.feature_manager.marginalize(self.states, NUM_STATES_TO_MARGINALIZE)
            self._logger.debug(f"Marginalizing features: {[feature.featid for feature in features]} and camera states: {[state.id for state in self._delete_camstates]}")
        else:
            self._logger.debug("Residualizing complete features without marginalizing any camera states.")
            features = self.feature_manager.complete_features()
            self._logger.debug(f"Total complete features: {len(features)} out of {len(self.feature_manager.tracked_features)} tracked features.")

        r0, H0 = self.residualizer.residualize(features, self.states, P)

        # Remove residualized features from the feature manager's tracked features
        self.feature_manager.remove_features(features)

        return r0, H0


    def correct(self, deltax: np.ndarray):
        if deltax.shape[0] !=  self.STATE_DIM * self.numstates:
            self._logger.error(f"Invalid deltax shape for camera states: {deltax.shape}. Expected shape ({self.STATE_DIM * self.numstates},).")
            raise ValueError("deltax must have the correct shape")

        self._logger.info(f"State correction")

        for i in range(self.numstates):
            idx = i * self.STATE_DIM
            self.states[i].quaternion.correct(deltax[idx:idx + 3])
            self.states[i].position.correct(deltax[idx + 3:idx + 6])


    def isZUPT(self) -> bool:
        # Check if the IMU is in a Zero Velocity Update (ZUPT) state based on the tracked features
        return self.feature_manager.ZUPT


    def residualize_ZUPT(self, imustate: IMUState, angularvel: AngularVelocity, linacc: LinearAcceleration) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        # Residualize the ZUPT constraint when IMU is stationary or hovering.
        return self.residualizer.residualize_ZUPT(imustate, angularvel, linacc, self.numstates)

    def getR0(self) -> NDArray[np.float64]:
        # Return the measurement noise covariance for ZUPT constraint
        R0 = np.zeros((9, 9))
        R0[0:3, 0:3] = ZUPT_VEL_NOISE
        R0[3:6, 3:6] = self.imu_sensor.NOISE_OMEGA * np.eye(3)
        R0[6:9, 6:9] = self.imu_sensor.NOISE_ACC * np.eye(3)

        return R0