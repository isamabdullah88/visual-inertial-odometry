
import numpy as np
from numpy.typing import NDArray
from camera import CameraStates
from imu import IMUState
from core import AngularVelocity, LinearAcceleration

import logging

class State:
    def __init__(self, imu_state: IMUState):
        self.imu_state = imu_state
        self.camera_states = CameraStates()
        self.P = self.imu_state.getIMUcovariance()

        self._logger = logging.getLogger(name=__class__.__name__)

    @property
    def PIMU(self) -> NDArray[np.float64]:
        return self.imu_state.getIMUcovariance()

    @property
    def PCamera(self) -> NDArray[np.float64]:
        return self.camera_states.P


    def propagate(self, dt: float, angvel:AngularVelocity, acc:LinearAcceleration):
        self.imu_state.propagate(dt, angvel, acc)

        self.P[0:self.imu_state.STATE_DIM, 0:self.imu_state.STATE_DIM] = self.imu_state.getIMUcovariance()

        # Propogate the cross-covariance between IMU and camera states
        Phi = self.imu_state.getIMUPhi(dt, angvel, acc)
        P_IMUxCamera = self.P[0:self.imu_state.STATE_DIM, self.imu_state.STATE_DIM:].copy()
        P_IMUxCamera = Phi @ P_IMUxCamera
        self.P[0:self.imu_state.STATE_DIM, self.imu_state.STATE_DIM:] = P_IMUxCamera
        self.P[self.imu_state.STATE_DIM:, 0:self.imu_state.STATE_DIM] = P_IMUxCamera.T

        self.P = (self.P + self.P.T) / 2  # enforce symmetry

    def augment(self, img: NDArray[np.uint8]):
        # Create a new camera state based on the current IMU state
        self.camera_states.addstate(self.imu_state.quaternion, self.imu_state.position, img)

        self.augment_covariance()

        if self.imu_state.isZUPT() and self.camera_states.isZUPT():
            omega_mean, acc_mean = self.imu_state.get_meanZUPT()
            self.update(angvel=omega_mean, acc=acc_mean, marginalize=False)

        if self.camera_states.exceeds_window():
            #self._logger.info(f"Camera state window exceeded: {self.camera_states.numstates}. Marginalizing the oldest camera state.")
            self.update(marginalize=True)



    def augment_covariance(self):
        # Update the covariance matrix to account for the new camera state. The state count has not increased yet, 
        # so we need to calculate the new size of the covariance matrix.
        M = self.imu_state.STATE_DIM + self.camera_states.STATE_DIM * (self.camera_states.numstates - 1)
        J = self.camera_states.jacobian(self.imu_state.quaternion)
        I = np.eye(M)
        A = np.zeros((M + self.camera_states.STATE_DIM, M))
        A[0:M, 0:M] = I
        A[M:M + self.camera_states.STATE_DIM, :] = J
        self.P = A @ self.P @ A.T

        #self._logger.info(f"Augmented state with new camera state. Total camera states: {self.camera_states.numstates}.")

    
    def update_covariance(self, r0: NDArray[np.float64], H0: NDArray[np.float64], R0: NDArray[np.float64]):

        S = H0 @ self.P @ H0.T + R0

        K = self.P @ H0.T @ np.linalg.inv(S)

        deltax = K @ r0

        M = (np.eye(self.P.shape[0]) - K @ H0)
        self.P = M @ self.P @ M.T + K @ R0 @ K.T

        # Enforce symmetry
        self.P = (self.P + self.P.T) / 2

        self.imu_state.updateIMUcovariance(self.P)

        return deltax
    


    def correct(self, deltax: NDArray[np.float64]):
        # Correct the IMU state
        self.imu_state.correctIMU(deltax[:self.imu_state.STATE_DIM])
        #self._logger.debug(f"Correcting IMU state with deltax: {deltax[:self.imu_state.STATE_DIM]}")

        # Correct the camera states
        self.camera_states.correct(deltax[self.imu_state.STATE_DIM:])



    def update(self, angvel: AngularVelocity | None = None, acc: LinearAcceleration | None = None, marginalize: bool = False):

        if (angvel is not None) and (acc is not None):
            H0, r0 = self.camera_states.residualize_ZUPT(self.imu_state, angvel, acc)
            R0 = self.camera_states.getR0()

            self._logger.debug(f"R0 {R0.shape} and H0 {H0.shape} and r0 {r0.shape} shapes")
            
            self._logger.info(f"ZUPT constraint applied. State and Covariance updated.")
        else:
            H0, r0 = self.camera_states.update(self.P, marginalize)
            R0 = self.camera_states.sigma_noise * np.eye(H0.shape[0])
        
        if (H0.shape[0] > 0) and (r0.shape[0] > 0):

            deltax = self.update_covariance(r0, H0, R0)

            self.correct(deltax)

            self._logger.info(f"State and Covariance updated")

        if marginalize:
            deleteidxs = self.camera_states.delete_states()
            self._logger.debug(f"Deleted camera states: {[state.id for state in self.camera_states._delete_camstates]}. Total camera states remaining: {self.camera_states.numstates}.")

            if deleteidxs is None:
                self._logger.warning("No camera states were deleted. Skipping covariance update.")
                return

            self._logger.debug(f"P shape before: {self.P.shape}")
            mask = np.ones(self.P.shape[0], dtype=bool)
            for idx in deleteidxs:
                startidx = self.imu_state.STATE_DIM + idx * self.camera_states.STATE_DIM
                mask[startidx: startidx + self.camera_states.STATE_DIM] = False

            # self.P = np.delete(self.P, slice(self.imu_state.STATE_DIM, self.imu_state.STATE_DIM + self.camera_states.STATE_DIM), axis=1)
            # self.P = np.delete(self.P, slice(self.imu_state.STATE_DIM, self.imu_state.STATE_DIM + self.camera_states.STATE_DIM), axis=0)
            self._logger.debug(f"Deleting camera states at indices: {deleteidxs}. New mask: {mask}")
            self.P = self.P[np.ix_(mask, mask)]

            self._logger.debug(f"P shape after: {self.P.shape}")