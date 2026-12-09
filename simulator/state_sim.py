import numpy as np
from imu import IMUState, quat2euler
from state import State
from camera import Point
from .camera_states_sim import CameraStatesSim
from core import EulerAngles



class StateSim(State):
    def __init__(self, imu_state: IMUState):
        super().__init__(imu_state)

        self.camera_states = CameraStatesSim()

    def augment(self, features: list[tuple[int, Point]]):
        self.camera_states.addstate(self.imu_state.quaternion, self.imu_state.position, features)
        # orientation = quat2euler(self.imu_state.quaternion).array*180/np.pi
        # self._logger.info(f"IMU State: pos: {self.imu_state.position.array}, quat: {orientation[0]:.04f}, {orientation[1]:.04f}, {orientation[2]:.04f} degrees")

        self.augment_covariance()

        if self.camera_states.exceeds_window():
            #self._logger.info(f"Camera state window exceeded: {self.camera_states.numstates}. Marginalizing the oldest camera state.")
            self.update(marginalize=True)

    def update(self, marginalize: bool = False):
    
        H0, r0 = self.camera_states.update(marginalize)
        
        if (H0.shape[0] > 0) and (r0.shape[0] > 0):
            
            #self._logger.debug(f"Updating state with {self.camera_states.numstates} camera states. H0 shape: {H0.shape}, r0 shape: {r0.shape}")
            
            # self._logger.info(f"Residual values at update: {r0}")
            deltax = self.update_covariance(r0, H0)

            self.correct(deltax*0.1)
        # else:
            #self._logger.warning("No valid features to update. Skipping update.")

        if marginalize:
            self.camera_states.delete_oldest_state()
            #self._logger.info(f"Marginalized oldest camera state. Total camera states: {self.camera_states.numstates}. Updated covariance matrix shape: {self.P.shape}")

            self.P = np.delete(self.P, slice(self.imu_state.STATE_DIM, self.imu_state.STATE_DIM + self.camera_states.STATE_DIM), axis=1)
            self.P = np.delete(self.P, slice(self.imu_state.STATE_DIM, self.imu_state.STATE_DIM + self.camera_states.STATE_DIM), axis=0)