import numpy as np
from numpy.typing import NDArray
from imu import Quaternion
from imu import IMUState, quat2euler
from imu.position import Position
from state import State
from camera import Point
from .camera_states_sim import CameraStatesSim
from core import EulerAngles



class StateSim(State):
    def __init__(self, imu_state: IMUState):
        super().__init__(imu_state)

        self.camera_states = CameraStatesSim()

    def augment(self, features: list[tuple[int, Point]], gtquat: NDArray[np.float64], gtpos: NDArray[np.float64]):
        self.camera_states.addstate(self.imu_state.quaternion, self.imu_state.position, features, Position(gtpos), Quaternion(gtquat))
        # self.camera_states.addstate(Quaternion(gtquat), Position(gtpos), features, Position(gtpos), Quaternion(gtquat))
        # orientation = quat2euler(self.imu_state.quaternion).array*180/np.pi
        # self._logger.info(f"IMU State: pos: {self.imu_state.position.array}, quat: {orientation[0]:.04f}, {orientation[1]:.04f}, {orientation[2]:.04f} degrees")

        self.augment_covariance()

        if self.camera_states.exceeds_window():
            #self._logger.info(f"Camera state window exceeded: {self.camera_states.numstates}. Marginalizing the oldest camera state.")
            self.update(marginalize=True)

    def update(self, marginalize: bool = False):
    
        H0, r0 = self.camera_states.update(self.P, marginalize)
        
        if (H0.shape[0] > 0) and (r0.shape[0] > 0):
            
            #self._logger.debug(f"Updating state with {self.camera_states.numstates} camera states. H0 shape: {H0.shape}, r0 shape: {r0.shape}")
            
            # self._logger.info(f"Residual values at update: {r0}")
            # self.P = self.P * 10
            deltax = self.update_covariance(r0, H0)
            self._logger.info(f"\nCorrection with Kalman Gain:")
            IMU_STATE_DIMS = 15
            imu_deltapos = deltax[12:15]
            imu_accbias = deltax[9:12]
            imu_deltavel = deltax[6:9]
            c0_deltapos = deltax[IMU_STATE_DIMS + 3:IMU_STATE_DIMS + 6]
            c1_deltapos = deltax[IMU_STATE_DIMS + 9:IMU_STATE_DIMS + 12]
            c2_deltapos = deltax[IMU_STATE_DIMS + 15:IMU_STATE_DIMS + 18]
            # c0_deltapos = deltax[IMU_STATE_DIMS + 0:IMU_STATE_DIMS + 3]
            # c1_deltapos = deltax[IMU_STATE_DIMS + 6:IMU_STATE_DIMS + 9]
            # c2_deltapos = deltax[IMU_STATE_DIMS + 12:IMU_STATE_DIMS + 15]
            self._logger.info(f"Correction in IMU vel: {imu_deltavel[0]:.03f}, {imu_deltavel[1]:.03f}, {imu_deltavel[2]:.03f}")
            self._logger.info(f"Correction in IMU pos: {imu_deltapos[0]:.03f}, {imu_deltapos[1]:.03f}, {imu_deltapos[2]:.03f}")
            self._logger.info(f"Correction in IMU posbias: {imu_accbias[0]:.03f}, {imu_accbias[1]:.03f}, {imu_accbias[2]:.03f}")
            self._logger.info(f"Correction in Camera 0 pos: {c0_deltapos[0]:.03f}, {c0_deltapos[1]:.03f}, {c0_deltapos[2]:.03f}")
            self._logger.info(f"Correction in Camera 1 pos: {c1_deltapos[0]:.03f}, {c1_deltapos[1]:.03f}, {c1_deltapos[2]:.03f}")
            self._logger.info(f"Correction in Camera 2 pos: {c2_deltapos[0]:.03f}, {c2_deltapos[1]:.03f}, {c2_deltapos[2]:.03f}")
            # self._logger.info(f"Correction with Kalman gain DeltaX: {[f'{x:.03f}' for x in deltax]}")

            # self._logger.info(f"States before correction:")
            # cam0_quat = quat2euler(self.camera_states.states[0].quaternion).array*180/np.pi
            # cam1_quat = quat2euler(self.camera_states.states[1].quaternion).array*180/np.pi
            # cam2_quat = quat2euler(self.camera_states.states[2].quaternion).array*180/np.pi
            # self._logger.info(f"Camera 0 orientation: {cam0_quat[0]:.03f}, {cam0_quat[1]:.03f}, {cam0_quat[2]:.03f} degrees")
            # self._logger.info(f"Camera 1 orientation: {cam1_quat[0]:.03f}, {cam1_quat[1]:.03f}, {cam1_quat[2]:.03f} degrees")
            # self._logger.info(f"Camera 2 orientation: {cam2_quat[0]:.03f}, {cam2_quat[1]:.03f}, {cam2_quat[2]:.03f} degrees")
            cam0_pos = self.camera_states.states[0].position.array
            cam1_pos = self.camera_states.states[1].position.array
            cam2_pos = self.camera_states.states[2].position.array
            # self._logger.info(f"Camera 0 position: {cam0_pos[0]:.03f}, {cam0_pos[1]:.03f}, {cam0_pos[2]:.03f}")
            # self._logger.info(f"Camera 1 position: {cam1_pos[0]:.03f}, {cam1_pos[1]:.03f}, {cam1_pos[2]:.03f}")
            # self._logger.info(f"Camera 2 position: {cam2_pos[0]:.03f}, {cam2_pos[1]:.03f}, {cam2_pos[2]:.03f}")

            self.correct(deltax)

            # self._logger.info(f"States after correction:")
            # cam0_quat = quat2euler(self.camera_states.states[0].quaternion).array*180/np.pi
            # cam1_quat = quat2euler(self.camera_states.states[1].quaternion).array*180/np.pi
            # cam2_quat = quat2euler(self.camera_states.states[2].quaternion).array*180/np.pi
            # self._logger.info(f"Camera 0 orientation: {cam0_quat[0]:.03f}, {cam0_quat[1]:.03f}, {cam0_quat[2]:.03f} degrees")
            # self._logger.info(f"Camera 1 orientation: {cam1_quat[0]:.03f}, {cam1_quat[1]:.03f}, {cam1_quat[2]:.03f} degrees")
            # self._logger.info(f"Camera 2 orientation: {cam2_quat[0]:.03f}, {cam2_quat[1]:.03f}, {cam2_quat[2]:.03f} degrees")
            cam0_pos = self.camera_states.states[0].position.array
            cam1_pos = self.camera_states.states[1].position.array
            cam2_pos = self.camera_states.states[2].position.array
            # self._logger.info(f"Camera 0 position: {cam0_pos[0]:.03f}, {cam0_pos[1]:.03f}, {cam0_pos[2]:.03f}")
            # self._logger.info(f"Camera 1 position: {cam1_pos[0]:.03f}, {cam1_pos[1]:.03f}, {cam1_pos[2]:.03f}")
            # self._logger.info(f"Camera 2 position: {cam2_pos[0]:.03f}, {cam2_pos[1]:.03f}, {cam2_pos[2]:.03f}")
            # exit()
        # else:
            #self._logger.warning("No valid features to update. Skipping update.")

        if marginalize:
            self.camera_states.delete_oldest_state()
            #self._logger.info(f"Marginalized oldest camera state. Total camera states: {self.camera_states.numstates}. Updated covariance matrix shape: {self.P.shape}")

            self.P = np.delete(self.P, slice(self.imu_state.STATE_DIM, self.imu_state.STATE_DIM + self.camera_states.STATE_DIM), axis=1)
            self.P = np.delete(self.P, slice(self.imu_state.STATE_DIM, self.imu_state.STATE_DIM + self.camera_states.STATE_DIM), axis=0)