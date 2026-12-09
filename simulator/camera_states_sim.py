from imu import Quaternion, Position
from camera import CameraStates, CameraState, Point
from .tracking_sim import TrackingSim
from .camera_state_sim import CameraStateSim
import numpy as np
from imu import quat2euler

class CameraStatesSim(CameraStates):
    def __init__(self):
        super().__init__()

        self.feature_tracks = TrackingSim()

    def addstate(self, quaternion: Quaternion, position: Position, features: list[tuple[int, Point]], gtpos: Position, gtquat: Quaternion):

        position = Position(position.array + quaternion.rotationmat().T @ self.camera_sensor.getposition())
        quaternion = Quaternion((self.quaternion_IMU2C * quaternion).array)

        # camstate = CameraState(self._camid, quaternion, position)
        # Include ground truth position in the CameraStateSim for verification purposes
        camstate = CameraStateSim(self._camid, quaternion, position, gtpos, self.quaternion_IMU2C*gtquat)
        self.states.append(camstate)

        # orientation = quat2euler(camstate.quaternion).array*180/np.pi
        # self._logger.info(f"Added camera state {self._camid}: pos: {position.array}, quat: {orientation[0]:.04f}, {orientation[1]:.04f}, {orientation[2]:.04f} degrees")

        self.feature_tracks.track(features)

        self._camid += 1
        self.numstates += 1

