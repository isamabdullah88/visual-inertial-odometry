import logging

from camera.camera_state import CameraState
from imu import Quaternion, Position


class CameraStateSim(CameraState):
    def __init__(self, id: int, quaternion: Quaternion, position: Position, gtpos: Position, gtquat: Quaternion):
        self.id = id
        self.quaternion = quaternion
        self.position = position
        self.gtpos = gtpos
        self.gtquat = gtquat

        self._logger = logging.getLogger(name=__class__.__name__)

    def __eq__(self, other):
        if not isinstance(other, CameraStateSim):
            #self._logger.warning(f"Comparison with non-CameraState object of type {type(other)}. Returning NotImplemented.")
            return NotImplemented
        
        return self.id == other.id and self.quaternion == other.quaternion and self.position == other.position