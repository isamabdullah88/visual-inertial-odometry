
from imu import IMUState
from state import State
from camera import Point
from .camera_states import CameraStatesSim

class StateSim(State):
    def __init__(self, imu_state: IMUState):
        super().__init__(imu_state)

        self.camera_states = CameraStatesSim()

    def augment(self, features: list[tuple[int, Point]]):
        self.camera_states.addstate(self.imu_state.quaternion, self.imu_state.position, features)

        self.augment_covariance()

        if self.camera_states.exceeds_window():
            #self._logger.info(f"Camera state window exceeded: {self.camera_states.numstates}. Marginalizing the oldest camera state.")
            self.update(marginalize=True)