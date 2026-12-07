from typing import ClassVar
from dataclasses import dataclass
import json
with open("config.json", "r") as f:
    config = json.load(f)
config_imu = config["IMU"]


@dataclass(frozen=True, slots=True)
class NoiseOmega:
    # NOISE: ClassVar[float] = (1.6968e-04)**2
    # BIAS: ClassVar[float] = (1.9393e-05)**2
    NOISE: ClassVar[float] = config_imu["noise"]["gyro"]**2
    BIAS: ClassVar[float] = config_imu["bias"]["gyro"]**2


@dataclass(frozen=True, slots=True)
class NoiseAcc:
    # NOISE: ClassVar[float] = (2.0000e-3)**2
    # BIAS: ClassVar[float] = (3.0000e-3)**2
    NOISE: ClassVar[float] = config_imu["noise"]["accel"]**2
    BIAS: ClassVar[float] = config_imu["bias"]["accel"]**2


IMU_STATE_DIMS: int = 15 # IMU state dimensions treating quaternion as 3 DoF (error state representation)