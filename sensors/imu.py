
from dataclasses import dataclass
import json


with open("config/config.json", "r") as f:
    config = json.load(f)
camera_config = config["Camera"]


@dataclass(frozen=True)
class IMUSensor:
    RATE: float = config["IMU"]["RATE"]
    NOISE_OMEGA: float = config["IMU"]["noise"]["gyro"]
    NOISE_ACC: float = config["IMU"]["noise"]["accel"]
    BIAS_OMEGA: float = config["IMU"]["bias"]["gyro"]
    BIAS_ACC: float = config["IMU"]["bias"]["accel"]