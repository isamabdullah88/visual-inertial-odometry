from dataclasses import dataclass
from numpy.typing import NDArray
import numpy as np

import json

from imu.quaternion import Quaternion


with open("config/config.json", "r") as f:
    config = json.load(f)
camera_config = config["Camera"]


@dataclass(frozen=True)
class CameraSensor:
    TRANSLATION: tuple[float, float, float] = tuple(camera_config["extrinsics"]["TRANSLATION"])
    ROTATION: tuple[float, float, float] = tuple(camera_config["extrinsics"]["ROTATION"])

    RATE: float = camera_config["RATE"]
    WIDTH_PX: float = camera_config["width"]
    HEIGHT_PX: float = camera_config["height"]
    CAMERA_MODEL: str = "pinhole"
    INTRINSICS: tuple[float, ...] = (camera_config["fu"], camera_config["fv"], camera_config["cu"], camera_config["cv"]) # fu, fv, cu, cv
    DISTORTION_MODEL: str = "radial-tangential"
    DISTORTION_COEFFICIENTS: tuple[float, ...] = (camera_config["distortion_coefficients"]["k1"], camera_config["distortion_coefficients"]["k2"],
                                                       camera_config["distortion_coefficients"]["p1"], camera_config["distortion_coefficients"]["p2"])
    NOISE_STD: float = camera_config["noise"]

    def getposition(self) -> NDArray[np.float64]:
        return np.array(list(self.TRANSLATION))

    def getquaternion(self) -> Quaternion:
        return Quaternion(np.array(list(self.ROTATION), np.float64))

    def getintrinsics(self) -> NDArray[np.float64]:
        INTRINSICS = np.eye(3)
        INTRINSICS[0, 0] = self.INTRINSICS[0]
        INTRINSICS[1, 1] = self.INTRINSICS[1]
        INTRINSICS[0, 2] = self.INTRINSICS[2]
        INTRINSICS[1, 2] = self.INTRINSICS[3]
        return INTRINSICS

    def getD(self) -> NDArray[np.float64]:
        return np.array(list(self.DISTORTION_COEFFICIENTS))

    
