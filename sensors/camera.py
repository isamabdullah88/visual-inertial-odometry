from dataclasses import dataclass, field
from numpy.typing import NDArray
import numpy as np
# from scipy.spatial.transform import Rotation

# from imu import Quaternion
# from .constants import PIXEL_NOISE_STD
import json

from core.datatypes import EulerAngles
from imu.quaternion import Quaternion
from imu.utilities import euler2quat


with open("config.json", "r") as f:
    config = json.load(f)
camera_config = config["Camera"]


@dataclass(frozen=True)
class CameraSensor:
    # Extrinsics rotate from camera frame to IMU frame, and translates from camera frame to IMU frame.
    # extrinsics: NDArray[np.float64] = field(default_factory=lambda:np.array([
    #     [0.0148655429818, -0.999880929698, 0.00414029679422, -0.0216401454975],
    #     [0.999557249008, 0.0149672133247, 0.025715529948, -0.064676986768],
    #     [-0.0257744366974, 0.00375618835797, 0.999660727178, 0.00981073058949],
    #     [0.0, 0.0, 0.0, 1.0]
    # ]))
    TRANSLATION: tuple[float, float, float] = tuple(camera_config["extrinsics"]["TRANSLATION"])
    ROTATION: tuple[float, float, float] = tuple(camera_config["extrinsics"]["ROTATION"])

    RATE: float = camera_config["RATE"]
    WIDTH_PX: float = camera_config["width"]
    HEIGHT_PX: float = camera_config["height"]
    CAMERA_MODEL: str = "pinhole"
    # INTRINSICS: tuple[float, ...] = (457.587, 456.134, 379.999, 255.238) #fu, fv, cu, cv
    INTRINSICS: tuple[float, ...] = (camera_config["fu"], camera_config["fv"], camera_config["cu"], camera_config["cv"]) # fu, fv, cu, cv
    DISTORTION_MODEL: str = "radial-tangential"
    # distortion_coefficients: tuple[float, ...] = (-0.28368365,  0.07451284, -0.00010473, -3.55590700e-05)
    DISTORTION_COEFFICIENTS: tuple[float, ...] = (camera_config["distortion_coefficients"]["k1"], camera_config["distortion_coefficients"]["k2"],
                                                       camera_config["distortion_coefficients"]["p1"], camera_config["distortion_coefficients"]["p2"])
    NOISE_STD: float = camera_config["noise"]

    def getposition(self) -> NDArray[np.float64]:
        return np.array(list(self.TRANSLATION))

    def getquaternion(self) -> Quaternion:
        # if len(list(self.ROTATION)) != 3:
        #     raise ValueError("ROTATION must be a tuple of 3 elements")
        # return euler2quat(EulerAngles(np.array(list(self.ROTATION), np.float64)))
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

    
