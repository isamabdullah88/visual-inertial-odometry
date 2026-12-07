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
class _CameraSensor:
    # Extrinsics rotate from camera frame to IMU frame, and translates from camera frame to IMU frame.
    # extrinsics: NDArray[np.float64] = field(default_factory=lambda:np.array([
    #     [0.0148655429818, -0.999880929698, 0.00414029679422, -0.0216401454975],
    #     [0.999557249008, 0.0149672133247, 0.025715529948, -0.064676986768],
    #     [-0.0257744366974, 0.00375618835797, 0.999660727178, 0.00981073058949],
    #     [0.0, 0.0, 0.0, 1.0]
    # ]))
    translation: tuple[float, float, float] = tuple(camera_config["extrinsics"]["translation"])
    rotation: tuple[float, float, float, float] = tuple(camera_config["extrinsics"]["rotation"])

    rate: float = camera_config["rate"]
    resolution: tuple[int, ...] = (camera_config["width"], camera_config["height"])
    camera_model: str = "pinhole"
    # intrinsics: tuple[float, ...] = (457.587, 456.134, 379.999, 255.238) #fu, fv, cu, cv
    intrinsics: tuple[float, ...] = (camera_config["fu"], camera_config["fv"], camera_config["cu"], camera_config["cv"]) # fu, fv, cu, cv
    distortion_model: str = "radial-tangential"
    # distortion_coefficients: tuple[float, ...] = (-0.28368365,  0.07451284, -0.00010473, -3.55590700e-05)
    distortion_coefficients: tuple[float, ...] = (camera_config["distortion_coefficients"]["k1"], camera_config["distortion_coefficients"]["k2"],
                                                       camera_config["distortion_coefficients"]["p1"], camera_config["distortion_coefficients"]["p2"])
    noise_density: float = camera_config["noise_density"]

    # def __post_init__(self):
    #     self.extrinsics.flags.writeable = False

    def getposition(self) -> NDArray[np.float64]:
        return np.array(list(self.translation))

    def getquaternion(self) -> Quaternion:
        # return np.array(list(self.rotation))
        # TODO: Remove this hardcoded rotation.
        return euler2quat(EulerAngles(np.array([-np.pi/2, 0, 0], np.float64))) * euler2quat(EulerAngles(np.array([0, np.pi/2, 0], np.float64)))

    def getintrinsics(self) -> NDArray[np.float64]:
        intrinsics = np.eye(3)
        intrinsics[0, 0] = self.intrinsics[0]
        intrinsics[1, 1] = self.intrinsics[1]
        intrinsics[0, 2] = self.intrinsics[2]
        intrinsics[1, 2] = self.intrinsics[3]
        return intrinsics

    def getD(self) -> NDArray[np.float64]:
        return np.array(list(self.distortion_coefficients))

    
