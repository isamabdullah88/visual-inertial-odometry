from imu import Quaternion, euler2quat
from core import EulerAngles
import numpy as np
from numpy.typing import NDArray

from .object3d import make_solid_3d_house

from .groundtruth import GroundTruth
from .imu import IMUModel
from .camera import CameraModel

import rerun as rr

class Simulator:
    def __init__(self, ttime: int = 10, imu_rate: int = 200, gt_rate: int = 200, imu_noiseomega: float = 0.0,
                 imu_noiseacc: float = 0.0, imu_biasomega: NDArray[np.float64] = np.zeros(3),
                 imu_biasacc: NDArray[np.float64] = np.zeros(3), pxl_noise: float = 1.0):
        
        self.G_pos = [0, 0, 0]
        self.G_orientation = Quaternion(np.array([0, 0, 0, 1.0], np.float64))

        self.IMU2CAM_quat = euler2quat(EulerAngles(np.array([-np.pi/2, 0, 0], np.float64))) * euler2quat(EulerAngles(np.array([0, np.pi/2, 0], np.float64)))
        # self.IMU2CAM_quat = euler2quat(EulerAngles(np.array([0, np.pi/2, 0], np.float64)))

        self.imu_rate = imu_rate
        self.gt_rate = gt_rate
        self.ttime = ttime

        self.house3d = make_solid_3d_house()

        # Global to IMU frame rotation
        # self.G2IMU_R = euler2quat(EulerAngles(np.array([-np.pi, 0, 0], np.float64)))
        # self.G2IMU_T = Position(np.array([self.radius, 0, 0], np.float64))
        self.imu_noiseomega = imu_noiseomega
        self.imu_noiseacc = imu_noiseacc
        self.imu_biasomega = imu_biasomega  # Gyroscope bias
        self.imu_biasacc = imu_biasacc  # Accelerometer bias

        self.gt = GroundTruth(hertz=gt_rate)
        self.imu = IMUModel(hertz=imu_rate, noiseomega=self.imu_noiseomega, noiseacc=self.imu_noiseacc)
        self.camera = CameraModel()
        self.pxl_noise = pxl_noise

    def imu_dt(self):
        return 1.0 / self.imu_rate

    def gt_dt(self):
        return 1.0 / self.gt_rate

    def image(self, gtpos: NDArray[np.float64], gtquat: Quaternion, width: int, height: int) -> tuple[Quaternion, NDArray[np.uint8]]:
        quat = (self.IMU2CAM_quat * gtquat) # In JPL convention, quaternion composition goes left to right 
        C_G_R = quat.rotationmat()
        img = self.camera.project2img(C_G_R, gtpos, width, height, self.house3d["panels"], 0.0)
        return quat, img

    def generate(self, sequence: str, tangle: float, radius: float = 5.0) -> tuple[tuple[list[np.ndarray], list[Quaternion]], tuple[list[np.ndarray], list[np.ndarray]]]:
        gtdata = self.gt.generate_gt(sequence, self.ttime, tangle,radius)
        imudata = self.imu.generate_imu(gtdata[0], gtdata[1])

        gtdata = (gtdata[0][1:-1], gtdata[1][1:-1])
        return gtdata, imudata
    

if __name__ == "__main__":
    rr.init("ground_truth", spawn=True)

    simulator = Simulator()
    gtdata, imudata = simulator.generate("circle", radius=2.0)

    gtposs, gtquats = gtdata
    imuaccs, imuomegas = imudata
    
    rr.log("ground_truth/world_frame", rr.Transform3D(translation=simulator.G_pos, mat3x3=simulator.G_orientation.rotationmat()), 
           rr.TransformAxes3D(axis_length=0.5), static=True)
    for i in range(len(gtposs)):
        rr.set_time("time", timestamp=i*0.1)
        rr.log("ground_truth/poses", rr.Transform3D(translation=gtposs[i], mat3x3=gtquats[i].rotationmat()), 
               rr.TransformAxes3D(axis_length=0.35))

        # rr.log("")

    