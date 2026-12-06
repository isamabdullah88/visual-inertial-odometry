import cv2
import numpy as np
import rerun as rr

from imu import IMUState, Position, Velocity, CovarianceMatrix, Bias, Quaternion, euler2quat
from core import AngularVelocity, LinearAcceleration, EulerAngles
from .simulator import Simulator
from .object3d import make_solid_3d_house

from core import setup_logging
import logging

from simulator import simulator

def run():
    setup_logging()
    logger = logging.getLogger(__name__)

    simulator = Simulator(ttime=10, imu_rate=200, gt_rate=200)
    gtdata, imudata = simulator.generate("circle", radius=10.0)

    gtposs, gtquats = gtdata
    imuaccs, imuomegas = imudata

    rr.log("ground_truth/world_frame", rr.Transform3D(translation=simulator.G_pos, mat3x3=simulator.G_orientation.rotationmat()), 
            rr.TransformAxes3D(axis_length=0.5), static=True)

    house = simulator.house3d

    rr.log(
        "ground_truth/house", 
        rr.Mesh3D(
            vertex_positions=house["vertices"],
            triangle_indices=house["triangles"],
            vertex_colors=house["vertex_colors"],
            vertex_normals=house["vertex_normals"]
        ), static=True)

    dt = simulator.gt_dt()
    logger.info(f"Ground truth dt: {dt:.6f} s, IMU dt: {simulator.imu_dt():.6f} s")

    initquat = gtquats[0]
    initvel = (gtposs[1] - gtposs[0]) * (1/dt)
    initvel = Velocity(initvel)
    initpos = Position(gtposs[0])
    initomegabias = Bias(np.array([0.0, 0.0, 0.0], dtype=np.float64))
    initaccbias = Bias(np.array([0.0, 0.0, 0.0], dtype=np.float64))
    initcov = CovarianceMatrix(np.eye(15, dtype=np.float64)*1e-15)

    imustate = IMUState(initquat, initvel, initpos, initomegabias, initaccbias, initcov)
    # state = State(imustate)

    dt = simulator.imu_dt()
    timestamp = 0.0
    imu_tracks = []
    K = np.array([[500, 0, 250],
                  [0, 400, 200],
                  [0, 0, 1]], dtype=np.float64)
    
    for i in range(1, len(imuaccs)):
        omega = AngularVelocity(imuomegas[i])
        acc = LinearAcceleration(imuaccs[i])

        imustate.propagateIMU(dt, omega, acc)
        imustate.propagateIMUCovariance(dt, omega, acc)

        # C_G_R = (imustate.quaternion * euler2quat(EulerAngles(np.array([0, -np.pi/2, 0], np.float64)))).rotationmat().T
        # img = render_solid_house_frame(C_G_R, imustate.position.array, K, 500, 400, house["panels"], 0)

        camquat = (simulator.IMU2CAM_quat * gtquats[i])
        rr.log("measured/camera", rr.Transform3D(translation=gtposs[i], mat3x3=camquat.rotationmat().T), rr.TransformAxes3D(axis_length=0.45))
        camquat, img = simulator.image(imustate.position.array, imustate.quaternion, 650, 400)
        cv2.imshow("House Frame", img)
        cv2.waitKey(0)

        rr.set_time("time", duration=timestamp)

        imu_tracks.append(imustate.position.array)
        rr.log("estimated/track", rr.LineStrips3D([imu_tracks], colors=[50, 220, 100], radii=0.0015))
        rr.log("estimated/imu_poses", rr.Transform3D(translation=imustate.position.array, mat3x3=imustate.quaternion.rotationmat().T), 
                rr.TransformAxes3D(axis_length=0.25))

        rr.log("ground_truth/track", rr.LineStrips3D([gtposs[:i]], colors=[200, 220, 100], radii=0.0015))
        rr.log("ground_truth/poses", rr.Transform3D(translation=gtposs[i], mat3x3=gtquats[i].rotationmat().T), 
                rr.TransformAxes3D(axis_length=0.35))

        timestamp += dt


if __name__ == "__main__":
    rr.init("ground_truth", spawn=True)
    rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    run()
