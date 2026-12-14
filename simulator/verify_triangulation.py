import cv2
import numpy as np
import rerun as rr

from imu import IMUState, Position, Velocity, CovarianceMatrix, Bias
# from state import State
from .state_sim import StateSim
from core import AngularVelocity, LinearAcceleration
from .simulator import Simulator
from sensors import CameraSensor, IMUSensor

from core import setup_logging
import logging
import json

def constants():

    with open("config.json", "r") as f:
        config = json.load(f)

    gt_rate = IMUSensor.RATE
    imu_rate = IMUSensor.RATE
    camera_rate = CameraSensor.RATE
    omega_noise = IMUSensor.NOISE_OMEGA
    acc_noise = IMUSensor.NOISE_ACC
    omega_bias_noise = np.array(IMUSensor.BIAS_OMEGA, dtype=np.float64)
    acc_bias_noise = np.array(IMUSensor.BIAS_ACC, dtype=np.float64)
    pixnoise = CameraSensor.NOISE_STD

    return gt_rate, imu_rate, camera_rate, omega_noise, acc_noise, omega_bias_noise, acc_bias_noise, pixnoise


def initialize(simulator: Simulator, gtposs: np.ndarray, gtquats: np.ndarray, dt: float) -> StateSim:

    initquat = gtquats[0]
    initvel = (gtposs[1] - gtposs[0]) * (1/dt)
    initvel = Velocity(initvel)
    initpos = Position(gtposs[0])
    initomegabias = Bias(np.array([0.0, 0.0, 0.0], dtype=np.float64))
    initaccbias = Bias(np.array([0.0, 0.0, 0.0], dtype=np.float64))
    initcov = CovarianceMatrix(np.eye(15, dtype=np.float64)*1e-6)

    simulator.imu.initialize(initquat, initvel, initpos)

    return StateSim(IMUState(initquat, initvel, initpos, initomegabias, initaccbias, initcov))


def run(RR_LOGING):
    setup_logging()
    logger = logging.getLogger(__name__)

    gt_rate, imu_rate, camera_rate, omega_noise, acc_noise, omega_bias_noise, acc_bias_noise, pixnoise = constants()

    dtcam = imu_rate / camera_rate
    simulator = Simulator(ttime=80, imu_rate=imu_rate, gt_rate=gt_rate, imu_noiseomega=omega_noise, imu_noiseacc=acc_noise,
                          imu_biasomega=omega_bias_noise, imu_biasacc=acc_bias_noise, pixnoise=pixnoise)
    
    # gtdata, imudata = simulator.generate("line", 2*np.pi, radius=10)
    gtdata, imudata = simulator.generate("circle", 2*np.pi, radius=5)

    gtposs, gtquats = gtdata
    imuaccs, imuomegas = imudata

    if RR_LOGING:
        rr.log("world/", rr.Transform3D(translation=simulator.G_pos, mat3x3=simulator.G_orientation.rotationmat()), 
                rr.TransformAxes3D(axis_length=0.5), static=True)

        rr.log("world/landmarks3D", rr.Points3D(simulator.landmarks3D, colors=[255, 0, 0]), static=True)

    dt = simulator.gt_dt()
    logger.info(f"Ground truth dt: {dt:.6f} s, IMU dt: {simulator.imu_dt():.6f} s")


    state = initialize(simulator, gtposs, gtquats, dt)

    dt = simulator.imu_dt()
    timestamp = 0.0
    imu_tracks = []
    est_positions = []
    
    for i in range(1, len(imuaccs)):
        angvel = AngularVelocity(imuomegas[i])
        acc = LinearAcceleration(imuaccs[i])

        simulator.imu.propagate(dt, angvel, acc)
        state.propagate(dt, angvel, acc)

        if i % dtcam == 0:
            logger.info(f"i: {i}")
            camquat = (simulator.IMU2CAM_quat * gtquats[i])
            camquat, img, features = simulator.image(gtposs[i], gtquats[i])
            # logger.info(f"Camera image features detected: {len(features)}")
            # cv2.imshow("Camera Image", img)
            # cv2.waitKey(0)

            if RR_LOGING:
                rr.log("world/camera", rr.Transform3D(translation=gtposs[i], mat3x3=camquat.rotationmat().T), rr.TransformAxes3D(axis_length=0.45))
                # rr.log("camera/image", rr.Image(img, color_model="BGR"))
                
            state.augment(features, gtquats[i].array, gtposs[i])

        state.update()

        imu_tracks.append(simulator.imu.position.array)

        if RR_LOGING:
            rr.set_time("time", duration=timestamp)
            rr.log("world/imu_track", rr.LineStrips3D([imu_tracks], colors=[0, 0, 255], radii=0.005))
            rr.log("world/imu_poses", rr.Transform3D(translation=simulator.imu.position.array, mat3x3=simulator.imu.quaternion.rotationmat().T), 
                    rr.TransformAxes3D(axis_length=0.25))

            rr.log("world/filter_track", rr.LineStrips3D([est_positions], colors=[255, 0, 0], radii=0.005))
            if state.camera_states.states:
                rr.log("world/camera_pose", rr.Transform3D(translation=state.camera_states.states[0].position.array, mat3x3=state.camera_states.states[0].quaternion.rotationmat().T), 
                        rr.TransformAxes3D(axis_length=0.25))

            rr.log("world/gt_track", rr.LineStrips3D([gtposs[:i]], colors=[0, 255, 0], radii=0.005))
            rr.log("world/gt_pose", rr.Transform3D(translation=gtposs[i], mat3x3=gtquats[i].rotationmat().T), 
                    rr.TransformAxes3D(axis_length=0.35))

        timestamp += dt

        est_positions.append(state.imu_state.position.array)



if __name__ == "__main__":
    RR_LOGING = True

    if RR_LOGING:
        rr.init("ground_truth", spawn=True)
        rr.log("world/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    run(RR_LOGING)
