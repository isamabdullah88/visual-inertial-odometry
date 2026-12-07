import cv2
import numpy as np
import rerun as rr

from imu import IMUState, Position, Velocity, CovarianceMatrix, Bias
# from state import State
from .state import StateSim
from core import AngularVelocity, LinearAcceleration
from .simulator import Simulator

from core import setup_logging
import logging
import json

def run(RR_LOGING):
    setup_logging()
    logger = logging.getLogger(__name__)

    with open("config.json", "r") as f:
        config = json.load(f)

    gt_rate = config["IMU"]["rate"]
    imu_rate = config["IMU"]["rate"]
    camera_rate = config["Camera"]["rate"]
    omega_noise = config["IMU"]["noise"]["gyro"]
    acc_noise = config["IMU"]["noise"]["accel"]
    omega_bias_noise = config["IMU"]["bias"]["gyro"]
    acc_bias_noise = config["IMU"]["bias"]["accel"]
    pixnoise = config["Camera"]["noise_density"]


    dtcam = imu_rate / camera_rate
    simulator = Simulator(ttime=40, imu_rate=imu_rate, gt_rate=gt_rate, imu_noiseomega=omega_noise, imu_noiseacc=acc_noise,
                          imu_biasomega=omega_bias_noise, imu_biasacc=acc_bias_noise, pixnoise=pixnoise)
    gtdata, imudata = simulator.generate("circle", 3*np.pi, radius=5.0)

    gtposs, gtquats = gtdata
    imuaccs, imuomegas = imudata

    if RR_LOGING:
        rr.log("ground_truth/world_frame", rr.Transform3D(translation=simulator.G_pos, mat3x3=simulator.G_orientation.rotationmat()), 
                rr.TransformAxes3D(axis_length=0.5), static=True)

        # rr.log(
        #     "ground_truth/house", 
        #     rr.Mesh3D(
        #         vertex_positions=house["vertices"],
        #         triangle_indices=house["triangles"],
        #         vertex_colors=house["vertex_colors"],
        #         vertex_normals=house["vertex_normals"]
        #     ), static=True)
        rr.log("ground_truth/landmarks3D", rr.Points3D(simulator.landmarks3D, colors=[255, 0, 0]), static=True)

    dt = simulator.gt_dt()
    logger.info(f"Ground truth dt: {dt:.6f} s, IMU dt: {simulator.imu_dt():.6f} s")

    initquat = gtquats[0]
    initvel = (gtposs[1] - gtposs[0]) * (1/dt)
    initvel = Velocity(initvel)
    initpos = Position(gtposs[0])
    initomegabias = Bias(np.array([0.0, 0.0, 0.0], dtype=np.float64))
    initaccbias = Bias(np.array([0.0, 0.0, 0.0], dtype=np.float64))
    initcov = CovarianceMatrix(np.eye(15, dtype=np.float64)*1e-15)

    # imustate = IMUState(initquat, initvel, initpos, initomegabias, initaccbias, initcov)

    state = StateSim(IMUState(initquat, initvel, initpos, initomegabias, initaccbias, initcov))

    simulator.imu.initialize(initquat, initvel, initpos)

    dt = simulator.imu_dt()
    timestamp = 0.0
    imu_tracks = []
    # RR_LOGING = False

    times_sec = []
    est_positions = []
    gt_positions = []
    pos_covs = []
    imu_positions = []
    
    for i in range(1, len(imuaccs)):
        angvel = AngularVelocity(imuomegas[i])
        acc = LinearAcceleration(imuaccs[i])

        # imustate.propagateIMU(dt, omega.copy(), acc.copy())
        # imustate.propagateIMUCovariance(dt, omega.copy(), acc.copy())
        simulator.imu.propagate(dt, angvel, acc)

        state.propagate(dt, angvel, acc)



        if i % dtcam == 0:
            camquat = (simulator.IMU2CAM_quat * gtquats[i])
            camquat, img, features = simulator.image(state.imu_state.position.array, state.imu_state.quaternion)
            # cv2.imshow("img-landmarks", img)
            # cv2.waitKey(0)

            if RR_LOGING:
                rr.log("measured/camera", rr.Transform3D(translation=gtposs[i], mat3x3=camquat.rotationmat().T), rr.TransformAxes3D(axis_length=0.45))
                rr.log("camera/image", rr.Image(img, color_model="BGR"))
                
            state.augment(features)

        state.update()



        imu_tracks.append(simulator.imu.position.array)

        if RR_LOGING:
            rr.set_time("time", duration=timestamp)
            rr.log("propagated/imu_track", rr.LineStrips3D([imu_tracks], colors=[0, 0, 255], radii=0.015))
            rr.log("propagated/imu_poses", rr.Transform3D(translation=simulator.imu.position.array, mat3x3=simulator.imu.quaternion.rotationmat().T), 
                    rr.TransformAxes3D(axis_length=0.25))

            rr.log("estimated/filter_track", rr.LineStrips3D([est_positions], colors=[255, 0, 0], radii=0.015))
            if state.camera_states.states:
                rr.log("estimated/camera_pose", rr.Transform3D(translation=state.camera_states.states[0].position.array, mat3x3=state.camera_states.states[0].quaternion.rotationmat().T), 
                        rr.TransformAxes3D(axis_length=0.25))

            rr.log("ground_truth/track", rr.LineStrips3D([gtposs[:i]], colors=[0, 255, 0], radii=0.015))
            rr.log("ground_truth/poses", rr.Transform3D(translation=gtposs[i], mat3x3=gtquats[i].rotationmat().T), 
                    rr.TransformAxes3D(axis_length=0.35))

        timestamp += dt
        # logger.info(f"Esimtaed position: {state.imu_state.position.array}, IMU position: {imustate.position.array}, Ground truth position: {gtposs[i]}")

        times_sec.append(timestamp*1e-9)
        est_positions.append(state.imu_state.position.array)
        # est_positions.append(np.array([0.0, 0.0, 1.0], dtype=np.float64))
        imu_positions.append(simulator.imu.position.array)
        gt_positions.append(gtposs[i])
        poscov = state.P[12:15, 12:15]
        pos_covs.append(poscov)



    times_sec = np.array(times_sec)
    est_positions = np.array(est_positions)
    gt_positions = np.array(gt_positions)
    pos_covs = np.array(pos_covs)
    imu_positions = np.array(imu_positions)

    from integration.state_visualize import plot_trajectory
    plot_trajectory(times_sec-times_sec[0], gt_positions, imu_positions, est_positions, pos_covs)


if __name__ == "__main__":
    RR_LOGING = True

    if RR_LOGING:
        rr.init("ground_truth", spawn=True)
        rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    run(RR_LOGING)
