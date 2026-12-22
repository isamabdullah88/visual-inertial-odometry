from venv import logger

import numpy as np
import cv2
from numpy.typing import NDArray
import logging

from imu import IMUState, Position, Velocity, Bias, CovarianceMatrix, quat2euler
from camera import Tracker, FeatureTrack, Point
from core import AngularVelocity, LinearAcceleration, EulerAngles
from simulator import Simulator
from sensors import IMUSensor, CameraSensor


def initialize(simulator: Simulator, gtposs: np.ndarray, gtquats: np.ndarray, dt: float) -> IMUState:

    initquat = gtquats[0]
    initvel = (gtposs[1] - gtposs[0]) * (1/dt)
    initvel = Velocity(initvel)
    initpos = Position(gtposs[0])
    initomegabias = Bias(np.array([0.0, 0.0, 0.0], dtype=np.float64))
    initaccbias = Bias(np.array([0.0, 0.0, 0.0], dtype=np.float64))
    initcov = CovarianceMatrix(np.eye(15, dtype=np.float64)*1e-6)

    simulator.imu.initialize(initquat, initvel, initpos)

    return IMUState(initquat, initvel, initpos, initomegabias, initaccbias, initcov)


def run():
    
    logger = logging.getLogger(__name__)

    simulator = Simulator(ttime=60, imu_rate=IMUSensor.RATE, gt_rate=IMUSensor.RATE, imu_noiseomega=IMUSensor.NOISE_OMEGA, 
                          imu_noiseacc=IMUSensor.NOISE_ACC, imu_biasomega=IMUSensor.BIAS_OMEGA, imu_biasacc=IMUSensor.BIAS_ACC,
                          pixnoise=CameraSensor.NOISE_STD)
    
    
    # rr.log("ground_truth/world_frame", rr.Transform3D(translation=simulator.G_pos, mat3x3=simulator.G_orientation.rotationmat()), 
    #         rr.TransformAxes3D(axis_length=0.5), static=True)

    # rr.log("ground_truth/house3D", rr.Mesh3D(vertex_positions=simulator.house3D["vertices"], triangle_indices=simulator.house3D["triangles"],
    #                                          vertex_colors=simulator.house3D["vertex_colors"], vertex_normals=simulator.house3D["vertex_normals"]),
    #                                          static=True)
    
    gtdata, imudata = simulator.generate("circle", np.pi, radius=5.0)

    gtposs, gtquats = gtdata
    imuaccs, imuomegas = imudata

    dtcam = IMUSensor.RATE / CameraSensor.RATE
    dt = simulator.gt_dt()
    logger.info(f"Ground truth dt: {dt:.6f} s, IMU dt: {simulator.imu_dt():.6f} s")

    imustate = initialize(simulator, gtposs, gtquats, dt)

    dt = simulator.imu_dt()
    timestamp = 0.0

    tracker = Tracker(mindist=20, border=20)
    feature_tracks: list[FeatureTrack] = []
    trackid = 0
    quatimg1 = None

    for i in range(1, len(gtposs)):

        angvel = AngularVelocity(imuomegas[i])
        acc = LinearAcceleration(imuaccs[i])

        simulator.imu.propagate(dt, angvel, acc)

        imustate.propagateIMU(dt, angvel, acc)


        if i % dtcam != 0:
            continue

        imgcurr = simulator.image(gtposs[i], gtquats[i])
        # rr.log("camera/image", rr.Image(img, color_model="BGR"))

        features_prev, idx2idx = tracker.lastfeatures(feature_tracks, False, False)
        
        if quatimg1 is None:
            quatimg1 = simulator.IMU2CAM_quat * imustate.quaternion
            continue

        quatimg2 = simulator.IMU2CAM_quat * imustate.quaternion
        C2_C1_quat = (quatimg2 * quatimg1.inverse())
        C2_C1_R = C2_C1_quat.rotationmat()

        logger.info(f"C1 to C2 Euler Angles: {quat2euler(C2_C1_quat).array}")

        if features_prev.shape[0] > 0:
            features, valid, idx2idx = tracker.track(imgprev.copy(), imgcurr.copy(), feature_tracks, C2_C1_R)

            tracker.assign_features(features, valid, idx2idx, feature_tracks, i)
        # else:
        features = tracker.initialize(imgcurr.copy(), features_prev)

        for j in range(features.shape[0]):
            feature_tracks.append(FeatureTrack(trackid, Point(i, features[j, :].reshape(2))))
            trackid += 1

        logger.info(f"Features initialized: {features.shape}")

        # Draw points
        dispimg = imgcurr.copy()

        for feature in feature_tracks:
            if not feature.active:
                continue

            if len(feature.points) < 3:
                continue

            for point in feature.points:
                cv2.circle(dispimg, point.array.astype(int), radius=1, color=(0, 255, 0), thickness=-1)

            lastpt = feature.get_last_point()
            if lastpt.camid != i:
                continue
            cv2.circle(dispimg, lastpt.array.astype(int), radius=3, color=(0, 0, 255), thickness=2)
        

        cv2.imshow("Initialized Features", dispimg)
        cv2.waitKey(0)

        timestamp_init = timestamp
        imgprev = imgcurr.copy()
        quatimg1 = quatimg2



if __name__ == "__main__":
    from core import setup_logging
    setup_logging()
    run()