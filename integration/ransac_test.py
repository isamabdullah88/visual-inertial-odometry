


if __name__ == '__main__':
    import numpy as np
    import cv2
    import logging
    from core import setup_logging
    from datasets import EuRoCDataset
    from imu import IMUState, Quaternion, Velocity, Position, Bias, CovarianceMatrix
    from core import AngularVelocity, LinearAcceleration
    from sensors import CameraSensor

    from camera import Tracker, FeatureTrack, Point

    setup_logging()
    logger = logging.getLogger()

    # camdir = "../Datasets/machine_hall/MH_01_easy/mav0/cam0"
    # camdir = "./images-prev/"
    # csvpath = os.path.join(camdir, "data.csv")
    dataset = EuRoCDataset(dataset_path="../Datasets/machine_hall/MH_01_easy/")
    dataset.align_imu_cam_gt()

    logger.info(f"Total images: {dataset.cam_count}")

    # imglist = metainfo.iloc[:, 1]

    tracker = Tracker(mindist=20, border=20)
    feature_tracks = []
    trackid = 0

    gtdata = dataset.gtreadings()

    timestamp_init = gtdata["timestamp"]
    quaternion = Quaternion(gtdata["quaternion"])
    velocity = Velocity(gtdata["velocity"])
    position = Position(gtdata["position"])
    omegabias = Bias(gtdata["bias_omega"])
    accbias = Bias(gtdata["bias_acceleration"])
    covariance = CovarianceMatrix(np.eye(15) * 1e-2)

    imustate = IMUState(quaternion, velocity, position, omegabias, accbias, covariance)

    imu2cam_quat = CameraSensor().getquaternion()

    imgprev = None
    quatimg1: Quaternion = None
    NUM_SAMPLES = 1000
    for i in range(NUM_SAMPLES):
        # imgprevpath = f"{camdir}/data/{imglist[i-1]}"
        # imgpath = f"{camdir}/data/{imglist[i]}"
        readings = dataset.synchronized_readings()
        timestamp = readings[0]["timestamp"]
        imu_omega = readings[0]["imu_omega"]
        imu_acceleration = readings[0]["imu_acceleration"]

        angvel = AngularVelocity(imu_omega)
        linacc = LinearAcceleration(imu_acceleration)

        dt = (timestamp - timestamp_init) * 1e-9

        imgcurr = None
        if readings[0]["cam_img"] is not None:
            imgcurr = readings[0]["cam_img"]
        
        if len(readings) == 2:
            logger.info(f"Second reading available at timestamp: {readings[1]['timestamp']}")
            dt2 = (readings[1]["timestamp"] - timestamp) * 1e-9


        imustate.propagateIMU(dt, angvel, linacc)

        if imgprev is None:
            imgprev = imgcurr.copy()
            continue

        if imgcurr is None:
            continue

        features_prev, idx2idx = tracker.lastfeatures(feature_tracks, False, False)

        if quatimg1 is None:
            quatimg1 = imu2cam_quat * imustate.quaternion
            continue

        quatimg2 = imu2cam_quat * imustate.quaternion
        C2_C1_R = quatimg2.rotationmat() * quatimg1.rotationmat().T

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
        dispimg = cv2.cvtColor(imgcurr.copy(), cv2.COLOR_GRAY2BGR)

        for feature in feature_tracks:
            if not feature.active:
                continue

            if len(feature.points) < 0:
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
