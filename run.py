from core import setup_logging
import logging
from core.datatypes import AngularVelocity, LinearAcceleration
import numpy as np
import cv2
import rerun as rr

from imu import IMUState
from imu import Quaternion, Velocity, Position, Bias, CovarianceMatrix
from imu.utilities import quat2euler
from state import State

from datasets import EuRoCDataset
from visualize import init_rerun_layout, log_rerun_step

setup_logging(level=logging.DEBUG)

logger = logging.getLogger()
# rr.init("VIO-EuRoC-Dataset", spawn=True)
# rr.log("world/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
init_rerun_layout(app_id="VIO-EuRoC-Dataset", spawn=True)


dataset = EuRoCDataset("../Datasets/machine_hall/MH_01_easy")
dataset.align_imu_cam_gt()
dataset.offset_readings(1500)

gtdata = dataset.gtreadings()

timestamp_init = gtdata["timestamp"]
quaternion = Quaternion(gtdata["quaternion"])
velocity = Velocity(gtdata["velocity"])
position = Position(gtdata["position"])
omegabias = Bias(gtdata["bias_omega"])
accbias = Bias(gtdata["bias_acceleration"])
covariance = CovarianceMatrix(np.eye(15) * 1e-5)

imu_state = IMUState(quaternion.copy(), velocity.copy(), position.copy(), omegabias.copy(), accbias.copy(), covariance.copy())

state = State(IMUState(quaternion.copy(), velocity.copy(), position.copy(), omegabias.copy(), accbias.copy(), covariance.copy()))

TOTAL_STEPS = 34871
N_STEPS = TOTAL_STEPS
times_sec = []
est_positions = []
est_rotations = []
gt_positions = []
gt_rotations = []
imu_positions = []
imu_rotations = []
pos_covs = []
rot_covs = []
dispimg = None

for i in range(N_STEPS):
    readings = dataset.synchronized_readings()
    gtdata = dataset.gtreadings()

    if len(readings) == 2:
        logger.info(f"readings count: {len(readings)}")

    timestamp = readings[0]["timestamp"]
    imu_omega = readings[0]["imu_omega"]
    imu_acceleration = readings[0]["imu_acceleration"]

    dt = (timestamp - timestamp_init) * 1e-9
    angvel = AngularVelocity(imu_omega)
    acc = LinearAcceleration(imu_acceleration)

    state.propagate(dt, angvel.copy(), acc.copy())
    imu_state.propagate(dt, angvel.copy(), acc.copy())

    if readings[0]["cam_img"] is not None:
        img = readings[0]["cam_img"]
        logger.debug(f"IMU orientation ground truth: {quat2euler(Quaternion(gtdata['quaternion']))}")
        state.augment(img)
        dispimg = cv2.cvtColor(state.camera_states.feature_manager.dispimg.copy(), cv2.COLOR_BGR2RGB)
        # rr.log("world/tracking", rr.Image(state.camera_states.feature_manager.dispimg))

        if len(readings) == 2:
            logger.info(f"Second reading available at timestamp: {readings[1]['timestamp']}")
            dt2 = (readings[1]["timestamp"] - timestamp) * 1e-9
            omega2 = AngularVelocity(readings[1]["imu_omega"])
            acc2 = LinearAcceleration(readings[1]["imu_acceleration"])
            state.propagate(dt2, omega2.copy(), acc2.copy())
            imu_state.propagate(dt2, omega2.copy(), acc2.copy())

    # Update the state with the camera measurements if there are tracked features
    state.update()

    if i%10 == 0:
        logger.info("\n")
        logger.info(f"--------Step {i + 1}/{N_STEPS}: dt={dt:.6f}s, t={timestamp * 1e-9:.6f}s--------")
        logger.info("\n")

    # Rerun logging for visualization
#     rr.set_time("time", duration=timestamp * 1e-9)
#     rr.log("world/filter_track", rr.LineStrips3D([est_positions], colors=[255, 0, 0], radii=0.001))
#     rr.log("world/gt_track", rr.LineStrips3D([gt_positions], colors=[0, 255, 0], radii=0.001))
#     rr.log("world/imu_track", rr.LineStrips3D([imu_positions], colors=[0, 0, 255], radii=0.001))
#     rr.log("world/imu_pose", rr.Transform3D(translation=imu_state.position.array, mat3x3=imu_state.quaternion.rotationmat().T),
#             rr.TransformAxes3D(axis_length=0.25))
#     rr.log("world/filter_pose", rr.Transform3D(translation=state.imu_state.position.array, mat3x3=state.imu_state.quaternion.rotationmat().T),
#             rr.TransformAxes3D(axis_length=0.25))
#     rr.log("world/gt_pose", rr.Transform3D(translation=gt_positions[-1] if gt_positions else np.zeros(3), mat3x3=quaternion.rotationmat().T),
#             rr.TransformAxes3D(axis_length=0.25))

    times_sec.append(timestamp * 1e-9)
    estpos = state.imu_state.position.array
    est_positions.append(estpos)
    est_rotations.append(state.imu_state.quaternion.rotationmat())
    imu_positions.append(imu_state.position.array)
    imu_rotations.append(imu_state.quaternion.rotationmat())
#     logger.info(f"Estimated Position -> x: {estpos[0]:.6f}, y: {estpos[1]:.6f}, z: {estpos[2]:.6f}")

    gt_positions.append(gtdata["position"].copy())
    gt_rotations.append(Quaternion(gtdata["quaternion"]).rotationmat())
    
    poscov = state.P[12:15, 12:15].copy()
    rotcov = state.P[0:3, 0:3].copy()
    logger.info(f"Position Covariance -> {poscov.shape}")
    logger.info(f"Cov shape: {state.P.shape}")
    
    pos_covs.append(poscov)
    rot_covs.append(rotcov)
    timestamp_init = timestamp

    log_rerun_step(
        timestamp_sec=(timestamp - times_sec[0] * 1e9) * 1e-9 if times_sec else 0.0,
        est_positions=est_positions,
        gt_positions=gt_positions,
        est_rot_IG=est_rotations[-1],
        gt_rot_IG=gt_rotations[-1],
        pos_cov=poscov,
        rot_cov=rotcov,
        tracking_img=dispimg,
        is_global_to_body=True,
        )

times_sec = np.array(times_sec)
est_positions = np.array(est_positions)
gt_positions = np.array(gt_positions)
pos_covs = np.array(pos_covs)
rot_covs = np.array(rot_covs)
gt_rotations = np.array(gt_rotations).reshape(-1, 3, 3)
est_rotations = np.array(est_rotations).reshape(-1, 3, 3)
imu_positions = np.array(imu_positions)
imu_rotations = np.array(imu_rotations).reshape(-1, 3, 3)

from integration.state_visualize import plot_trajectory
plot_trajectory(times_sec-times_sec[0], gt_positions, imu_positions, est_positions, pos_covs, gt_rotations, est_rotations, rot_covs=rot_covs, is_global_to_body=True, imu_max_scale=1.1)