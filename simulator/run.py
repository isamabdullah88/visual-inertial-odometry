import numpy as np
import rerun as rr

from imu import IMUState, Position, Velocity, CovarianceMatrix, Bias
from state import State
from core import AngularVelocity, LinearAcceleration
from .simulator import Simulator
from sensors import CameraSensor, IMUSensor
from integration.state_visualize import plot_trajectory

from core import setup_logging
import logging

def initialize(simulator: Simulator, gtposs: np.ndarray, gtquats: np.ndarray, dt: float) -> State:

    initquat = gtquats[0]
    initvel = (gtposs[1] - gtposs[0]) * (1/dt)
    initvel = Velocity(initvel)
    initpos = Position(gtposs[0])
    initomegabias = Bias(np.array([0.0, 0.0, 0.0], dtype=np.float64))
    initaccbias = Bias(np.array([0.0, 0.0, 0.0], dtype=np.float64))
    initcov = CovarianceMatrix(np.eye(15, dtype=np.float64)*1e-6)

    simulator.imu.initialize(initquat, initvel, initpos)

    return State(IMUState(initquat, initvel, initpos, initomegabias, initaccbias, initcov))


def run():
    setup_logging()
    logger = logging.getLogger(__name__)

    simulator = Simulator(ttime=60, imu_rate=IMUSensor.RATE, gt_rate=IMUSensor.RATE, imu_noiseomega=IMUSensor.NOISE_OMEGA, 
                          imu_noiseacc=IMUSensor.NOISE_ACC, imu_biasomega=IMUSensor.BIAS_OMEGA, imu_biasacc=IMUSensor.BIAS_ACC,
                          pixnoise=CameraSensor.NOISE_STD)
    
    
    rr.log("ground_truth/world_frame", rr.Transform3D(translation=simulator.G_pos, mat3x3=simulator.G_orientation.rotationmat()), 
            rr.TransformAxes3D(axis_length=0.5), static=True)

    rr.log("ground_truth/house3D", rr.Mesh3D(vertex_positions=simulator.house3D["vertices"], triangle_indices=simulator.house3D["triangles"],
                                             vertex_colors=simulator.house3D["vertex_colors"], vertex_normals=simulator.house3D["vertex_normals"]),
                                             static=True)
    
    gtdata, imudata = simulator.generate("circle", np.pi, radius=5.0)

    gtposs, gtquats = gtdata
    imuaccs, imuomegas = imudata

    dtcam = IMUSensor.RATE / CameraSensor.RATE
    dt = simulator.gt_dt()
    logger.info(f"Ground truth dt: {dt:.6f} s, IMU dt: {simulator.imu_dt():.6f} s")

    state = initialize(simulator, gtposs, gtquats, dt)

    dt = simulator.imu_dt()
    timestamp = 0.0

    timestamps = []
    imutracks = []
    filtertracks = []
    poscovs = []

    for i in range(1, len(gtposs)):

        angvel = AngularVelocity(imuomegas[i])
        acc = LinearAcceleration(imuaccs[i])

        simulator.imu.propagate(dt, angvel, acc)

        state.propagate(dt, angvel, acc)


        if i % dtcam == 0:
            img = simulator.image(gtposs[i], gtquats[i])
            state.augment(img)
            rr.log("camera/image", rr.Image(img, color_model="BGR"))

        state.update()

        rr.set_time("time", duration=timestamp)
        rr.log("world/imu_track", rr.LineStrips3D([imutracks], colors=[0, 0, 255], radii=0.005))
        rr.log("world/imu_poses", rr.Transform3D(translation=simulator.imu.position.array, mat3x3=simulator.imu.quaternion.rotationmat().T), 
                rr.TransformAxes3D(axis_length=0.25))

        rr.log("world/filter_track", rr.LineStrips3D([filtertracks], colors=[255, 0, 0], radii=0.005))
        if state.camera_states.states:
            rr.log("world/filter_pose", rr.Transform3D(translation=state.camera_states.states[0].position.array,
                                                       mat3x3=state.camera_states.states[0].quaternion.rotationmat().T),
                                                       rr.TransformAxes3D(axis_length=0.25))

        rr.log("world/gt_track", rr.LineStrips3D([gtposs[:i]], colors=[0, 255, 0], radii=0.005))
        rr.log("world/gt_pose", rr.Transform3D(translation=gtposs[i], mat3x3=gtquats[i].rotationmat().T), 
                rr.TransformAxes3D(axis_length=0.35))

        timestamp += dt

        timestamps.append(timestamp)
        imutracks.append(simulator.imu.position.array)
        filtertracks.append(state.imu_state.position.array)
        poscovs.append(state.imu_state.covariance.matrix[12:15, 12:15])


    plot_trajectory(timestamps, gtposs, imutracks, filtertracks, poscovs)


if __name__ == "__main__":
    rr.init("ground_truth", spawn=True)
    rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    run()
