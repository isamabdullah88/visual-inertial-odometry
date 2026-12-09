
import numpy as np
from numpy.typing import NDArray
from imu import Quaternion, Position, euler2quat
from core import EulerAngles

class GroundTruth:
    def __init__(self, hertz: int):
        self.hertz = hertz
        self.dt = 1.0 / hertz

    def generate_gt(self, sequence: str, ttime: int = 100, tangle: float = 2 * np.pi, radius: float = 5.0) -> tuple[list[NDArray[np.float64]], list[Quaternion]]:

        positions = []
        orientations = []
        numsamples = int(ttime * self.hertz)

        if sequence == "stationary":
            self.G2IMU_T = Position(np.array([0, 0, 0], np.float64))
            # Generate a stationary trajectory in 3D space
            positions = [np.array([0, 0, 0]).reshape(-1) for _ in range(ttime)]
            orientations = [euler2quat(EulerAngles(np.array([np.pi/4, np.pi/6, np.pi/3]))) for _ in range(ttime)]
            return positions, orientations

        if sequence == "circle":
            self.G2IMU_T = Position(np.array([radius, 0, 0], np.float64))
            # tangle = 2 * np.pi
            # Generate a circular trajectory in 3D space
            t = np.linspace(0, tangle, numsamples)
            # radii = np.linspace(radius-2, radius, numsamples)
            # radii = radius - 0.5 + 0.5*np.sin(t)
            x = radius * np.sin(t)
            y = radius * np.cos(t)
            z = 2 + 0.5 * np.cos(8*t)
            # z = np.ones(numsamples)*2
            positions = [np.array([x[i], y[i], z[i]]).reshape(-1) for i in range(numsamples)]

            angles = np.linspace(0, tangle, numsamples)
            for angle in angles:
                euler = EulerAngles(np.array([-angle, 0, 0]))
                q = euler2quat(euler)
                orientations.append(q)

            return positions, orientations

        if sequence == "line":
            self.G2IMU_T = Position(np.array([0, 0, 0], np.float64))
            
            x = np.linspace(-radius, radius, numsamples)
            y = -np.ones(numsamples)*2
            z = np.ones(numsamples)*2  # Keep z constant for a flat line
            positions = [np.array([x[i], y[i], z[i]]).reshape(-1) for i in range(numsamples)]

            # angles = np.linspace(0, -2 * np.pi, numsamples)
            angles = np.zeros(numsamples)
            for i in range(numsamples):
                euler = EulerAngles(np.array([0, 0, 0]))
                q = euler2quat(euler)
                print('quat: ', q.array)
                orientations.append(q)

            return positions, orientations