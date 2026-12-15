
import numpy as np
from numpy.typing import NDArray
from imu import Quaternion, Position, euler2quat
from core import EulerAngles

class GroundTruth:
    def __init__(self, hertz: float):
        self.hertz = hertz
        self.dt = 1.0 / hertz

    def generate_gt(self, sequence: str, ttime: float = 100, tangle: float = 2 * np.pi, radius: float = 5.0) -> tuple[list[NDArray[np.float64]], list[Quaternion]]:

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
            # self.G2IMU_T = Position(np.array([radius, 0, 0], np.float64))
            tangle = 2 * np.pi
            # Generate a circular trajectory in 3D space
            t = np.linspace(0, tangle, numsamples)
            # radii = np.linspace(radius-2, radius, numsamples)
            # radii = radius - 0.5 + 0.5*np.sin(t)
            x = radius * np.sin(t)
            y = radius * np.cos(t)
            # y = radius * np.ones(numsamples)
            # z = 2 + np.cos(4*t)
            z = np.ones(numsamples)*2
            positions = [np.array([x[i], y[i], z[i]]).reshape(-1) for i in range(numsamples)]

            angles = np.linspace(0, tangle, numsamples)
            for angle in angles:
                euler = EulerAngles(np.array([angle, 0, 0]))
                q = euler2quat(euler)
                orientations.append(q)

            return positions, orientations

        if sequence == "line":
            import math

            x = np.linspace(0, radius, numsamples)
            t = np.linspace(0, 2 * np.pi, numsamples)
            # y = np.sin(t)
            y = -4*np.ones(numsamples)
            z = np.cos(4*t)
            positions = [np.array([x[i], y[i], z[i]]).reshape(-1) for i in range(numsamples)]

            angles = np.linspace(0, -2 * np.pi, numsamples)
            # angles = np.zeros(numsamples)
            for i in range(numsamples):
                euler = EulerAngles(np.array([0, 0, 0]))
                q = euler2quat(euler)
                orientations.append(q)

            return positions, orientations