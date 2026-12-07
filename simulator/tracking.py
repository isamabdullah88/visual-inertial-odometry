import numpy as np
from numpy.typing import NDArray

import rerun as rr

class TrackingModel:
    def __init__(self):
        self.landmarks3D = self.getlandmarks3D()

    def getlandmarks3D(self) -> list[NDArray[np.float64]]:
        landmarks3D = []
        xs = np.linspace(-2.0, 2.0, 5)
        for i in range(5):
            x = xs[i]
            y = 0.0
            z = 2.0
            landmarks3D.append(np.array([x, y, z], np.float64))

        ys = np.linspace(-2.0, 2.0, 5)
        for i in range(5):
            x = 0.0
            y = ys[i]
            z = 2.0
            landmarks3D.append(np.array([x, y, z], np.float64))

        zs = np.linspace(1.0, 3.0, 5)
        for i in range(5):
            x = 0.0
            y = 0.0
            z = zs[i]
            landmarks3D.append(np.array([x, y, z], np.float64))
            
        return landmarks3D



if __name__ == "__main__":
    tracking_model = TrackingModel()

    rr.init("tracking_model", spawn=True)
    rr.log("tracking_model/landmarks3D", rr.Points3D(tracking_model.landmarks3D, colors=[255, 0, 0]), static=True)