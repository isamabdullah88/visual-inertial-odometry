import numpy as np
from numpy.typing import NDArray
from sensors.camera import CameraSensor
import cv2
import logging

class Point:
    def __init__(self, camid: int, array: NDArray[np.float64]):
        self._logger = logging.getLogger(name=__class__.__name__)
        if array.shape[0] != 2:
            self._logger.error(f"Invalid point shape: {array.shape}. Expected (2,).")
            raise ValueError("Point must be a 2-element array")
        self.camid = camid
        self._array = array

    @property
    def array(self) -> NDArray[np.float64]:
        return self._array.copy()

    
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Point):
            return NotImplemented
        return self.camid == other.camid and np.array_equal(self.array, other.array)


    # TODO: Combine undistortion and normalization into single call to avoid repeated undistortion for each camera state in the optimization step.
    def undistort(self) -> "Point":
        K = CameraSensor().getintrinsics()
        D = CameraSensor().getD()

        if D[0] == 0.0 and D[1] == 0.0 and D[2] == 0.0 and D[3] == 0.0:
            #self._logger.debug(f"No distortion coefficients provided. Returning original point.")
            return self

        undt_pts = np.squeeze(cv2.undistortPoints(self.array.reshape(-1, 1, 2).copy(), K, D, P=K).reshape(-1, 2))
        # self._logger.debug(f"Undistorted point: {undt_pts} from original point: {self.array}")
        return Point(camid=self.camid, array=undt_pts.astype(np.float64))
        # return self.array

    def pixel2normalized(self) -> "Point":
        fu, fv, cu, cv = CameraSensor().INTRINSICS
        normpt = self.array
        normpt[0] = (normpt[0] - cu) / fu
        normpt[1] = (normpt[1] - cv) / fv
        # self._logger.debug(f"Normalized point: {normpt} from original point: {self.array}")
        
        return Point(camid=self.camid, array=normpt)