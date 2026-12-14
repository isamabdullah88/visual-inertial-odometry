import logging
import numpy as np
from numpy.typing import NDArray
from scipy.stats import chi2
from .point import Point
from .camera_state import CameraState
from .constants import MIN_NUM_POINTS_FOR_TRIANGULATION, BASELINE_THRESHOLD
from sensors import CameraSensor

class FeatureTrack:
    def __init__(self, featid: int, initpt: Point):
        self.featid = featid
        self.points: list[Point] = [initpt]
        self._active = True
        self.camid_first = initpt.camid
        self.camid_last = initpt.camid

        self._logger = logging.getLogger(name=__class__.__name__)

    @property
    def numpoints(self) -> int:
        return len(self.points)
    
    @property
    def active(self) -> bool:
        return self._active

    def deactivate(self):
        self._active = False

    def get_point(self, idx: int) -> Point:
        if idx < 0 or idx >= len(self.points):
            #self._logger.warning(f"Index {idx} out of range for feature track {self.featid}. Returning last point.")
            return self.points[-1]
        return self.points[idx]

    def get_last_point(self) -> Point:
        return self.points[-1]

    def add_point(self, point: Point):
        self.points.append(point)
        self.camid_last = point.camid

    def baseline_camids(self) -> tuple[int, int]:
        return self.camid_first, self.camid_last

    def camid2point(self, camid: int) -> Point | None:
        for point in self.points:
            if point.camid == camid:
                return point
        self._logger.warning(f"Camera ID {camid} not found in feature track {self.featid}.")
        return None

    def minpoints(self) -> bool:
        if self.numpoints < MIN_NUM_POINTS_FOR_TRIANGULATION:
            #self._logger.warning(f"Feature track {self.featid} has less than {MIN_NUM_POINTS_FOR_TRIANGULATION} points. Skipping triangulation.")
            return False
        return True

    def camera_baseline(self, camstates: list[CameraState]) -> bool:
        # Calculate the maximum baseline between a pair of camera states in which the feature was observed.
        max_baseline = 0.0
        camid_first = self.camid_first
        camid_last = self.camid_last
        for camstate1 in camstates:
            for camstate2 in camstates:
                if camstate1.id == camstate2.id:
                    continue

                baseline = np.linalg.norm((camstate1.position - camstate2.position).array)

                if baseline > max_baseline:
                    max_baseline = baseline
                    camid_first = camstate1.id
                    camid_last = camstate2.id

        if max_baseline >= BASELINE_THRESHOLD:
            self.camid_first = camid_first
            self.camid_last = camid_last
            #self._logger.info(f"Feature track {self.featid} has sufficient baseline ({max_baseline:.4f} m) between camera states {camid_first} and {camid_last}.")
            return True
        else:
            self._logger.warning(f"Feature track {self.featid} has insufficient baseline ({max_baseline:.4f} m). Minimum required is {BASELINE_THRESHOLD:.4f} m.")
            return False



    def mahalanobis_gate(self, rn: NDArray[np.float64], Hn: NDArray[np.float64], P: NDArray[np.float64],
                         sigma: float=CameraSensor.NOISE_STD, confidence=0.95):
        # Calculate the Mahalanobis distance for the residual and Jacobian of the feature track.
        # rn: Residual vector for the feature track.
        # Hn: Jacobian matrix for the feature track.
        # P: Covariance matrix of the state.
        # sigma: Standard deviation of the measurement noise.
        # confidence: Confidence level for the gate (default is 95%).

        # Compute the innovation covariance
        S = Hn @ P @ Hn.T + sigma**2 * np.eye(Hn.shape[0])

        # Compute the Mahalanobis distance
        mhdistance = rn.T @ np.linalg.inv(S) @ rn
        self._logger.debug(f"Mahalanobis distance for feature track {self.featid}: {mhdistance:.4f}")

        # Determine the threshold based on the chi-squared distribution
        threshold = chi2.ppf(confidence, df=rn.shape[0])
        self._logger.debug(f"Mahalanobis gating threshold for feature track {self.featid} at {confidence*100:.1f}% confidence: {threshold:.4f}")

        if mhdistance < threshold:
            return True
        else:
            self._logger.warning(f"Feature track {self.featid} failed Mahalanobis gating. Distance: {mhdistance:.4f}, Threshold: {threshold:.4f}")
            return False


        