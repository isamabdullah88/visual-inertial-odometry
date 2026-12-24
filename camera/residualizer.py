import cv2
from numpy.typing import NDArray
import numpy as np

from imu import IMU_STATE_DIMS
from .triangulation import Triangulation
from .constants import CAM_STATE_DIMS, MIN_NUM_POINTS_FOR_TRIANGULATION
from .camera_state import CameraState
from .feature_track import FeatureTrack, Point
from .tracking import Tracker
import logging

class Residualizer:
    def __init__(self):

        self.triangulator = Triangulation()

        self._logger = logging.getLogger(name=__class__.__name__)

    
    def residualize(self, features: list[FeatureTrack], camstates: list[CameraState], P: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        # Triangulate all complete features and return the residuals and Jacobians for the update step

        r0 = []
        H0 = []

        self._logger.debug(f"Available feature ids: {', '.join(str(f.featid) for f in features)}")
        self._logger.debug(f"Avaialble camera state ids: {', '.join(str(c.id) for c in camstates)}")

        residualizedcount = 0
        for feature in features:
            # Make sure the feature has enough points for triangulation
            if not feature.minpoints():
                self._logger.warning(f"Feature track {feature.featid} does not have enough points for triangulation. Required: {MIN_NUM_POINTS_FOR_TRIANGULATION}, Found: {feature.numpoints}.")
                continue

            # Camera baseline gate
            if not feature.camera_baseline(camstates):
                self._logger.warning(f"Feature track {feature.featid} does not have sufficient camera baseline for triangulation.")
                continue

            # Rotation-compensated parallax gate
            if not self.triangulator.parallax_gate(feature, camstates):
                self._logger.warning(f"Feature track {feature.featid} does not have sufficient parallax for triangulation.")
                continue
            
            r0_, H0_ = self.triangulator.triangulate(camstates, feature)

            if r0_.shape[0] == 0 or H0_.shape[0] == 0:
                self._logger.warning(f"Triangulation failed for feature track {feature.featid}.")
                continue

            if not feature.mahalanobis_gate(r0_, H0_, P, confidence=0.95):
                    self._logger.warning(f"Feature track {feature.featid} failed Mahalanobis gating. Discarding feature.")
                    continue

            if (r0_.shape[0] > 0) and (H0_.shape[0] > 0):
                r0.append(r0_)
                H0.append(H0_)

                residualizedcount += 1


        if r0 and H0:
            r0 = np.concatenate(r0).reshape(-1)
            H0 = np.concatenate(H0).reshape(-1, IMU_STATE_DIMS + CAM_STATE_DIMS * len(camstates))
        else:
            r0 = np.array([], np.float64)
            H0 = np.array([], np.float64)

        self._logger.info(f"Residualized {residualizedcount} features out of {len(features)} complete features.")
        
        return H0, r0
