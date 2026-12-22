import cv2
from numpy.typing import NDArray
import numpy as np

from imu import IMU_STATE_DIMS
from .triangulation import Triangulation
from .constants import CAM_STATE_DIMS
from .camera_state import CameraState
from .feature_track import FeatureTrack, Point
from .tracking import Tracker
import logging

class FeatureTracks:
    def __init__(self):
        self.tracked_features: list[FeatureTrack] = []
        self._trackid = 0

        self.tracker = Tracker(mindist=20, border=10)
        self.triangulator = Triangulation()

        self._logger = logging.getLogger(name=__class__.__name__)

    @property
    def numfeatures(self) -> int:
        return len(self.tracked_features)

    def complete_features(self) -> list[FeatureTrack]:
        return [feature for feature in self.tracked_features if not feature._active]

    def numactive_features(self) -> int:
        return sum(1 for feature in self.tracked_features if feature.active)

    def remove_features(self, features: list[FeatureTrack]):
        toremove = []
        for feature in features:
            for tfeature in self.tracked_features:
                if feature.featid == tfeature.featid:
                    toremove.append(tfeature.featid)
                    break

        for featid in toremove:
            self.tracked_features = [f for f in self.tracked_features if f.featid != featid]

    def features_in_camera(self, camid: int) -> list[FeatureTrack]:
        # Returns a list of features that were observed in the specified camera state (camid).
        featurescam = []
        for feature in self.tracked_features:
            if feature.points[0].camid == camid:
                featurescam.append(feature)

        return featurescam


    def track(self, camid: int, imgprev: NDArray[np.uint8] | None, imgcurr: NDArray[np.uint8], C2_C1_R: NDArray[np.float64]):
        dispimg = cv2.cvtColor(imgcurr, cv2.COLOR_GRAY2BGR)

        features_prev, idx2idx = self.tracker.lastfeatures(self.tracked_features, False, False)

        if imgprev is not None: #and features_prev.shape[0] > 0:

            features_curr, valid, idx2idx = self.tracker.track(imgprev, imgcurr, self.tracked_features, C2_C1_R)

            self.tracker.assign_features(features_curr, valid, idx2idx, self.tracked_features, camid)
            features_prev = features_curr

        features_init = self.tracker.initialize(imgcurr, features_prev)
        for j in range(features_init.shape[0]):
            self.tracked_features.append(FeatureTrack(self._trackid, Point(camid, features_init[j, :].reshape(2))))
            self._trackid += 1

        for feature in self.tracked_features:
            if feature.numpoints < 3:
                continue

            for point in feature.points:
                x, y = int(point.array[0]), int(point.array[1])
                cv2.circle(dispimg, (x, y), 1, (0, 255, 0), -1)

            x, y = int(feature.points[-1].array[0]), int(feature.points[-1].array[1])
            cv2.circle(dispimg, (x, y), 3, (0, 0, 255), -1)

        cv2.imshow("Tracked Features", dispimg)
        cv2.waitKey(1)

    
    def residualize(self, features: list[FeatureTrack], camstates: list[CameraState], P: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        # Triangulate all complete features and return the residuals and Jacobians for the update step
        r0 = []
        H0 = []

        for feature in features:
            # Make sure the feature has enough points for triangulation
            if not feature.minpoints():
                self._logger.warning(f"Feature track {feature.featid} does not have enough points for triangulation. Required: {3}, Found: {feature.numpoints}.")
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


        if r0 and H0:
            r0 = np.concatenate(r0).reshape(-1)
            H0 = np.concatenate(H0).reshape(-1, IMU_STATE_DIMS + CAM_STATE_DIMS * len(camstates))
        else:
            r0 = np.array([], np.float64)
            H0 = np.array([], np.float64)
            
        self.remove_features(features)
        
        return H0, r0
