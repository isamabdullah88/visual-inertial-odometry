from numpy.typing import NDArray
import numpy as np
import cv2

from imu import IMU_STATE_DIMS
from .triangulation import Triangulation
from .constants import CAM_STATE_DIMS, NUM_MAX_FEATURES, RESIDUAL_NORM_THRESHOLD
from .camera_state import CameraState
from .feature_track import FeatureTrack, Point
from .tracking import Tracker
import logging

class FeatureTracks:
    def __init__(self):
        self.tracked_features: list[FeatureTrack] = []
        self._trackid = 0

        self.tracker = Tracker(mindist=20, maxfeat_percell=50, border=10)
        self.triangulator = Triangulation()

        self._logger = logging.getLogger(name=__class__.__name__)

        self._imgidx = 0

    @property
    def numfeatures(self) -> int:
        return len(self.tracked_features)

    def complete_features(self) -> list[FeatureTrack]:
        return [feature for feature in self.tracked_features if not feature._active]

    def numactive_features(self) -> int:
        return sum(1 for feature in self.tracked_features if feature.active)

    def remove_features(self, features: list[FeatureTrack]):
        #self._logger.info(f"Removing features after being tracked.")
        # self._logger.info(f"Features to remove: {[feature.featid for feature in features]}")
        toremove = []
        for feature in features:
            for tfeature in self.tracked_features:
                if feature.featid == tfeature.featid:
                    toremove.append(tfeature.featid)
                    break

        for featid in toremove:
            self.tracked_features = [f for f in self.tracked_features if f.featid != featid]
        # self._logger.info(f"Removed features: {toremove}")

    def features_in_camera(self, camid: int) -> list[FeatureTrack]:
        # Returns a list of features that were observed in the specified camera state (camid).
        featurescam = []
        for feature in self.tracked_features:
            if feature.points[0].camid == camid:
                featurescam.append(feature)

        return featurescam
    

    # def init_features(self, imgcurr: NDArray[np.uint8], camid: int, maxcorners: int):
    #     mask = np.zeros_like(imgcurr)
    #     mask[:] = 255
    #     for trackfeat in self.tracked_features:
    #         if trackfeat.active:
    #             lastpt = trackfeat.get_last_point()
    #             x, y = int(lastpt.array[0]), int(lastpt.array[1])
    #             cv2.circle(mask, (x, y), radius=20, color=0, thickness=-1)

    #     features = cv2.goodFeaturesToTrack(imgcurr, maxcorners, 0.9, 20, mask=mask)
    #     if features is None:
    #         #self._logger.warning(f"No new features found for camera {camid}.")
    #         return
    #     #self._logger.info(f"Initialized features with shape: {features.shape} for camera {camid}.")
    #     features = features.reshape(-1, 2)
    #     for i in range(features.shape[0]):
    #         self.tracked_features.append(FeatureTrack(self.numfeatures + i, Point(camid, features[i])))



    def track(self, camid: int, imgprev: NDArray[np.uint8] | None, imgcurr: NDArray[np.uint8]):
        # self.disp_img = cv2.cvtColor(imgcurr.copy(), cv2.COLOR_GRAY2BGR)
        self.dispimg = imgcurr.copy()

        # if imgprev is not None:
        #     imgprev = np.array(self._clahe.apply(imgprev), dtype=np.uint8)

        # imgcurr = np.array(self._clahe.apply(imgcurr), dtype=np.uint8)

        # if imgprev is None or self.numactive_features() == 0:
        #     self._logger.info(f"Initializing features for current camera {camid}.")
        #     features_init = self.tracker.initialize(imgcurr, self.tracked_features)

        features_prev, idx2idx = self.tracker.lastfeatures(self.tracked_features)
        self._logger.info(f"Tracking features to camera {camid}. Number of features to track: {features_prev.shape[0]}.")

        if imgprev is not None and features_prev.shape[0] > 0:
            features_curr, valid = self.tracker.track(imgprev, imgcurr, features_prev)

            self.tracker.assign_features(features_curr, valid, idx2idx, self.tracked_features, camid)
            # for i in range(features_curr.shape[0]):
            #     if valid[i]:
            #         self.tracked_features[i].add_point(Point(camid, np.squeeze(features_curr[i, :])))
            #         # cv2.circle(self.disp_img, np.squeeze(features_curr[i, :]).astype(int), radius=3, color=(0, 0, 255), thickness=-1)
            #     else:
            #         self.tracked_features[i].deactivate()
                    # self._logger.info(f"Feature {i} lost, removing from tracked features.")
            features_prev = features_curr

        # features_curr = self.tracker.lastfeatures(self.tracked_features, camid)

        features_init = self.tracker.initialize(imgcurr, features_prev)
        for j in range(features_init.shape[0]):
            self.tracked_features.append(FeatureTrack(self._trackid, Point(camid, features_init[j, :].reshape(2))))
            self._trackid += 1

        # for feature in self.tracked_features:
        #     if not feature.active:
        #         continue

        #     if len(feature.points) < 3:
        #         continue
            
        #     for point in feature.points:
        #             cv2.circle(self.dispimg, point.array.astype(int), radius=2, color=(0, 255, 0), thickness=1)
        #     lpoint = feature.get_last_point()
        #     cv2.circle(self.dispimg, lpoint.array.astype(int), radius=3, color=(0, 0, 255), thickness=2)

        # cv2.imshow("Feature Tracking", self.dispimg)
        # cv2.waitKey(0)
        # cv2.imwrite(f"./images/{self._imgidx:04d}.png", self.dispimg)
        # self._imgidx += 1

    
    def residualize(self, features: list[FeatureTrack], camstates: list[CameraState], P: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        # Triangulate all complete features and return the residuals and Jacobians for the update step
        r0 = []
        H0 = []

        for feature in features:

            self._logger.debug(f"Processing feature track {feature.featid}")
            # Make sure the feature has enough points for triangulation
            if not feature.minpoints():
                self._logger.warning(f"Feature track {feature.featid} does not have enough points for triangulation. Required: {3}, Found: {feature.numpoints}.")
                continue

            # Camera baseline gate
            if not feature.camera_baseline(camstates):
                # self._logger.warning(f"Feature track {feature.featid} does not have sufficient camera baseline for triangulation.")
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
