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
        removeidxs = []

        for feature in features:
            for i, tfeature in enumerate(self.tracked_features):
                # TODO: Feature removal is not correctly happening.
                if feature == tfeature:
                    self._logger.debug(f"Removing feature track {feature.featid} from tracked features.")
                    removeidxs.append(i)
                else:
                    tfeature.remove_points(feature.points)
                # elif feature.featid == tfeature.featid:
                #     tfeature.remove_points(feature.points)

        self._logger.debug(f"Removing {len(removeidxs)} features from tracked features.")
        for i in sorted(removeidxs, reverse=True):
            del self.tracked_features[i]

    def marginalize(self, camstates: list[CameraState], num_marginalize: int = 3) -> tuple[list[FeatureTrack], list[CameraState]]:
        # Collect {numstates} evenly spaced camera states and corresponding features. 
        numstates = len(camstates)
        features_ = []
        camstate1 = camstates[0]
        marginidxs = range(1, numstates-2, numstates // num_marginalize)
        camstates_ = [camstates[i] for i in marginidxs]
        numstates_ = len(camstates_)
        self._logger.debug(f"Marginalizing following cameras: {[state.id for state in camstates_]}")

        # Also add all camera states to the marginalization list that do not observe any of the features.
        for state in camstates:
            if state in camstates_:
                continue

            state_observes = False
            for feature in self.tracked_features:
                for point in feature.points:
                    if state.id == point.camid:
                        state_observes = True

            if not state_observes:
                camstates_.append(state)
                self._logger.debug(f"Adding camera state {state.id} to marginalization list as it does not observe any features.")



        self._logger.debug(f"All available features: {[feature.featid for feature in self.tracked_features]}")
        # Remove those points that are observed in the marginalized camera states even if all camera states are not in the feature track.
        for feature in self.tracked_features:
            self._logger.debug(f"Looking at feature track {feature.featid}")
            self._logger.debug(f"Feature track has following camera states: {[point.camid for point in feature.points]}")
            feature_ = None

            for point in feature.points:

                for camstate in camstates_:
                    if point.camid == camstate.id:
                        # if (stateidx < numstates_) and (point.camid == camstates_[stateidx].id):
                        if feature_ is None:
                            feature_ = FeatureTrack(feature.featid, point)
                        else:
                            feature_.add_point(point)

            # Remove the points from the original feature track that correspond to the marginalized camera states.
            # if feature == feature_:
            #     self.tracked_features.remove(feature)
            # else:
            #     feature.remove_points(feature_.points if feature_ is not None else [])

            if feature_ is not None:
                features_.append(feature_)
            else:
                self._logger.debug(f"This feature {feature.featid} has not been added")

        return features_, camstates_
    
    def track(self, camid: int, imgprev: NDArray[np.uint8] | None, imgcurr: NDArray[np.uint8], C2_C1_R: NDArray[np.float64]):
        # dispimg = cv2.cvtColor(imgcurr.copy(), cv2.COLOR_GRAY2BGR)
        dispimg = imgcurr.copy()

        features_prev, idx2idx = self.tracker.lastfeatures(self.tracked_features, False, False)

        if imgprev is not None: #and features_prev.shape[0] > 0:

            features_curr, valid, idx2idx = self.tracker.track(imgprev, imgcurr, self.tracked_features, C2_C1_R)

            self.tracker.assign_features(features_curr, valid, idx2idx, self.tracked_features, camid)
            features_prev = features_curr

        features_init = self.tracker.initialize(imgcurr, features_prev)
        for j in range(features_init.shape[0]):
            self.tracked_features.append(FeatureTrack(self._trackid, Point(camid, features_init[j, :].reshape(2))))
            self._trackid += 1

        self._logger.debug(f"Tracked {len(self.tracked_features)} features in total. Active features: {self.numactive_features()}. Complete features: {len(self.complete_features())}.")
        for feature in self.tracked_features:
            if feature.numpoints < 2:
                continue

            if not feature.active:
                continue

            for point in feature.points:
                x, y = int(point.array[0]), int(point.array[1])
                cv2.circle(dispimg, (x, y), 1, (0, 255, 0), -1)

            x, y = int(feature.points[-1].array[0]), int(feature.points[-1].array[1])
            cv2.circle(dispimg, (x, y), 3, (0, 0, 255), -1)
            # cv2.putText(dispimg, f"ID: {feature.featid}", (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        cv2.imshow("Tracked Features", dispimg)
        cv2.waitKey(1)

    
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

        self.remove_features(features)
        
        return H0, r0
