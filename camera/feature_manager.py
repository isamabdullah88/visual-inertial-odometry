
import cv2
import numpy as np
from numpy.typing import NDArray
import logging
from .feature_track import FeatureTrack
from .camera_state import CameraState
from .tracking import Tracker
from .point import Point
from .constants import MIN_DISTANCE_BETWEEN_FEATURES, BORDER_SIZE, FEATURES_BASELINE_THRESHOLD


class FeatureManager:
    def __init__(self):
        self.tracked_features : list[FeatureTrack] = []
        self._trackid = 0

        self.tracker = Tracker(mindist=MIN_DISTANCE_BETWEEN_FEATURES, border=BORDER_SIZE)

        self.ZUPT = False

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
                if feature == tfeature:
                    # self._logger.debug(f"Removing feature track {feature.featid} from tracked features.")
                    removeidxs.append(i)
                elif feature.featid == tfeature.featid:
                    tfeature.remove_points(feature.points)

        for i in sorted(removeidxs, reverse=True):
            del self.tracked_features[i]

    def marginalize(self, camstates: list[CameraState], num_marginalize: int = 3) -> tuple[list[FeatureTrack], list[CameraState]]:
        # Collect {numstates} evenly spaced camera states and corresponding features. 
        numstates = len(camstates)
        features_ = []
        
        marginidxs = range(0, numstates-1, numstates // num_marginalize)
        camstates_ = [camstates[i] for i in marginidxs]
        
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
                # self._logger.debug(f"Adding camera state {state.id} to marginalization list as it does not observe any features.")

        self._logger.debug(f"All available features: {[feature.featid for feature in self.tracked_features]}")
        # Remove those points that are observed in the marginalized camera states even if all camera states are not in the feature track.
        for feature in self.tracked_features:
            self._logger.debug(f"Looking at feature track {feature.featid}")
            self._logger.debug(f"Feature track has following camera states: {[point.camid for point in feature.points]}")
            feature_ = None

            for point in feature.points:

                for camstate in camstates_:
                    if point.camid == camstate.id:
                        if feature_ is None:
                            feature_ = FeatureTrack(feature.featid, point)
                        else:
                            feature_.add_point(point)

            if feature_ is not None:
                features_.append(feature_)

        return features_, camstates_


    def track(self, camid: int, imgprev: NDArray[np.uint8] | None, imgcurr: NDArray[np.uint8], C2_C1_R: NDArray[np.float64]):
        dispimg = cv2.cvtColor(imgcurr.copy(), cv2.COLOR_GRAY2BGR)
        # dispimg = imgcurr.copy()

        # self._logger.debug(f"All tracked features: ")
        # for feature in self.tracked_features:
        #     self._logger.debug(f"Feature {feature.featid} with cameras: {[point.camid for point in feature.points]}")
        features_prev, idx2idx = self.tracker.lastfeatures(self.tracked_features, False, False)

        if imgprev is not None: #and features_prev.shape[0] > 0:

            features_curr, valid, idx2idx = self.tracker.track(imgprev, imgcurr, self.tracked_features, C2_C1_R)

            self.tracker.assign_features(features_curr, valid, idx2idx, self.tracked_features, camid)

            self.ZUPT = self.isZUPT(features_prev, features_curr)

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


    def isZUPT(self, features_prev: NDArray[np.float64], features_curr: NDArray[np.float64]) -> bool:
        # Compute the median baseline between two sets of features
        if features_prev.shape[0] == 0 or features_curr.shape[0] == 0:
            return False

        baselines = np.linalg.norm(features_curr - features_prev, axis=1)
        self._logger.debug(f"Baseline shape: {baselines.shape}. Baselines: {baselines}.")
        median_baseline = np.median(baselines)
        self._logger.debug(f"Median baseline between tracked features: {median_baseline:.4f}. ZUPT threshold: {FEATURES_BASELINE_THRESHOLD:.4f}.")

        return median_baseline < FEATURES_BASELINE_THRESHOLD