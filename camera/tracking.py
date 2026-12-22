import cv2
import numpy as np
from numpy.typing import NDArray
import logging

from .feature_track import FeatureTrack
from .point import Point
from .ransac import TwoPointRANSAC
from .constants import NUM_MAX_FEATURES, CORNER_QUALITY, ERROR_THRESH_FB, MAX_ERROR_FB

class Tracker:
    # TODO: Get config parameters from constants
    def __init__(self, mindist: int = 10, border: int = 10):
        self.mindist = mindist
        self.maxfeatures = NUM_MAX_FEATURES
        self.corner_quality = CORNER_QUALITY
        self.border = border
        self._logger = logging.getLogger(name=__class__.__name__)

        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.twopoint_ransac = TwoPointRANSAC()

        self._logger = logging.getLogger(name=__class__.__name__)

    def lastfeatures(self, features: list[FeatureTrack], undistort: bool, normalize: bool) -> tuple[NDArray[np.float64], dict[int, int]]:

        frame_features = np.empty((0, 2), dtype=np.float64)
        idx2idx = {}

        idx = 0
        for i, feature in enumerate(features):
            if feature.active:
                lpoint = feature.get_last_point()

                if undistort:
                    lpoint = lpoint.undistort()
                if normalize:
                    lpoint = lpoint.pixel2normalized()

                frame_features = np.vstack((frame_features, np.array(lpoint.array, dtype=np.float64)))
                idx2idx[idx] = i
                idx += 1

        return frame_features.reshape(-1, 2), idx2idx

    def assign_features(self, features: NDArray[np.float64], valid, idx2idx: dict[int, int], feature_tracks: list[FeatureTrack], camid: int):
        for i in range(features.shape[0]):
            idx = idx2idx[i]
            if valid[i]:
                feature_tracks[idx].add_point(Point(camid, features[i, :].reshape(2)))
            else:
                feature_tracks[idx].deactivate()
        

    def prepmask(self, features: NDArray[np.float64], width: int, height: int) -> NDArray[np.uint8]:
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[self.border:height-self.border, self.border:width-self.border] = 255

        for j in range(features.shape[0]):
            x = features[j, 0]
            y = features[j, 1]

            x, y = int(x), int(y)
            cv2.circle(mask, (x, y), radius=self.mindist, color=(0, 0, 0), thickness=-1)

        return mask

    def initialize(self, img: NDArray[np.uint8], features: NDArray[np.float64]) -> NDArray[np.float64]:
        if img.ndim != 2:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        img = self._clahe.apply(img)

        height, width = img.shape[:2]
        
        mask = self.prepmask(features, width, height)

        maxcorners = self.maxfeatures - features.shape[0]

        if maxcorners <= 0:
            return np.empty((0, 2), dtype=np.float64)

        corners = cv2.goodFeaturesToTrack(img, maxcorners, self.corner_quality, self.mindist, mask=mask, useHarrisDetector=False)

        if (corners is None) or (corners.shape[0] == 0):
            self._logger.warning(f"No new features found in the image.")
            return np.empty((0, 2), dtype=np.float64)
        
        criteria = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 30, 0.01)
        cv2.cornerSubPix(img, corners, (5, 5), (-1, -1), criteria)

        shift = np.linalg.norm(corners[:, 0, :] - corners[:, 0, :], axis=1)
        valid = shift < 2.0

        return corners[valid, 0, :]



    def fwdbkwd_prune(self, features: NDArray[np.float64], imgprev: NDArray[np.uint8], imgcurr: NDArray[np.uint8], winsize=(21, 21),
                      maxlevel=3) -> tuple[NDArray[np.float64], NDArray[np.bool]]:
        
        p0 = features.reshape(-1, 1, 2).astype(np.float32)
        self._logger.info(f"Tracking {p0.shape[0]} features from previous image to current image.")

        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.01)
        
        p1, stfwd, errfwd = cv2.calcOpticalFlowPyrLK(imgprev, imgcurr, p0, None, winSize=winsize, maxLevel=maxlevel,
                                                        criteria=criteria)

        p0back, stback, errback = cv2.calcOpticalFlowPyrLK(imgcurr, imgprev, p1, None, winSize=winsize, maxLevel=maxlevel,
                                                            criteria=criteria)

        ptscurr = p1.reshape(-1, 2).astype(np.float64)
        fb_err = np.linalg.norm(p0.reshape(-1, 2) - p0back.reshape(-1, 2), axis=1)

        height, width = imgcurr.shape[:2]
        inbounds = (
            (ptscurr[:, 0] >= self.border) & (ptscurr[:, 0] < width-self.border)
                & (ptscurr[:, 1] >= self.border) & (ptscurr[:, 1] < height-self.border)
        )

        valid = (
            (stfwd.ravel() == 1) & (stback.ravel() == 1)
            & inbounds & (fb_err < ERROR_THRESH_FB) & (errfwd.ravel() <= MAX_ERROR_FB)
        )

        return ptscurr, valid

    def undistort_and_normalize(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        undistorted_features = np.empty_like(features)
        for i in range(features.shape[0]):
            pt = Point(camid=-1, array=features[i, :].reshape(2))
            undistorted_pt = pt.undistort()
            normalized_pt = undistorted_pt.pixel2normalized()
            undistorted_features[i, :] = normalized_pt.array

        return undistorted_features

    def track(self, imgprev: NDArray[np.uint8], imgcurr: NDArray[np.uint8], features: list[FeatureTrack], C2_C1_R: NDArray[np.float64], 
              winsize=(21, 21), maxlevel=3) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:

        if imgprev.ndim != 2:
            imgprev = cv2.cvtColor(imgprev, cv2.COLOR_BGR2GRAY)
        if imgcurr.ndim != 2:
            imgcurr = cv2.cvtColor(imgcurr, cv2.COLOR_BGR2GRAY)

        imgprev = self._clahe.apply(imgprev)
        imgcurr = self._clahe.apply(imgcurr)

        ptsprev, idx2idx = self.lastfeatures(features, undistort=False, normalize=False)

        self._logger.info(f"Ptsprev shape: {ptsprev.shape}")
        ptscurr, valid = self.fwdbkwd_prune(ptsprev, imgprev, imgcurr, winsize, maxlevel)

        # return ptscurr, valid, idx2idx

        ptsC1, _ = self.lastfeatures(features, undistort=True, normalize=True)
        ptsC2 = self.undistort_and_normalize(ptscurr.copy())

        self._logger.info(f"Ptsprev_ransac shape: {ptsC1.shape}, ptsC2 shape: {ptsC2.shape}, valid points: {np.sum(valid)}")

        inliers = self.twopoint_ransac.ransac(ptsC1, ptsC2, valid, C2_C1_R)

        return ptscurr, inliers, idx2idx




