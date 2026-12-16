import cv2
import numpy as np
from numpy.typing import NDArray
import logging

from .feature_track import FeatureTrack
from .point import Point

class Tracker:
    def __init__(self, gridrows: int = 3, gridcols: int = 3, mindist: int = 10, maxfeat_percell: int = 20, border: int = 10):
        self.rows = gridrows
        self.cols = gridcols
        self.mindist = mindist
        self.maxfeat_percell = maxfeat_percell
        self.border = border

        self.featcell_count = np.zeros((self.rows+1, self.cols+1), dtype=int)


        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        # self._tracker_params = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

        self._logger = logging.getLogger(name=__class__.__name__)

    def lastfeatures(self, features: list[FeatureTrack]) -> tuple[NDArray[np.float32], dict[int, int]]:
        frame_features = np.empty((0, 2), dtype=np.float32)
        idx2idx = {}

        idx = 0
        for i, feature in enumerate(features):
            if feature.active:
                lpoint = feature.get_last_point()
                frame_features = np.vstack((frame_features, np.array(lpoint.array.copy(), dtype=np.float32)))
                idx2idx[idx] = i
                idx += 1

        return frame_features.reshape(-1, 2), idx2idx

    def assign_features(self, features: NDArray[np.float32], valid, idx2idx: dict[int, int], feature_tracks: list[FeatureTrack], camid: int):
        for i in range(features.shape[0]):
            idx = idx2idx[i]
            if valid[i]:
                feature_tracks[idx].add_point(Point(camid, features[i, :].reshape(2)))
            else:
                feature_tracks[idx].deactivate()
        

    def prepmask(self, features: NDArray[np.float32], width: int, height: int, rowsize: int, colsize: int) -> NDArray[np.uint8]:
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[self.border:height-self.border, self.border:width-self.border] = 255

        for j in range(features.shape[0]):
            x = features[j, 0]
            y = features[j, 1]

            x, y = int(x), int(y)
            cv2.circle(mask, (x, y), radius=self.mindist, color=(0, 0, 0), thickness=-1)

            row = y // rowsize
            col = x // colsize

            self.featcell_count[row, col] += 1
        # self._logger.info(f"Feature cell counts:\n{self.featcell_count}")
        return mask

    def initialize(self, img: NDArray[np.uint8], features: NDArray[np.float32]) -> NDArray[np.float32]:
        if img.ndim != 2:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        img = self._clahe.apply(img)

        height, width = img.shape[:2]
        rows = 3
        rowsize = height // rows
        cols = 3
        colsize = width // cols

        self.featcell_count = np.zeros((self.rows+1, self.cols+1), dtype=int)
        mask = self.prepmask(features, width, height, rowsize, colsize)

        prefeatures = []
        # for row in range(0, height, rowsize):
        #     for col in range(0, width, colsize):
                # maxcorners = self.maxfeat_percell - self.featcell_count[row//rowsize, col//colsize]
        maxcorners = self.maxfeat_percell - features.shape[0]
        # self._logger.info(f"Cell ({row//rowsize}, {col//colsize}) has {self.featcell_count[row//rowsize, col//colsize]} features. Max corners to detect: {maxcorners}")

        if maxcorners <= 0:
            return np.empty((0, 2), dtype=np.float32)

        # maskpatch = mask[row:row+rowsize, col:col+colsize]
        # imgpatch = img[row:row+rowsize, col:col+colsize]
        # corners = cv2.goodFeaturesToTrack(imgpatch, maxcorners, 0.7, self.mindist, mask=maskpatch, useHarrisDetector=False)
        corners = cv2.goodFeaturesToTrack(img, maxcorners, 0.5, self.mindist, mask=mask, useHarrisDetector=False)

        # if (corners is not None) and corners.shape[0] > 0:
            # corners[:, 0, 1] += row
            # corners[:, 0, 0] += col
            # self._logger.info(f"corners shape: {corners.shape}")
            # prefeatures.append(corners)

        if (corners is None) or (corners.shape[0] == 0):
            self._logger.warning(f"No new features found in the image.")
            return np.empty((0, 2), dtype=np.float32)
        
        # features = np.concatenate(prefeatures)
        # features = corners.reshape(-1, 2)

        criteria = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 30, 0.01)
        cv2.cornerSubPix(img, corners, (5, 5), (-1, -1), criteria)

        shift = np.linalg.norm(corners[:, 0, :] - corners[:, 0, :], axis=1)
        valid = shift < 2.0

        self._logger.info(f"Initialized {corners.shape[0]} corners, {np.sum(valid)} are valid after subpixel refinement.")

        return corners[valid, 0, :]


    def track(self, imgprev: NDArray[np.uint8], imgcurr: NDArray[np.uint8], features: NDArray[np.float32], winsize=(21, 21),
              maxlevel=3, fbthresh=0.1, maxerr=5.0) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:

        if imgprev.ndim != 2:
            imgprev = cv2.cvtColor(imgprev, cv2.COLOR_BGR2GRAY)
        if imgcurr.ndim != 2:
            imgcurr = cv2.cvtColor(imgcurr, cv2.COLOR_BGR2GRAY)

        imgprev = self._clahe.apply(imgprev)
        imgcurr = self._clahe.apply(imgcurr)

        height, width = imgcurr.shape[:2]

        # p0 = np.array([feature.get_last_point().array for feature in features], dtype=np.float32).reshape(-1, 1, 2)
        p0 = features.reshape(-1, 1, 2)

        self._logger.info(f"Tracking {p0.shape[0]} features from previous image to current image.")
        
        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.01)

        p1, stfwd, errfwd = cv2.calcOpticalFlowPyrLK(imgprev, imgcurr, p0, None, winSize=winsize, maxLevel=maxlevel,
                                                     criteria=criteria)

        p0back, stback, errback = cv2.calcOpticalFlowPyrLK(imgcurr, imgprev, p1, None, winSize=winsize, maxLevel=maxlevel,
                                                           criteria=criteria)

        ptscurr = p1.reshape(-1, 2)
        fb_err = np.linalg.norm(p0.reshape(-1, 2) - p0back.reshape(-1, 2), axis=1)

        inbounds = (
            (ptscurr[:, 0] >= self.border) & (ptscurr[:, 0] < width-self.border)
             & (ptscurr[:, 1] >= self.border) & (ptscurr[:, 1] < height-self.border)
        )

        valid = (
            (stfwd.ravel() == 1) & (stback.ravel() == 1)
            & inbounds & (fb_err < fbthresh) & (errfwd.ravel() <= maxerr)
        )

        # Reduce the feature cell counts for features that are no longer valid
        # for i, feature in enumerate(features):
        # for j in range(ptscurr.shape[0]):
        #     if not valid[j]:
        #         x, y = ptscurr[j, 0], ptscurr[j, 1]
        #         row = y // (height // self.rows)
        #         col = x // (width // self.cols)
        #         self.featcell_count[int(row), int(col)] -= 1

        return ptscurr, valid




if __name__ == '__main__':
    import os
    import pandas as pd
    from core import setup_logging

    setup_logging()
    logger = logging.getLogger()

    # camdir = "../Datasets/machine_hall/MH_01_easy/mav0/cam0"
    camdir = "./images-prev/"
    # csvpath = os.path.join(camdir, "data.csv")

    # metainfo = pd.read_csv(csvpath)
    # logger.info(f"Total images: {len(metainfo)}")

    # imglist = metainfo.iloc[:, 1]

    tracker = Tracker(mindist=20, maxfeat_percell=50, border=20)
    feature_tracks = []
    trackid = 0


    NUM_SAMPLES = 1000
    for i in range(1, NUM_SAMPLES):
        # imgprevpath = f"{camdir}/data/{imglist[i-1]}"
        # imgpath = f"{camdir}/data/{imglist[i]}"
        imgprevpath = f"{camdir}/{i-1:04d}.png"
        imgpath = f"{camdir}/{i:04d}.png"

        imgprev = cv2.imread(imgprevpath, cv2.IMREAD_GRAYSCALE)
        imgcurr = cv2.imread(imgpath, cv2.IMREAD_GRAYSCALE)

        features_prev, idx2idx = tracker.lastfeatures(feature_tracks)

        if feature_tracks:
            features, valid = tracker.track(imgprev.copy(), imgcurr.copy(), features_prev)

            tracker.assign_features(features, valid, idx2idx, feature_tracks, i)

        features = tracker.initialize(imgcurr.copy(), features_prev)

        for j in range(features.shape[0]):
            feature_tracks.append(FeatureTrack(trackid, Point(i, features[j, :].reshape(2))))
            trackid += 1

        logger.info(f"Features initialized: {features.shape}")


        # Draw points
        dispimg = cv2.cvtColor(imgcurr.copy(), cv2.COLOR_GRAY2BGR)

        for feature in feature_tracks:
            if not feature.active:
                continue

            if len(feature.points) < 3:
                continue

            for point in feature.points:
                cv2.circle(dispimg, point.array.astype(int), radius=1, color=(0, 255, 0), thickness=-1)

            lastpt = feature.get_last_point()
            if lastpt.camid != i:
                continue
            cv2.circle(dispimg, lastpt.array.astype(int), radius=3, color=(0, 0, 255), thickness=2)
        

        cv2.imshow("Initialized Features", dispimg)
        cv2.waitKey(0)
