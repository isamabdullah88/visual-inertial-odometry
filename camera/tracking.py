import cv2
import numpy as np
from numpy.typing import NDArray
import logging

from .feature_track import FeatureTrack
from .point import Point

class Tracker:
    def __init__(self):

        self._logger = logging.getLogger(name=__class__.__name__)


    def initialize(self, img, features: list[FeatureTrack], mindist: int = 10, maxfeat_percell=20, border: int=10) -> NDArray[np.float32]:
        height, width = img.shape[:2]
        rows = 3
        rowsize = height // rows
        cols = 3
        colsize = width // cols

        featcell_count = np.zeros((rows+1, cols+1), dtype=int)

        mask = np.zeros_like(img)
        mask[border:-border, border:-border] = 255

        for feature in features:
            point = feature.get_last_point()

            x, y = int(point.array[0]), int(point.array[1])
            cv2.circle(mask, (x, y), radius=mindist, color=(0, 0, 0), thickness=-1)

            row = y // rowsize
            col = x // colsize

            featcell_count[row, col] += 1
        self._logger.info(f"Feature cell counts:\n{featcell_count}")

        prefeatures = []
        for row in range(0, height, rowsize):
            for col in range(0, width, colsize):
                # self._logger.info(f"rowidx: {row//rowsize}, colidx: {col//colsize}")
                maxcorners = maxfeat_percell - featcell_count[row//rowsize, col//colsize]

                if maxcorners <= 0:
                    continue

                maskpatch = mask[row:row+rowsize, col:col+colsize]
                imgpatch = img[row:row+rowsize, col:col+colsize]
                corners = cv2.goodFeaturesToTrack(imgpatch, maxcorners, 0.01, mindist, mask=maskpatch, useHarrisDetector=False)

                if (corners is not None) and corners.shape[0] > 0:
                    corners[:, 0, 1] += row
                    corners[:, 0, 0] += col
                    # self._logger.info(f"corners shape: {corners.shape}")
                    prefeatures.append(corners)

        features = np.concatenate(prefeatures)
        features_refined = features.copy()

        criteria = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 30, 0.01)
        cv2.cornerSubPix(img, features_refined, (5, 5), (-1, -1), criteria)

        shift = np.linalg.norm(features_refined[:, 0, :] - features[:, 0, :], axis=1)
        valid = shift < 2.0
        return features, features_refined[valid, 0, :]


    def track(self, imgprev: NDArray[np.uint8], imgcurr: NDArray[np.uint8], features: list[FeatureTrack], winsize=(21, 21),
              maxlevel=3, border=10, fbthresh=0.5, maxerr=12.0) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:

        height, width = imgcurr.shape[:2]

        p0 = np.array([feature.get_last_point().array for feature in features], dtype=np.float32).reshape(-1, 1, 2)
        
        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.01)

        p1, stfwd, errfwd = cv2.calcOpticalFlowPyrLK(imgprev, imgcurr, p0, None, winSize=winsize, maxLevel=maxlevel,
                                                     criteria=criteria)

        p0back, stback, errback = cv2.calcOpticalFlowPyrLK(imgcurr, imgprev, p1, None, winSize=winsize, maxLevel=maxlevel,
                                                           criteria=criteria)

        ptscurr = p1.reshape(-1, 2)
        fb_err = np.linalg.norm(p0.reshape(-1, 2) - p0back.reshape(-1, 2), axis=1)

        inbounds = (
            (ptscurr[:, 0] >= border) & (ptscurr[:, 0] < width-border)
             & (ptscurr[:, 1] >= border) & (ptscurr[:, 1] < height-border)
        )

        valid = (
            (stfwd.ravel() == 1) & (stback.ravel() == 1)
            & inbounds & (fb_err < fbthresh) & (errfwd.ravel() <= maxerr)
        )

        return ptscurr, valid




if __name__ == '__main__':
    import os
    import pandas as pd
    from core import setup_logging

    setup_logging()
    logger = logging.getLogger()

    camdir = "../Datasets/machine_hall/MH_01_easy/mav0/cam0"
    csvpath = os.path.join(camdir, "data.csv")

    metainfo = pd.read_csv(csvpath)
    logger.info(f"Total images: {len(metainfo)}")

    imglist = metainfo.iloc[:, 1]

    tracker = Tracker()
    feature_tracks = []


    NUM_SAMPLES = 10
    for i in range(1, NUM_SAMPLES):
        imgprevpath = f"{camdir}/data/{imglist[i-1]}"
        imgpath = f"{camdir}/data/{imglist[i]}"

        imgprev = cv2.imread(imgprevpath, cv2.IMREAD_GRAYSCALE)
        imgcurr = cv2.imread(imgpath, cv2.IMREAD_GRAYSCALE)

        if feature_tracks:
            features, valid = tracker.track(imgprev.copy(), imgcurr.copy(), feature_tracks)

            for j in range(features.shape[0]):
                if valid[j]:
                    feature_tracks[j].add_point(Point(i, features[j, :].reshape(2)))
                else:
                    feature_tracks[j].deactivate()

        features, featuressub = tracker.initialize(imgcurr, feature_tracks, mindist=20, maxfeat_percell=50)

        for j in range(featuressub.shape[0]):
            feature_tracks.append(FeatureTrack(j, Point(i, featuressub[j, :].reshape(2))))

        logger.info(f"Features initialized: {featuressub.shape}")

        dispimg = cv2.cvtColor(imgcurr.copy(), cv2.COLOR_GRAY2BGR)

        for feature in feature_tracks:
            for point in feature.points:
                cv2.circle(dispimg, point.array.astype(int), radius=1, color=(0, 255, 0), thickness=-1)
            lastpt = feature.get_last_point()
            cv2.circle(dispimg, lastpt.array.astype(int), radius=3, color=(0, 0, 255), thickness=-1)
        

        cv2.imshow("Initialized Features", dispimg)
        cv2.waitKey(0)
