import numpy as np
from numpy.typing import NDArray
from camera import FeatureTrack, FeatureTracks, Point
import cv2

import rerun as rr

class TrackingSim(FeatureTracks):
    def __init__(self):
        super().__init__()

        self.landmarks3D = self.getlandmarks3D()

    def getlandmarks3D(self) -> list[NDArray[np.float64]]:
        landmarks3D = []
        xs = np.linspace(-2.0, 2.0, 5)
        for i in range(5):
            x = xs[i]
            y = 0.0
            z = 2.0
            landmarks3D.append(np.array([x, y, z], np.float64))

        ys = np.linspace(-2.0, 2.0, 5)
        for i in range(5):
            x = 0.0
            y = ys[i]
            z = 2.0
            landmarks3D.append(np.array([x, y, z], np.float64))

        zs = np.linspace(1.0, 3.0, 5)
        for i in range(5):
            x = 0.0
            y = 0.0
            z = zs[i]
            landmarks3D.append(np.array([x, y, z], np.float64))

        return landmarks3D

    def track(self, features: list[tuple[int, Point]]):
        matched_feats = []

        for feature in features:
            for tfeature in self.tracked_features:
                if tfeature.featid == feature[0]:
                    tfeature.add_point(feature[1])
                    matched_feats.append(feature[0])
                    continue

        #self._logger.info(f"Tracking {len(matched_feats)} features in the current frame.")
        for feature in features:
            if feature[0] not in matched_feats:
                self.tracked_features.append(FeatureTrack(feature[0], feature[1]))

        #self._logger.info(f"Added {len(features) - len(matched_feats)} new features to the tracking list.")
        # img = np.zeros((480, 640, 3), np.uint8)
        # for feature in self.tracked_features:
        #     for point in feature.points:
        #         x, y = int(point.array[0]), int(point.array[1])
        #         cv2.circle(img, (x, y), radius=1, color=(0, 255, 0), thickness=-1)
        # cv2.imshow("Tracked Features", img)
        # cv2.waitKey(0)
            

        
        

if __name__ == "__main__":
    tracking_model = TrackingSim()

    rr.init("tracking_model", spawn=True)
    rr.log("tracking_model/landmarks3D", rr.Points3D(tracking_model.landmarks3D, colors=[255, 0, 0]), static=True)