import numpy as np
from numpy.typing import NDArray
from camera import FeatureTrack, FeatureTracks, Point, CameraState
from imu.constants import IMU_STATE_DIMS
from camera.constants import CAM_STATE_DIMS, RESIDUAL_NORM_THRESHOLD
import cv2

import rerun as rr

from imu import Position, Quaternion, quat2euler

from .triangulation_sim import TriangulationSim

class TrackingSim(FeatureTracks):
    def __init__(self):
        super().__init__()

        self.landmarks3D = self.getlandmarks3D()
        self.triangulator = TriangulationSim()

    def getlandmarks3D(self) -> list[NDArray[np.float64]]:
        # landmarks3D = [np.array([0.0, 0.0, 2.5], np.float64)]

        landmarks3D = []
        xs = np.linspace(-2.0, 3.0, 15)
        for i in range(15):
            x = xs[i]
            y = 0.0
            z = 1.8
            landmarks3D.append(np.array([x, y, z], np.float64))

        
        xs = np.linspace(-2.0, 3.0, 15)
        for i in range(15):
            x = xs[i]
            y = 1.0
            z = 1.8
            landmarks3D.append(np.array([x, y, z], np.float64))

        ys = np.linspace(-2.0, 2.0, 10)
        for i in range(10):
            x = 0.0
            y = ys[i]
            z = 2.2
            landmarks3D.append(np.array([x, y, z], np.float64))

        
        ys = np.linspace(-2.0, 2.0, 10)
        for i in range(10):
            x = 1.0
            y = ys[i]
            z = 2.2
            landmarks3D.append(np.array([x, y, z], np.float64))

        zs = np.linspace(1.0, 2.5, 10)
        for i in range(10):
            x = 1.0
            y = 0.0
            z = zs[i]
            landmarks3D.append(np.array([x, y, z], np.float64))

        
        zs = np.linspace(1.0, 2.5, 10)
        for i in range(10):
            x = 0.0
            y = 1.0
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

        self._logger.info(f"Tracking {len(matched_feats)} features in the current frame.")
        for feature in features:
            if feature[0] not in matched_feats:
                self.tracked_features.append(FeatureTrack(feature[0], feature[1]))

        self._logger.info(f"Added {len(features) - len(matched_feats)} new features to the tracking list.")
        # img = np.zeros((480, 640, 3), np.uint8)
        # for feature in self.tracked_features:
        #     for point in feature.points:
        #         x, y = int(point.array[0]), int(point.array[1])
        #         cv2.circle(img, (x, y), radius=1, color=(0, 255, 0), thickness=-1)

        #     x, y = feature.get_last_point().array.astype(int)
        #     cv2.circle(img, (x, y), radius=3, color=(0, 0, 255), thickness=-1)
        # cv2.imshow("Tracked Features", img)
        # cv2.waitKey(0)

    def residualize(self, features: list[FeatureTrack], camstates: list[CameraState]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        # Triangulate all complete features and return the residuals and Jacobians for the update step
        # r0 = np.empty(1,)
        # H0 = np.empty((1, IMU_STATE_DIMS + CAM_STATE_DIMS * len(camstates)))
        r0 = []
        H0 = []

        # self._logger.info(f"Number of features to residualize: {len(features)}")
        write = False
        for feature in features:
            self._logger.info(f"\nProcessing feature track: {feature.featid}")

            # Make sure the feature has enough points for triangulation
            if not feature.minpoints():
                self._logger.warning(f"Feature track {feature.featid} does not have enough points for triangulation. Required: {feature.minpoints()}, Found: {feature.numpoints}.")
                continue

            # Camera baseline gate
            if not feature.camera_baseline(camstates):
                # self._logger.warning(f"Feature track {feature.featid} does not have sufficient camera baseline for triangulation.")
                continue

            # Rotation-compensated parallax gate
            if not self.triangulator.parallax_gate(feature, camstates):
                self._logger.warning(f"Feature track {feature.featid} does not have sufficient parallax for triangulation.")
                continue

            # Add small perturbations to the camera states and the triangulated 3D point to simulate real-world conditions

            self._logger.info(f"\n Processing feature track (After Gates): {feature.featid}")
            self._logger.info(f"Avaiable camera states: {[camstate.id for camstate in camstates]}")
            self._logger.info(f"Avaiable feature points: {[point.camid for point in feature.points]}")
            self._logger.info(f"Some feature points: {[feature.get_point(i).array for i in range(min(3, feature.numpoints))]}")

            """
            errorstates = []
            import numpy.random as random
            random.seed(42)
            for i, camstate in enumerate(camstates):

                errpos = np.array([0.0, 0.0, 0.0], np.float64)
                # errpos = random.uniform(-0.01, 0.01, size=(3,))
                camstates[i].position = Position(camstate.position.array + errpos.copy())

                if i == 1:
                    dtheta = np.array([0.2, 0.0, 0.0], np.float64)
                else:
                    dtheta = np.array([0.0, 0.0, 0.0], np.float64)
                # dtheta = random.uniform(-0.001, 0.001, size=(3,))
                deltaquat = Quaternion(0.5 * np.array([dtheta[0], dtheta[1], dtheta[2], 2.0]).copy())
                camstates[i].quaternion = deltaquat * camstate.quaternion
                camstates[i].quaternion.normalize()
                # orientation = quat2euler(camstates[i].quaternion).array*180/np.pi
                # self._logger.info(f"Perturbed camera state: pos: {camstates[i].position.array}")

                errorstates.append(-dtheta)
                errorstates.append(-errpos)
            """

            G_posf = self.landmarks3D[feature.featid]

            r0_, H0_ = self.triangulator.triangulate(camstates, feature, G_posf)


            if r0_.shape[0] == 0 or H0_.shape[0] == 0:
                continue

            """
            self._logger.info(f"Shapes: r0_: {r0_.shape}, H0_: {H0_.shape}")
            deltax = np.linalg.pinv(H0_) @ r0_
            # c0_deltapos = deltax[IMU_STATE_DIMS + 3:IMU_STATE_DIMS + 6]
            # c1_deltapos = deltax[IMU_STATE_DIMS + 9:IMU_STATE_DIMS + 12]
            # c2_deltapos = deltax[IMU_STATE_DIMS + 15:IMU_STATE_DIMS + 18]
            c0_deltapos = deltax[IMU_STATE_DIMS + 0:IMU_STATE_DIMS + 3]
            c1_deltapos = deltax[IMU_STATE_DIMS + 6:IMU_STATE_DIMS + 9]
            c2_deltapos = deltax[IMU_STATE_DIMS + 12:IMU_STATE_DIMS + 15]
            self._logger.info(f"Correction in Camera 0 quat: {c0_deltapos[0]:.03f}, {c0_deltapos[1]:.03f}, {c0_deltapos[2]:.03f}")
            self._logger.info(f"Correction in Camera 1 quat: {c1_deltapos[0]:.03f}, {c1_deltapos[1]:.03f}, {c1_deltapos[2]:.03f}")
            self._logger.info(f"Correction in Camera 2 quat: {c2_deltapos[0]:.03f}, {c2_deltapos[1]:.03f}, {c2_deltapos[2]:.03f}")
            # errorstates = np.array(errorstates).reshape(-1)
            errorstates = np.concatenate((np.zeros(15,), np.array(errorstates).reshape(-1)))

            self._logger.info(f"All Delta X: {[f'{x:.03f}' for x in deltax]}")
            self._logger.info(f"Shapes: r0_: {r0_.shape}, H0_: {H0_.shape}, errorstates: {len(errorstates)}")

            r0_true = H0_ @ errorstates

            self._logger.info(f"Residual calculated: {[f'{x:.03f}' for x in r0_]}")
            self._logger.info(f"Residual true: {[f'{x:.03f}' for x in r0_true]}")
            self._logger.info(f"Residual difference: {[f'{x:.03f}' for x in (r0_ - r0_true)]}")
            # exit()
            # if np.max(np.abs(r0_ - r0_true)) > 1e-6:
            #     self._logger.warning(f"Residuals do not match expected values for feature track {feature.featid}. Max difference: {np.max(np.abs(r0_ - r0_true))}")
            # else:
            #     self._logger.info(f"Residuals match expected values for feature track {feature.featid}. Max difference: {np.max(np.abs(r0_ - r0_true))}")
            """

            if (r0_.shape[0] > 0) and (H0_.shape[0] > 0):
                r0.append(r0_)
                H0.append(H0_)

            # if np.linalg.norm(r0_) > RESIDUAL_NORM_THRESHOLD:
                # self._logger.warning(f"Feature track {feature.featid} has large residual norm: {np.linalg.norm(r0_)}. Discarding feature.")
                # continue

        if not r0 or not H0:
            # self._logger.warning("No valid residuals or Jacobians computed. Returning empty arrays.")
            return np.array([]), np.array([])
        
        r0 = np.concatenate(r0).reshape(-1)
        H0 = np.concatenate(H0).reshape(-1, IMU_STATE_DIMS + CAM_STATE_DIMS * len(camstates))

        # if r0.shape[0] > 0 and np.max(np.abs(r0)) < 1e-6:
        #     self._logger.info(f"Residuals are small, max residual: {np.max(np.abs(r0))}.")
        # else:
        #     self._logger.warning(f"Residuals are large, max residual: {np.max(np.abs(r0))}.")

        # if H0.shape[0] > 0 and np.max(np.abs(H0)) < 1e-6:
        #     self._logger.info(f"Jacobians are small, max Jacobian: {np.max(np.abs(H0))}.")
        # else:
        #     self._logger.warning(f"Jacobians are large, max Jacobian: {np.max(np.abs(H0))}.")

        # if write:
        #     cv2.imwrite(f"images/{self._imgidx:04d}.png", self.disp_img)
        #     self._imgidx += 1

        self.remove_features(features)
        
        return H0, r0
        
            

        
        

if __name__ == "__main__":
    tracking_model = TrackingSim()

    rr.init("tracking_model", spawn=True)
    rr.log("tracking_model/landmarks3D", rr.Points3D(tracking_model.landmarks3D, colors=[255, 0, 0]), static=True)