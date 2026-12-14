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
        xrange = 4
        yrange = 4
        zrange = 2
        numsamples = 10

        # radius = 2.5
        # xs = np.linspace(-xrange, xrange, numsamples)
        # ys = np.linspace(-yrange, yrange, int(numsamples))
        # zs = np.linspace(-zrange, zrange*2, int(numsamples))

        # for x in xs:
        #     for y in ys:
        #         for z in zs:
        #             if x**2 + y**2 <= radius**2:
        #                 landmarks3D.append(np.array([x, y, z], np.float64))
        
        n_points=500
        r_min=2.0
        r_max=3.5          # Set r_min == r_max for a thin surface
        z_min=-1.0
        z_max=4.0
        center=(0.0, 0.0)
        seed=42

        rng = np.random.default_rng(seed)
        theta = rng.uniform(0.0, 2.0 * np.pi, n_points)
        z = rng.uniform(z_min, z_max, n_points)

        # sqrt(uniform) keeps area density uniform if r_max > r_min
        r = np.sqrt(rng.uniform(r_min**2, r_max**2, n_points))

        x = center[0] + r * np.cos(theta)
        y = center[1] + r * np.sin(theta)

        for i in range(n_points):
            landmarks3D.append(np.array([x[i], y[i], z[i]], np.float64))

        return landmarks3D

    def track(self, features: list[tuple[int, Point]]):
        matched_feats = []

        for tfeature in self.tracked_features:
            paired = False
            for feature in features:
            # for tfeature in self.tracked_features:
                if tfeature.featid == feature[0]:
                    tfeature.add_point(feature[1])
                    matched_feats.append(feature[0])
                    paired = True
                    continue

            if not paired:
                tfeature.deactivate()

        

        # self._logger.info(f"Tracking {matched_feats} features in the current frame.")
        for feature in features:
            if feature[0] not in matched_feats:
                self.tracked_features.append(FeatureTrack(feature[0], feature[1]))

        self._logger.info(f"Added {len(features) - len(matched_feats)} new features to the tracking list.")
        # img = np.zeros((480, 640, 3), np.uint8)
        # for feature in self.tracked_features:
        #     for i, point in enumerate(feature.points):
        #         x, y = int(point.array[0]), int(point.array[1])
        #         cv2.circle(img, (x, y), radius=1, color=(0, 255, 0), thickness=-1)

        #     x, y = feature.get_last_point().array.astype(int)
        #     cv2.circle(img, (x, y), radius=4, color=(0, 0, 255), thickness=-1)
        # cv2.imshow("Tracked Features", img)
        # cv2.waitKey(0)

    def residualize(self, features: list[FeatureTrack], camstates: list[CameraState], P: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        # Triangulate all complete features and return the residuals and Jacobians for the update step
        # r0 = np.empty(1,)
        # H0 = np.empty((1, IMU_STATE_DIMS + CAM_STATE_DIMS * len(camstates)))
        r0 = []
        H0 = []


        """
        # Perturbation test
        errorstates = []
        import numpy.random as random
        random.seed(42)
        for i, camstate in enumerate(camstates):

            # if i == 0:
            #     errpos = np.array([0.2, 0.0, 0.0], np.float64)
            # else:
            errpos = np.array([0.0, 0.0, 0.0], np.float64)
            # errpos = random.uniform(-0.01, 0.01, size=(3,))
            camstates[i].position = Position(camstate.position.array + errpos.copy())

            if i == 1:
                dtheta = np.array([0.0, 0.0, 0.0], np.float64)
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
        
        errorstates = np.concatenate((np.zeros(15,), np.array(errorstates).reshape(-1)))
        """

        # self._logger.info(f"Number of features to residualize: {len(features)}")
        # TODO: Fix the feature manager to correctly couple features and camera states.
        # TODO: Fix for case when a feature track is marginilized but the points are not reliable for triangulation. In 
        # that case, remove the feature.

        for feature in features:
            
            self._logger.info(f"\nProcessing feature track: {feature.featid}")
            self._logger.info(f"Available camera states: {[camstate.id for camstate in camstates]}")
            self._logger.info(f"Available feature points: {[point.camid for point in feature.points]}")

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

            

            G_posf = self.landmarks3D[feature.featid]

            r0_, H0_ = self.triangulator.triangulate(camstates, feature, G_posf)


            if r0_.shape[0] == 0 or H0_.shape[0] == 0:
                # exit()
                continue


            """
            self._logger.info(f"Shapes: r0_: {r0_.shape}, H0_: {H0_.shape}")
            deltax = np.linalg.pinv(H0_) @ r0_
            # c0_deltapos = deltax[IMU_STATE_DIMS + 3:IMU_STATE_DIMS + 6]
            # c1_deltapos = deltax[IMU_STATE_DIMS + 9:IMU_STATE_DIMS + 12]
            # c2_deltapos = deltax[IMU_STATE_DIMS + 15:IMU_STATE_DIMS + 18]
            # c3_deltapos = deltax[IMU_STATE_DIMS + 21:IMU_STATE_DIMS + 24]
            # c4_deltapos = deltax[IMU_STATE_DIMS + 27:IMU_STATE_DIMS + 30]
            c0_deltapos = deltax[IMU_STATE_DIMS + 0:IMU_STATE_DIMS + 3]
            c1_deltapos = deltax[IMU_STATE_DIMS + 6:IMU_STATE_DIMS + 9]
            c2_deltapos = deltax[IMU_STATE_DIMS + 12:IMU_STATE_DIMS + 15]
            self._logger.info(f"Correction in Camera 0 quat: {c0_deltapos[0]:.03f}, {c0_deltapos[1]:.03f}, {c0_deltapos[2]:.03f}")
            self._logger.info(f"Correction in Camera 1 quat: {c1_deltapos[0]:.03f}, {c1_deltapos[1]:.03f}, {c1_deltapos[2]:.03f}")
            self._logger.info(f"Correction in Camera 2 quat: {c2_deltapos[0]:.03f}, {c2_deltapos[1]:.03f}, {c2_deltapos[2]:.03f}")
            # self._logger.info(f"Correction in Camera 3 pos: {c3_deltapos[0]:.03f}, {c3_deltapos[1]:.03f}, {c3_deltapos[2]:.03f}")
            # self._logger.info(f"Correction in Camera 4 pos: {c4_deltapos[0]:.03f}, {c4_deltapos[1]:.03f}, {c4_deltapos[2]:.03f}")
            # errorstates = np.array(errorstates).reshape(-1)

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
            
            if not feature.mahalanobis_gate(r0_, H0_, P, confidence=0.95):
                self._logger.warning(f"Feature track {feature.featid} failed Mahalanobis gating. Discarding feature.")
                continue

            if (r0_.shape[0] > 0) and (H0_.shape[0] > 0):
                r0.append(r0_)
                H0.append(H0_)

            # if np.linalg.norm(r0_) > RESIDUAL_NORM_THRESHOLD:
                # self._logger.warning(f"Feature track {feature.featid} has large residual norm: {np.linalg.norm(r0_)}. Discarding feature.")
                # continue


        if r0 and H0:
            r0 = np.concatenate(r0).reshape(-1)
            H0 = np.concatenate(H0).reshape(-1, IMU_STATE_DIMS + CAM_STATE_DIMS * len(camstates))
        else:
            r0 = np.array([], np.float64)
            H0 = np.array([], np.float64)
        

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