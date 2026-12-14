import logging

import cv2
import numpy as np
from numpy.typing import NDArray
import math

from camera import Point

class CameraModel:
    def __init__(self, fu: float = 500.0, fv: float = 500.0, cu: float = 320.0, cv: float = 240.0):
        self.fu = fu
        self.fv = fv
        self.cu = cu
        self.cv = cv
        self.width = math.floor(cu * 2)
        self.height = math.floor(cv * 2)
        self.K = np.array([[fu, 0, cu], [0, fv, cv], [0, 0, 1]])

        self.id = 0

        self._logger = logging.getLogger(name=__class__.__name__)

    def project2img(self, G_posfs: list[NDArray[np.float64]], G_pos_C: NDArray[np.float64], C_G_R: NDArray[np.float64],
                    pixnoise: float = 0.0) -> tuple[NDArray[np.uint8], list[tuple[int, Point]]]:

        features = []
        img = np.zeros((self.height, self.width, 3), np.uint8)

        for i, G_posf in enumerate(G_posfs):
            C_posf = C_G_R @ (G_posf - G_pos_C)

            X, Y, Z = C_posf[0], C_posf[1], C_posf[2]

            if Z <= 0.02 or Z > 5.0:
                continue

            u = self.fu * X/Z + self.cu
            v = self.fv * Y/Z + self.cv

            if (0 < u < self.width) and (0 < v < self.height):
                features.append((i, Point(self.id, np.array([u, v], np.float64))))
                cv2.circle(img, (math.floor(u), math.floor(v)), 2, (0, 255, 0), -1)
                # img[v-2:v+2, u-2:u+2] = 255
                # #self._logger.debug(f"Projecting 3D point {G_posf} to pixel coordinates (u={u}, v={v})")
                # self._logger.warning(f"Projected 3D point {G_posf} to pixel coordinates (u={u}, v={v})")

        self.id += 1
        #self._logger.info(f"Projected {len(features)} features onto the image plane.")
        return img, features


    # def project2img(self, R_CG, p_C_G, width, height, house_panels, noise_std=1.5):
    #     """
    #     Renders a realistic, occlusion-correct 2D BGR frame of the solid 3D house
    #     for direct input into a VIO corner detector and KLT optical flow tracker.
    #     """
    #     K = self.K
    #     # Sky + ground horizon background
    #     img = np.full((height, width, 3), (65, 50, 42), dtype=np.uint8)

    #     visible_items = []
    #     for panel in house_panels:
    #         quad_C = (R_CG @ (panel["quad"] - p_C_G).T).T  # (4, 3)
    #         if np.any(quad_C[:, 2] <= 0.25):
    #             continue

    #         # Backface culling: outward normal must point toward camera origin in {C}
    #         normal_C = R_CG @ panel["normal"]
    #         center_C = quad_C.mean(axis=0)
    #         if np.dot(normal_C, center_C) >= 0.0:
    #             continue

    #         # Simple directional sun shading so adjacent walls have distinct intensity
    #         sun_dir_G = np.array([0.45, -0.55, 0.70])
    #         sun_dir_G /= np.linalg.norm(sun_dir_G)
    #         shade = 0.65 + 0.35 * max(0.0, float(np.dot(panel["normal"], sun_dir_G)))

    #         uv_quad = (K[:2, :2] @ (quad_C[:, :2] / quad_C[:, 2:3]).T).T + K[:2, 2]
    #         # Skip polygons completely outside image bounds
    #         if (uv_quad[:, 0].max() < 0 or uv_quad[:, 0].min() >= width or
    #                 uv_quad[:, 1].max() < 0 or uv_quad[:, 1].min() >= height):
    #             continue

    #         # Slight depth bias so flush doors/windows always draw on top of their parent wall
    #         is_detail = len(panel["feat_pts"]) == 0
    #         depth = float(center_C[2]) - (0.03 if is_detail else 0.0)
    #         visible_items.append((depth, shade, uv_quad, panel))

    #     # Painter's algorithm: draw farthest panels first
    #     visible_items.sort(key=lambda item: -item[0])

    #     for _, shade, uv_quad, panel in visible_items:
    #         poly_pts = np.round(uv_quad).astype(np.int32)
    #         col_rgb = np.clip(panel["color"] * shade, 0, 255).astype(np.uint8)
    #         edge_rgb = np.clip(panel["edge_color"] * shade, 0, 255).astype(np.uint8)

    #         bgr = (int(col_rgb[2]), int(col_rgb[1]), int(col_rgb[0]))
    #         edge_bgr = (int(edge_rgb[2]), int(edge_rgb[1]), int(edge_rgb[0]))

    #         cv2.fillConvexPoly(img, poly_pts, bgr, lineType=cv2.LINE_AA)
    #         cv2.polylines(img, [poly_pts], isClosed=True, color=edge_bgr, thickness=2, lineType=cv2.LINE_AA)

    #         # Draw crisp surface texture markers attached to this front-facing wall
    #         if len(panel["feat_pts"]) > 0:
    #             f_C = (R_CG @ (panel["feat_pts"] - p_C_G).T).T
    #             valid = f_C[:, 2] > 0.25
    #             if np.any(valid):
    #                 uv_f = (K[:2, :2] @ (f_C[valid, :2] / f_C[valid, 2:3]).T).T + K[:2, 2]
    #                 in_fov = (
    #                     (uv_f[:, 0] >= 3) & (uv_f[:, 0] < width - 3)
    #                     & (uv_f[:, 1] >= 3) & (uv_f[:, 1] < height - 3)
    #                 )
    #                 for u, v in np.round(uv_f[in_fov]).astype(int):
    #                     cv2.circle(img, (u, v), 2, edge_bgr, -1, lineType=cv2.LINE_AA)

    #     if noise_std > 0:
    #         rng = np.random.default_rng()
    #         img = np.clip(img.astype(np.float32) + rng.normal(0.0, noise_std, img.shape), 0, 255).astype(np.uint8)

    #     return img

    def px2normalized(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Converts pixel coordinates to normalized image coordinates using the camera intrinsic matrix.
        z: 2D point in pixel coordinates (numpy array of shape (2,))
        Returns the normalized coordinates (numpy array of shape (2,))
        """
        u, v = z
        x_norm = (u - self.cu) / self.fu
        y_norm = (v - self.cv) / self.fv
        return np.array([x_norm, y_norm])