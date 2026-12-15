import logging

import cv2
import numpy as np
from numpy.typing import NDArray
import math

from camera import Point

class CameraModel:
    def __init__(self, fu: float = 500.0, fv: float = 500.0, cu: float = 320.0, cv: float = 240.0, width: float = 640, height: float = 480):
        self.fu = fu
        self.fv = fv
        self.cu = cu
        self.cv = cv
        self.width = width
        self.height = height
        self.K = np.array([[fu, 0, cu], [0, fv, cv], [0, 0, 1]])

        self.id = 0

        self._logger = logging.getLogger(name=__class__.__name__)

    # def project2img(self, G_posfs: list[NDArray[np.float64]], G_pos_C: NDArray[np.float64], C_G_R: NDArray[np.float64],
    #                 pixnoise: float = 0.0) -> tuple[NDArray[np.uint8], list[tuple[int, Point]]]:

    #     features = []
    #     img = np.zeros((int(self.height), int(self.width), 3), np.uint8)

    #     for i, G_posf in enumerate(G_posfs):
    #         C_posf = C_G_R @ (G_posf - G_pos_C)

    #         X, Y, Z = C_posf[0], C_posf[1], C_posf[2]

    #         if Z <= 0.02 or Z > 5.0:
    #             continue

    #         u = self.fu * X/Z + self.cu
    #         v = self.fv * Y/Z + self.cv

    #         if (0 < u < self.width) and (0 < v < self.height):
    #             features.append((i, Point(self.id, np.array([u, v], np.float64))))
    #             cv2.circle(img, (math.floor(u), math.floor(v)), 2, (0, 255, 0), -1)
    #             # img[v-2:v+2, u-2:u+2] = 255
    #             # #self._logger.debug(f"Projecting 3D point {G_posf} to pixel coordinates (u={u}, v={v})")
    #             # self._logger.warning(f"Projected 3D point {G_posf} to pixel coordinates (u={u}, v={v})")

    #     self.id += 1
    #     #self._logger.info(f"Projected {len(features)} features onto the image plane.")
    #     return img, features


    def project2img(self, R_CG, p_C_G, width, height, house_panels, noise_std=1.5):
        """
        Renders a clean, subpixel-accurate 2D BGR frame of the tiled 3D house
        optimized for VIO corner detection and KLT optical flow.
        """
        K = self.K
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        img = np.full((height, width, 3), (65, 50, 42), dtype=np.uint8)

        visible = []
        for panel in house_panels:
            quad_C = (panel["quad"] - p_C_G) @ R_CG.T  # (4, 3)
            if np.any(quad_C[:, 2] <= 0.25):
                continue

            # Backface culling (in {C}, camera is at origin so ray = quad_C[0])
            if np.dot(R_CG @ panel["normal"], quad_C[0]) >= 0.0:
                continue

            u = fx * (quad_C[:, 0] / quad_C[:, 2]) + cx
            v = fy * (quad_C[:, 1] / quad_C[:, 2]) + cy
            if u.max() < 0 or u.min() >= width or v.max() < 0 or v.min() >= height:
                continue

            depth = float(quad_C[:, 2].mean())
            visible.append((depth, np.column_stack((u, v)), panel["color"]))

        # Painter's algorithm: draw farthest tiles first
        visible.sort(key=lambda item: -item[0])

        # Render with 1/16-pixel subpixel precision (shift=4) for jitter-free KLT
        shift = 4
        scale_fp = 1 << shift
        for _, uv_quad, rgb in visible:
            poly_pts = np.round(uv_quad * scale_fp).astype(np.int32)
            bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
            cv2.fillConvexPoly(img, poly_pts, bgr, lineType=cv2.LINE_AA, shift=shift)

        if noise_std > 0:
            noise = np.random.default_rng().normal(0.0, noise_std, img.shape)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        return img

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