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


    def _clip_poly_near(self, poly_C: np.ndarray, z_near: float) -> np.ndarray:
        """Clips a 3D convex polygon against the camera near plane z >= z_near."""
        if np.all(poly_C[:, 2] >= z_near):
            return poly_C
        if np.all(poly_C[:, 2] < z_near):
            return np.empty((0, 3), dtype=np.float64)

        out = []
        n = len(poly_C)
        for i in range(n):
            p0 = poly_C[i]
            p1 = poly_C[(i + 1) % n]
            in0 = p0[2] >= z_near
            in1 = p1[2] >= z_near
            if in0:
                out.append(p0)
            if in0 != in1:
                t = (z_near - p0[2]) / (p1[2] - p0[2])
                out.append(p0 + t * (p1 - p0))
        return np.asarray(out, dtype=np.float64) if len(out) >= 3 else np.empty((0, 3))


    def project2img(self, R_CG, p_C_G, width, height, house_panels, noise_std=1.5, ssaa=2, z_near=0.1):
        """
        Renders a geometrically consistent, occlusion-exact 2D BGR frame using a
        perspective-correct 1/Z buffer, near-plane clipping, and SSAA for stable KLT.
        """
        K = self.K
        W, H = width * ssaa, height * ssaa

        # Pixel-center-aligned intrinsics so INTER_AREA downsampling has zero subpixel bias
        fx = K[0, 0] * ssaa
        fy = K[1, 1] * ssaa
        cx = K[0, 2] * ssaa + 0.5 * (ssaa - 1)
        cy = K[1, 2] * ssaa + 0.5 * (ssaa - 1)

        img_hi = np.full((H, W, 3), (65, 50, 42), dtype=np.uint8)
        inv_zbuf = np.zeros((H, W), dtype=np.float32)  # Stores 1/Z (larger = closer)

        for panel in house_panels:
            quad_C = (panel["quad"] - p_C_G) @ R_CG.T

            # Backface culling (exact for any planar polygon in camera frame {C})
            if np.dot(R_CG @ panel["normal"], quad_C[0]) >= 0.0:
                continue

            poly_C = self._clip_poly_near(quad_C, z_near)
            if len(poly_C) < 3:
                continue

            inv_z = 1.0 / poly_C[:, 2]
            us = fx * poly_C[:, 0] * inv_z + cx
            vs = fy * poly_C[:, 1] * inv_z + cy

            if us.max() < 0 or us.min() >= W or vs.max() < 0 or vs.min() >= H:
                continue

            rgb = panel["color"]
            bgr = np.array([rgb[2], rgb[1], rgb[0]], dtype=np.uint8)

            # Triangulate clipped convex polygon as a fan: (0, k, k+1)
            for k in range(1, len(poly_C) - 1):
                u0, u1, u2 = us[0], us[k], us[k + 1]
                v0, v1, v2 = vs[0], vs[k], vs[k + 1]
                iz0, iz1, iz2 = inv_z[0], inv_z[k], inv_z[k + 1]

                area = (u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0)
                if abs(area) < 1e-6:
                    continue

                xmin = max(0, int(np.floor(min(u0, u1, u2))))
                xmax = min(W - 1, int(np.ceil(max(u0, u1, u2))))
                ymin = max(0, int(np.floor(min(v0, v1, v2))))
                ymax = min(H - 1, int(np.ceil(max(v0, v1, v2))))
                if xmin > xmax or ymin > ymax:
                    continue

                xs = np.arange(xmin, xmax + 1, dtype=np.float64)[None, :]
                ys = np.arange(ymin, ymax + 1, dtype=np.float64)[:, None]

                inv_area = 1.0 / area
                w0 = ((u2 - u1) * (ys - v1) - (v2 - v1) * (xs - u1)) * inv_area
                w1 = ((u0 - u2) * (ys - v2) - (v0 - v2) * (xs - u2)) * inv_area
                w2 = 1.0 - w0 - w1

                # Slight negative epsilon closes 1-px seams between adjacent tiles
                inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
                if not np.any(inside):
                    continue

                # Perspective-correct depth (1/Z is strictly linear in screen space)
                iz_interp = (w0 * iz0 + w1 * iz1 + w2 * iz2).astype(np.float32)

                z_roi = inv_zbuf[ymin : ymax + 1, xmin : xmax + 1]
                closer = inside & (iz_interp > z_roi)
                if np.any(closer):
                    z_roi[closer] = iz_interp[closer]
                    img_hi[ymin : ymax + 1, xmin : xmax + 1][closer] = bgr

        if ssaa > 1:
            img = cv2.resize(img_hi, (width, height), interpolation=cv2.INTER_AREA)
        else:
            img = img_hi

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