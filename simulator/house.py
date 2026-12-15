import numpy as np


def solid_house(center=np.array([0.0, 0.0, 0.0]), scale=1.0):
    """
    Builds a clean, convex-ish 3D house mesh with high-contrast tiled facades
    for reliable VIO feature tracking (KLT / Shi-Tomasi / FAST) and triangulation.
    Eliminates z-fighting offsets, overhangs, and self-occluding clutter.
    """
    center = np.asarray(center, dtype=float)
    vertices = []
    triangles = []
    vertex_colors = []
    vertex_normals = []
    panels = []

    def add_quad(p0, p1, p2, p3, color, normal_hint=None, edge_color=None, feat_pts=None):
        pts = [np.asarray(p, float) * scale + center for p in (p0, p1, p2, p3)]
        n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            return
        n /= norm

        if normal_hint is not None and np.dot(n, normal_hint) < 0:
            pts = [pts[0], pts[3], pts[2], pts[1]]
            n = -n

        base_idx = len(vertices)
        vertices.extend(pts)
        vertex_colors.extend([color] * 4)
        vertex_normals.extend([n] * 4)
        triangles.append([base_idx, base_idx + 1, base_idx + 2])
        # Skip second triangle if degenerate (triangular gable)
        if np.linalg.norm(pts[2] - pts[3]) > 1e-9:
            triangles.append([base_idx, base_idx + 2, base_idx + 3])

        if feat_pts is None:
            feat_pts = np.empty((0, 3), dtype=float)

        panels.append({
            "quad": np.array(pts),
            "normal": n,
            "color": np.array(color, dtype=np.uint8),
            "edge_color": np.array(edge_color if edge_color is not None else color * 0.7, dtype=np.uint8),
            "feat_pts": feat_pts,
        })

    def add_tiled_face(p0, p1, p2, p3, color_a, color_b, nu, nv, normal_hint, edge_color):
        """
        Subdivides a planar face into an (nu x nv) high-contrast checkerboard of
        non-overlapping sub-quads. Every interior tile intersection is an exact
        3D X-corner with zero z-fighting and zero self-occlusion.
        """
        p0, p1, p2, p3 = [np.asarray(p, float) for p in (p0, p1, p2, p3)]
        u_vec = p1 - p0
        v_vec = p3 - p0

        n = np.cross(u_vec, v_vec)
        n /= np.linalg.norm(n)
        if np.dot(n, normal_hint) < 0:
            n = -n

        for iu in range(nu):
            u0, u1 = iu / nu, (iu + 1) / nu
            for iv in range(nv):
                v0, v1 = iv / nv, (iv + 1) / nv
                q0 = p0 + u0 * u_vec + v0 * v_vec
                q1 = p0 + u1 * u_vec + v0 * v_vec
                q2 = p0 + u1 * u_vec + v1 * v_vec
                q3 = p0 + u0 * u_vec + v1 * v_vec

                color = color_a if (iu + iv) % 2 == 0 else color_b

                # Attach each unique interior X-corner exactly once (at tile's q0)
                if iu > 0 and iv > 0:
                    corner_3d = (q0 * scale + center + 0.002 * n)[None, :]
                else:
                    corner_3d = np.empty((0, 3), dtype=float)

                add_quad(q0, q1, q2, q3, color, normal_hint=normal_hint,
                         edge_color=edge_color, feat_pts=corner_3d)

    # High-contrast, distinct per-surface palette (RGB)
    C_WALL_A   = np.array([235, 228, 210], dtype=np.uint8)
    C_WALL_B   = np.array([62,  76,  92],  dtype=np.uint8)
    C_ROOF_A   = np.array([185, 62,  52],  dtype=np.uint8)
    C_ROOF_B   = np.array([48,  34,  34],  dtype=np.uint8)
    C_GROUND_A = np.array([92,  138, 82],  dtype=np.uint8)
    C_GROUND_B = np.array([42,  64,  40],  dtype=np.uint8)
    C_GABLE    = np.array([205, 195, 175], dtype=np.uint8)
    C_EDGE     = np.array([30,  35,  42],  dtype=np.uint8)

    # --- 1. Ground Pad (6x5 tiles -> 20 interior X-corners) ---
    add_tiled_face(
        [-4.0, -3.2, 0.0], [4.0, -3.2, 0.0], [4.0, 3.2, 0.0], [-4.0, 3.2, 0.0],
        C_GROUND_A, C_GROUND_B, nu=6, nv=5, normal_hint=[0, 0, 1], edge_color=C_EDGE,
    )

    # --- 2. Four Main Walls (X: [-2.2, 2.2], Y: [-1.6, 1.6], Z: [0.0, 2.4]) ---
    W, D, H = 2.2, 1.6, 2.4
    # Front (-Y) & Back (+Y): 6x4 tiles -> 15 interior X-corners each
    add_tiled_face([-W, -D, 0], [ W, -D, 0], [ W, -D, H], [-W, -D, H],
                   C_WALL_A, C_WALL_B, nu=6, nv=4, normal_hint=[0, -1, 0], edge_color=C_EDGE)
    add_tiled_face([ W,  D, 0], [-W,  D, 0], [-W,  D, H], [ W,  D, H],
                   C_WALL_A, C_WALL_B, nu=6, nv=4, normal_hint=[0,  1, 0], edge_color=C_EDGE)
    # Right (+X) & Left (-X): 4x4 tiles -> 9 interior X-corners each
    add_tiled_face([ W, -D, 0], [ W,  D, 0], [ W,  D, H], [ W, -D, H],
                   C_WALL_A, C_WALL_B, nu=4, nv=4, normal_hint=[1,  0, 0], edge_color=C_EDGE)
    add_tiled_face([-W,  D, 0], [-W, -D, 0], [-W, -D, H], [-W,  D, H],
                   C_WALL_A, C_WALL_B, nu=4, nv=4, normal_hint=[-1, 0, 0], edge_color=C_EDGE)

    # --- 3. Flush Pitched Roof (no overhang / soffit occlusions) ---
    Hr = 3.6
    # Front (-Y) & Back (+Y) slopes: 6x3 tiles -> 10 interior X-corners each
    add_tiled_face([-W, -D, H], [ W, -D, H], [ W, 0.0, Hr], [-W, 0.0, Hr],
                   C_ROOF_A, C_ROOF_B, nu=6, nv=3, normal_hint=[0, -1, 1], edge_color=C_EDGE)
    add_tiled_face([ W,  D, H], [-W,  D, H], [-W, 0.0, Hr], [ W, 0.0, Hr],
                   C_ROOF_A, C_ROOF_B, nu=6, nv=3, normal_hint=[0,  1, 1], edge_color=C_EDGE)

    # Clean triangular gable ends
    add_quad([ W, -D, H], [ W,  D, H], [ W, 0.0, Hr], [ W, 0.0, Hr], C_GABLE, [ 1, 0, 0], C_EDGE)
    add_quad([-W,  D, H], [-W, -D, H], [-W, 0.0, Hr], [-W, 0.0, Hr], C_GABLE, [-1, 0, 0], C_EDGE)

    return {
        "vertices": np.asarray(vertices, dtype=np.float32),
        "triangles": np.asarray(triangles, dtype=np.uint32),
        "vertex_colors": np.asarray(vertex_colors, dtype=np.uint8),
        "vertex_normals": np.asarray(vertex_normals, dtype=np.float32),
        "panels": panels,
    }