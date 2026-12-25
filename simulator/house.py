import numpy as np


def solid_house(center=np.array([0.0, 0.0, 0.0]), scale=1.0):
    """
    Builds a 4-way symmetric 3D house mesh (square footprint + 4-sided hip roof)
    with uniform high-contrast checkerboard tiling across every wall, roof slope,
    and ground pad for consistent VIO feature tracking from all viewing angles.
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
        Subdivides any planar quad (rectangle or trapezoid) into an (nu x nv)
        high-contrast checkerboard via bilinear interpolation. Every interior
        intersection is an exact, non-overlapping 3D X-corner.
        """
        p0, p1, p2, p3 = [np.asarray(p, float) for p in (p0, p1, p2, p3)]

        def interp(u, v):
            bottom = (1.0 - u) * p0 + u * p1
            top = (1.0 - u) * p3 + u * p2
            return (1.0 - v) * bottom + v * top

        n = np.cross(p1 - p0, p3 - p0)
        n /= np.linalg.norm(n)
        if np.dot(n, normal_hint) < 0:
            n = -n

        for iu in range(nu):
            u0, u1 = iu / nu, (iu + 1) / nu
            for iv in range(nv):
                v0, v1 = iv / nv, (iv + 1) / nv
                q0 = interp(u0, v0)
                q1 = interp(u1, v0)
                q2 = interp(u1, v1)
                q3 = interp(u0, v1)

                color = color_a if (iu + iv) % 2 == 0 else color_b

                if iu > 0 and iv > 0:
                    corner_3d = (q0 * scale + center + 0.002 * n)[None, :]
                else:
                    corner_3d = np.empty((0, 3), dtype=float)

                add_quad(
                    q0, q1, q2, q3, color,
                    normal_hint=normal_hint,
                    edge_color=edge_color,
                    feat_pts=corner_3d,
                )

    # High-contrast, distinct per-surface palette (RGB)
    C_WALL_A   = np.array([235, 228, 210], dtype=np.uint8)
    C_WALL_B   = np.array([62,  76,  92],  dtype=np.uint8)
    C_ROOF_A   = np.array([185, 62,  52],  dtype=np.uint8)
    C_ROOF_B   = np.array([48,  34,  34],  dtype=np.uint8)
    C_GROUND_A = np.array([92,  138, 82],  dtype=np.uint8)
    C_GROUND_B = np.array([42,  64,  40],  dtype=np.uint8)
    C_EDGE     = np.array([30,  35,  42],  dtype=np.uint8)

    # --- 1. Square Ground Pad (6x6 tiles -> 25 interior X-corners) ---
    G = 3.8
    add_tiled_face(
        [-G, -G, 0.0], [G, -G, 0.0], [G, G, 0.0], [-G, G, 0.0],
        C_GROUND_A, C_GROUND_B, nu=6, nv=6, normal_hint=[0, 0, 1], edge_color=C_EDGE,
    )

    # --- 2. Four Identical Walls (X & Y: [-2.0, 2.0], Z: [0.0, 2.4]) ---
    # 6x4 tiles -> 15 interior X-corners on EVERY wall (60 total)
    W, H = 2.0, 2.4
    wall_specs = [
        ([-W, -W, 0], [ W, -W, 0], [ W, -W, H], [-W, -W, H], [ 0, -1, 0]),  # Front (-Y)
        ([ W,  W, 0], [-W,  W, 0], [-W,  W, H], [ W,  W, H], [ 0,  1, 0]),  # Back  (+Y)
        ([ W, -W, 0], [ W,  W, 0], [ W,  W, H], [ W, -W, H], [ 1,  0, 0]),  # Right (+X)
        ([-W,  W, 0], [-W, -W, 0], [-W, -W, H], [-W,  W, H], [-1,  0, 0]),  # Left  (-X)
    ]
    for p0, p1, p2, p3, nh in wall_specs:
        add_tiled_face(p0, p1, p2, p3, C_WALL_A, C_WALL_B, nu=6, nv=4, normal_hint=nh, edge_color=C_EDGE)

    # --- 3. 4-Sided Hip Roof (Truncated Pyramid) ---
    # 5x3 trapezoidal tiles -> 8 interior X-corners on EVERY roof slope (32 total)
    Wt, Hr = 0.65, 3.6
    roof_specs = [
        ([-W, -W, H], [ W, -W, H], [ Wt, -Wt, Hr], [-Wt, -Wt, Hr], [ 0, -1, 1]),  # Front (-Y)
        ([ W,  W, H], [-W,  W, H], [-Wt,  Wt, Hr], [ Wt,  Wt, Hr], [ 0,  1, 1]),  # Back  (+Y)
        ([ W, -W, H], [ W,  W, H], [ Wt,  Wt, Hr], [ Wt, -Wt, Hr], [ 1,  0, 1]),  # Right (+X)
        ([-W,  W, H], [-W, -W, H], [-Wt, -Wt, Hr], [-Wt,  Wt, Hr], [-1,  0, 1]),  # Left  (-X)
    ]
    for p0, p1, p2, p3, nh in roof_specs:
        add_tiled_face(p0, p1, p2, p3, C_ROOF_A, C_ROOF_B, nu=5, nv=3, normal_hint=nh, edge_color=C_EDGE)

    # --- 4. Flat Roof Cap (3x3 tiles -> 4 interior X-corners for overhead views) ---
    add_tiled_face(
        [-Wt, -Wt, Hr], [Wt, -Wt, Hr], [Wt, Wt, Hr], [-Wt, Wt, Hr],
        C_ROOF_A, C_ROOF_B, nu=3, nv=3, normal_hint=[0, 0, 1], edge_color=C_EDGE,
    )

    return {
        "vertices": np.asarray(vertices, dtype=np.float64),
        "triangles": np.asarray(triangles, dtype=np.uint32),
        "vertex_colors": np.asarray(vertex_colors, dtype=np.uint8),
        "vertex_normals": np.asarray(vertex_normals, dtype=np.float64),
        "panels": panels,
    }