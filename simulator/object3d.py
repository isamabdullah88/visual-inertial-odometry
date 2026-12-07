import numpy as np
import cv2
import rerun as rr


def make_solid_3d_house(center=np.array([0.0, 0.0, 0.0]), scale=1.0):
    """
    Builds a solid 3D house mesh with outward-facing planar quads, surface trim,
    and trackable corner grids for Rerun (rr.Mesh3D) and 2D camera rendering.
    """
    vertices = []
    triangles = []
    vertex_colors = []
    vertex_normals = []
    panels = []  # Stores planar faces + attached surface features for 2D occlusion rendering

    def add_quad(p0, p1, p2, p3, color, normal_hint=None, edge_color=None, grid_res=None):
        """
        Adds a planar quad (p0, p1, p2, p3) to the 3D mesh. Automatically enforces
        CCW winding aligned with normal_hint so backface culling and Rerun shading are exact.
        """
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

        # Generate interior trackable corners slightly offset along outward normal (1 mm)
        feat_pts = np.empty((0, 3), dtype=float)
        if grid_res is not None:
            nu, nv = grid_res
            us = np.linspace(0.12, 0.88, nu)
            vs = np.linspace(0.12, 0.88, nv)
            uu, vv = np.meshgrid(us, vs)
            u_vec = pts[1] - pts[0]
            v_vec = pts[3] - pts[0]
            feat_pts = (
                pts[0][None, :]
                + uu.ravel()[:, None] * u_vec[None, :]
                + vv.ravel()[:, None] * v_vec[None, :]
                + 0.002 * n[None, :]
            )

        panels.append({
            "quad": np.array(pts),
            "normal": n,
            "color": np.array(color, dtype=np.uint8),
            "edge_color": np.array(edge_color if edge_color is not None else color * 0.65, dtype=np.uint8),
            "feat_pts": feat_pts,
        })

    # Palette (RGB)
    C_WALL   = np.array([232, 222, 200], dtype=np.uint8)
    C_GABLE  = np.array([220, 208, 184], dtype=np.uint8)
    C_ROOF   = np.array([168, 56,  46],  dtype=np.uint8)
    C_SOFFIT = np.array([95,  88,  82],  dtype=np.uint8)
    C_TRIM   = np.array([45,  55,  68],  dtype=np.uint8)
    C_DOOR   = np.array([38,  105, 132], dtype=np.uint8)
    C_WINDOW = np.array([85,  185, 225], dtype=np.uint8)
    C_CHIM   = np.array([135, 58,  48],  dtype=np.uint8)
    C_STEP   = np.array([155, 160, 165], dtype=np.uint8)
    C_GRASS  = np.array([72,  118, 68],  dtype=np.uint8)

    # --- 1. Ground Yard Pad ---
    add_quad([-4.2, -3.5, 0.0], [4.2, -3.5, 0.0], [4.2, 3.5, 0.0], [-4.2, 3.5, 0.0],
             C_GRASS, normal_hint=[0, 0, 1], edge_color=[55, 92, 52], grid_res=(6, 5))

    # --- 2. Main House Walls (X: [-2.2, 2.2], Y: [-1.6, 1.6], Z: [0.0, 2.4]) ---
    W, D, H = 2.2, 1.6, 2.4
    add_quad([-W, -D, 0], [ W, -D, 0], [ W, -D, H], [-W, -D, H], C_WALL, [0, -1, 0], C_TRIM, grid_res=(7, 4))  # Front (-Y)
    add_quad([ W,  D, 0], [-W,  D, 0], [-W,  D, H], [ W,  D, 0 + H], C_WALL, [0, 1, 0], C_TRIM, grid_res=(7, 4))  # Back (+Y)
    add_quad([ W, -D, 0], [ W,  D, 0], [ W,  D, H], [ W, -D, H], C_WALL, [1, 0, 0], C_TRIM, grid_res=(5, 4))  # Right (+X)
    add_quad([-W,  D, 0], [-W, -D, 0], [-W, -D, H], [-W,  D, H], C_WALL, [-1, 0, 0], C_TRIM, grid_res=(5, 4))  # Left (-X)

    # Triangular Gable Ends (degenerate quad p2 == p3 at apex)
    Hr = 3.7
    add_quad([ W, -D, H], [ W,  D, H], [ W, 0, Hr], [ W, 0, Hr], C_GABLE, [1, 0, 0], C_TRIM, grid_res=(4, 2))
    add_quad([-W,  D, H], [-W, -D, H], [-W, 0, Hr], [-W, 0, Hr], C_GABLE, [-1, 0, 0], C_TRIM, grid_res=(4, 2))

    # --- 3. Pitched Roof Slopes with Overhang ---
    Wo, Do, He = 2.45, 1.85, H - 0.08
    # Front slope (-Y) & Back slope (+Y)
    add_quad([-Wo, -Do, He], [ Wo, -Do, He], [ Wo, 0, Hr], [-Wo, 0, Hr], C_ROOF, [0, -1, 1], C_TRIM, grid_res=(8, 4))
    add_quad([ Wo,  Do, He], [-Wo,  Do, He], [-Wo, 0, Hr], [ Wo, 0, Hr], C_ROOF, [0,  1, 1], C_TRIM, grid_res=(8, 4))
    # Roof underside soffits (visible when looking up from low altitude)
    add_quad([ Wo, -Do, He], [-Wo, -Do, He], [-Wo, 0, Hr], [ Wo, 0, Hr], C_SOFFIT, [0,  1, -1], C_TRIM)
    add_quad([-Wo,  Do, He], [ Wo,  Do, He], [ Wo, 0, Hr], [-Wo, 0, Hr], C_SOFFIT, [0, -1, -1], C_TRIM)

    # --- 4. Brick Chimney (4 vertical walls + cap) ---
    cx0, cx1, cy0, cy1, cz0, cz1 = 0.9, 1.38, 0.35, 0.82, 2.75, 4.15
    add_quad([cx0, cy0, cz0], [cx1, cy0, cz0], [cx1, cy0, cz1], [cx0, cy0, cz1], C_CHIM, [0, -1, 0], C_TRIM, grid_res=(2, 3))
    add_quad([cx1, cy1, cz0], [cx0, cy1, cz0], [cx0, cy1, cz1], [cx1, cy1, cz1], C_CHIM, [0,  1, 0], C_TRIM, grid_res=(2, 3))
    add_quad([cx1, cy0, cz0], [cx1, cy1, cz0], [cx1, cy1, cz1], [cx1, cy0, cz1], C_CHIM, [1,  0, 0], C_TRIM, grid_res=(2, 3))
    add_quad([cx0, cy1, cz0], [cx0, cy0, cz0], [cx0, cy0, cz1], [cx0, cy1, cz1], C_CHIM, [-1, 0, 0], C_TRIM, grid_res=(2, 3))
    add_quad([cx0, cy0, cz1], [cx1, cy0, cz1], [cx1, cy1, cz1], [cx0, cy1, cz1], C_TRIM, [0,  0, 1], C_TRIM)

    # --- 5. Front Door & Concrete Steps (offset 2 cm proud of wall to avoid z-fighting) ---
    yd = -D - 0.02
    add_quad([-0.40, yd, 0.28], [0.40, yd, 0.28], [0.40, yd, 1.85], [-0.40, yd, 1.85],
             C_DOOR, [0, -1, 0], C_TRIM, grid_res=(2, 4))

    # Entrance steps (3D box in front of door)
    sx, sy0, sy1, sz = 0.72, -D - 0.42, -D, 0.28
    add_quad([-sx, sy0, 0], [ sx, sy0, 0], [ sx, sy0, sz], [-sx, sy0, sz], C_STEP, [0, -1, 0], C_TRIM)
    add_quad([ sx, sy0, 0], [ sx, sy1, 0], [ sx, sy1, sz], [ sx, sy0, sz], C_STEP, [1,  0, 0], C_TRIM)
    add_quad([-sx, sy1, 0], [-sx, sy0, 0], [-sx, sy0, sz], [-sx, sy1, sz], C_STEP, [-1, 0, 0], C_TRIM)
    add_quad([-sx, sy0, sz], [sx, sy0, sz], [sx, sy1, sz], [-sx, sy1, sz], C_STEP, [0,  0, 1], C_TRIM)

    # --- 6. Mullioned Windows (4 quadrant panes per window for crisp T/X corners) ---
    def add_mullioned_window(p_bl, u_dir, v_dir, w_len, h_len, normal_hint):
        hw, hh = 0.48 * w_len, 0.48 * h_len
        gap_u, gap_v = 0.04 * w_len, 0.04 * h_len
        for iu in (0, 1):
            for iv in (0, 1):
                origin = p_bl + iu * (hw + gap_u) * u_dir + iv * (hh + gap_v) * v_dir
                add_quad(
                    origin,
                    origin + hw * u_dir,
                    origin + hw * u_dir + hh * v_dir,
                    origin + hh * v_dir,
                    C_WINDOW,
                    normal_hint=normal_hint,
                    edge_color=C_TRIM,
                )

    # Front windows (-Y)
    add_mullioned_window(np.array([-1.70, -D - 0.02, 0.78]), np.array([1., 0., 0.]), np.array([0., 0., 1.]), 0.88, 0.98, [0, -1, 0])
    add_mullioned_window(np.array([ 0.82, -D - 0.02, 0.78]), np.array([1., 0., 0.]), np.array([0., 0., 1.]), 0.88, 0.98, [0, -1, 0])
    # Back windows (+Y)
    add_mullioned_window(np.array([-0.52,  D + 0.02, 0.80]), np.array([-1., 0., 0.]), np.array([0., 0., 1.]), 0.95, 0.98, [0, 1, 0])
    add_mullioned_window(np.array([ 1.52,  D + 0.02, 0.80]), np.array([-1., 0., 0.]), np.array([0., 0., 1.]), 0.95, 0.98, [0, 1, 0])
    # Side windows (+X and -X)
    add_mullioned_window(np.array([ W + 0.02, -0.55, 0.85]), np.array([0., 1., 0.]), np.array([0., 0., 1.]), 1.10, 0.98, [1, 0, 0])
    add_mullioned_window(np.array([-W - 0.02,  0.55, 0.85]), np.array([0., -1., 0.]), np.array([0., 0., 1.]), 1.10, 0.98, [-1, 0, 0])

    mesh = {
        "vertices": np.asarray(vertices, dtype=np.float32),
        "triangles": np.asarray(triangles, dtype=np.uint32),
        "vertex_colors": np.asarray(vertex_colors, dtype=np.uint8),
        "vertex_normals": np.asarray(vertex_normals, dtype=np.float32),
        "panels": panels,
    }
    return mesh

def make_calibration_cube(center=np.array([0.0, 0.0, 1.0]), size=2.0, grid_res=9):
    """
    Creates a convex 3D cube of points with exact outward normals.
    Convexity guarantees that backface culling is 100% sufficient for occlusion.
    """
    pts = []
    normals = []
    
    s = size / 2.0
    # Define the 6 faces: (origin, u_vec, v_vec, outward_normal)
    faces = [
        (np.array([-s, -s, -s]), np.array([2*s, 0, 0]), np.array([0, 2*s, 0]), np.array([0, 0, -1])), # Bottom
        (np.array([-s, -s,  s]), np.array([2*s, 0, 0]), np.array([0, 2*s, 0]), np.array([0, 0, 1])),  # Top
        (np.array([-s, -s, -s]), np.array([2*s, 0, 0]), np.array([0, 0, 2*s]), np.array([0, -1, 0])), # Front
        (np.array([-s,  s, -s]), np.array([2*s, 0, 0]), np.array([0, 0, 2*s]), np.array([0, 1, 0])),  # Back
        (np.array([-s, -s, -s]), np.array([0, 2*s, 0]), np.array([0, 0, 2*s]), np.array([-1, 0, 0])), # Left
        (np.array([ s, -s, -s]), np.array([0, 2*s, 0]), np.array([0, 0, 2*s]), np.array([1, 0, 0])),  # Right
    ]
    
    for origin, u_vec, v_vec, normal in faces:
        # Avoid placing points exactly on the sharp edges to prevent aliasing
        us = np.linspace(0.05, 0.95, grid_res)
        vs = np.linspace(0.05, 0.95, grid_res)
        uu, vv = np.meshgrid(us, vs)
        
        grid_pts = origin + uu.ravel()[:, None] * u_vec + vv.ravel()[:, None] * v_vec
        pts.append(grid_pts)
        normals.append(np.tile(normal, (len(grid_pts), 1)))
        
    return {
        "pts_G": np.vstack(pts) + center,
        "normals_G": np.vstack(normals)
    }