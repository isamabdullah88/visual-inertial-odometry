import numpy as np
import rerun as rr
import rerun.blueprint as rrb


def _rotmat_to_rpy_deg(R: np.ndarray) -> np.ndarray:
    """Extract intrinsic ZYX (roll, pitch, yaw) in degrees from a (3, 3) rotation matrix."""
    sy = np.clip(-R[2, 0], -1.0, 1.0)
    pitch = np.arcsin(sy)
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return np.rad2deg(np.array([roll, pitch, yaw]))


def init_rerun_layout(app_id: str = "VIO-EuRoC-Dataset", spawn: bool = True) -> None:
    """Initialize Rerun with a dashboard blueprint for 3D VIO, tracking image, and error/±3σ plots."""
    rr.init(app_id, spawn=spawn)
    rr.log("world/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    # Static line styles for Position & Attitude error plots
    pos_axes = ("x", "y", "z")
    rot_axes = ("roll", "pitch", "yaw")

    for ax in pos_axes:
        rr.log(f"errors/pos/{ax}/error", rr.SeriesLines(colors=[65, 105, 225], names=f"{ax.upper()} err (m)", widths=2.0), static=True)
        rr.log(f"errors/pos/{ax}/plus_3sigma", rr.SeriesLines(colors=[140, 175, 240], names="+3σ", widths=1.0), static=True)
        rr.log(f"errors/pos/{ax}/minus_3sigma", rr.SeriesLines(colors=[140, 175, 240], names="-3σ", widths=1.0), static=True)

    for ax in rot_axes:
        rr.log(f"errors/rot/{ax}/error", rr.SeriesLines(colors=[65, 105, 225], names=f"{ax.capitalize()} err (deg)", widths=2.0), static=True)
        rr.log(f"errors/rot/{ax}/plus_3sigma", rr.SeriesLines(colors=[140, 175, 240], names="+3σ", widths=1.0), static=True)
        rr.log(f"errors/rot/{ax}/minus_3sigma", rr.SeriesLines(colors=[140, 175, 240], names="-3σ", widths=1.0), static=True)

    # Dashboard layout:
    # Left (55%): 3D Trajectory (top) + Feature Tracking Image (bottom)
    # Right (45%): Position Errors X/Y/Z (left col) + Attitude Errors R/P/Y (right col)
    blueprint = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial3DView(
                    origin="/world",
                    name="3D Trajectory",
                    contents=["+ /world/**", "- /world/tracking"],
                ),
                rrb.Spatial2DView(
                    origin="/world/tracking",
                    name="Feature Tracking",
                ),
                row_shares=[0.62, 0.38],
            ),
            rrb.Horizontal(
                rrb.Vertical(
                    rrb.TimeSeriesView(origin="/errors/pos/x", name="X Error ±3σ (m)"),
                    rrb.TimeSeriesView(origin="/errors/pos/y", name="Y Error ±3σ (m)"),
                    rrb.TimeSeriesView(origin="/errors/pos/z", name="Z Error ±3σ (m)"),
                ),
                rrb.Vertical(
                    rrb.TimeSeriesView(origin="/errors/rot/roll", name="Roll Error ±3σ (deg)"),
                    rrb.TimeSeriesView(origin="/errors/rot/pitch", name="Pitch Error ±3σ (deg)"),
                    rrb.TimeSeriesView(origin="/errors/rot/yaw", name="Yaw Error ±3σ (deg)"),
                ),
            ),
            column_shares=[0.52, 0.48],
        ),
        collapse_panels=True,
    )
    rr.send_blueprint(blueprint)


def log_rerun_step(
    timestamp_sec: float,
    est_positions: list[np.ndarray],
    gt_positions: list[np.ndarray],
    est_rot_IG: np.ndarray,
    gt_rot_IG: np.ndarray,
    pos_cov: np.ndarray,
    rot_cov: np.ndarray,
    tracking_img: np.ndarray | None = None,
    is_global_to_body: bool = True,
) -> None:
    """Log MSCKF and GT trajectories, poses, tracked image, and position/attitude errors with ±3σ bounds."""
    rr.set_time("time", duration=timestamp_sec)

    if tracking_img is not None:
        rr.log("world/tracking", rr.Image(tracking_img))

    # Convert R_IG -> R_GI (body-to-global) for Transform3D and global-frame error/cov
    R_est_GI = est_rot_IG.T if is_global_to_body else est_rot_IG
    R_gt_GI = gt_rot_IG.T if is_global_to_body else gt_rot_IG

    est_pos = est_positions[-1]
    gt_pos = gt_positions[-1]

    # 3D Trajectories & Poses
    rr.log("world/filter_track", rr.LineStrips3D([est_positions], colors=[65, 105, 225], radii=0.01))
    rr.log("world/gt_track", rr.LineStrips3D([gt_positions], colors=[0, 200, 80], radii=0.01))
    rr.log("world/filter_pose", rr.Transform3D(translation=est_pos, mat3x3=R_est_GI), rr.TransformAxes3D(axis_length=0.25))
    rr.log("world/gt_pose", rr.Transform3D(translation=gt_pos, mat3x3=R_gt_GI), rr.TransformAxes3D(axis_length=0.25))

    # Position Errors & ±3σ (m)
    pos_err = est_pos - gt_pos
    pos_3sigma = 3.0 * np.sqrt(np.maximum(np.diag(pos_cov), 0.0))
    for i, ax in enumerate(("x", "y", "z")):
        rr.log(f"errors/pos/{ax}/error", rr.Scalars(float(pos_err[i])))
        rr.log(f"errors/pos/{ax}/plus_3sigma", rr.Scalars(float(pos_3sigma[i])))
        rr.log(f"errors/pos/{ax}/minus_3sigma", rr.Scalars(float(-pos_3sigma[i])))

    # Global Attitude Errors & ±3σ (deg)
    R_err = R_est_GI @ R_gt_GI.T
    rpy_err_deg = _rotmat_to_rpy_deg(R_err)

    P_rot_global = (R_est_GI @ rot_cov @ R_est_GI.T) if is_global_to_body else rot_cov
    rot_3sigma_deg = 3.0 * np.rad2deg(np.sqrt(np.maximum(np.diag(P_rot_global), 0.0)))
    for i, ax in enumerate(("roll", "pitch", "yaw")):
        rr.log(f"errors/rot/{ax}/error", rr.Scalars(float(rpy_err_deg[i])))
        rr.log(f"errors/rot/{ax}/plus_3sigma", rr.Scalars(float(rot_3sigma_deg[i])))
        rr.log(f"errors/rot/{ax}/minus_3sigma", rr.Scalars(float(-rot_3sigma_deg[i])))