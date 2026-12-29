import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def create_ellipsoid_surface(center: np.ndarray, cov_3x3: np.ndarray, n_sigma: float = 3.0, n_pts: int = 20):
    eigvals, eigvecs = np.linalg.eigh(cov_3x3)
    radii = n_sigma * np.sqrt(np.maximum(eigvals, 1e-12))

    u = np.linspace(0, 2 * np.pi, n_pts)
    v = np.linspace(0, np.pi, n_pts)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones_like(u), np.cos(v))

    pts = np.stack([x * radii[0], y * radii[1], z * radii[2]], axis=-1) @ eigvecs.T + center
    return pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]


def _rotmat_to_rpy_deg(R: np.ndarray) -> np.ndarray:
    """Extract intrinsic ZYX (roll, pitch, yaw) in degrees from (N, 3, 3) rotation matrices."""
    sy = np.clip(-R[:, 2, 0], -1.0, 1.0)
    pitch = np.arcsin(sy)
    roll = np.arctan2(R[:, 2, 1], R[:, 2, 2])
    yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    return np.rad2deg(np.stack([roll, pitch, yaw], axis=-1))


def plot_trajectory(
    times_sec: list[float] = None,
    gt_positions: list[np.ndarray] = None,
    imu_positions: list[np.ndarray] = None,
    est_positions: list[np.ndarray] = None,
    pos_covs: list[np.ndarray] = None,
    gt_rotations: list[np.ndarray] = None,      # (N, 3, 3) rotation matrices
    est_rotations: list[np.ndarray] = None,     # (N, 3, 3) rotation matrices
    rot_covs: list[np.ndarray] = None,          # optional (N, 3, 3) attitude cov in rad^2
    is_global_to_body: bool = False,            # set True if rotations are R_IG (JPL convention)
    imu_max_scale: float = 5.0,
):
    if any(arr is None for arr in (times_sec, gt_positions, imu_positions, est_positions, pos_covs)):
        raise ValueError("All input arrays (times_sec, gt_positions, imu_positions, est_positions, pos_covs) must be provided.")

    times_sec = np.asarray(times_sec).reshape(-1)
    gt_positions = np.asarray(gt_positions).reshape(-1, 3)
    imu_positions = np.asarray(imu_positions).reshape(-1, 3)
    est_positions = np.asarray(est_positions).reshape(-1, 3)
    pos_covs = np.asarray(pos_covs).reshape(-1, 3, 3)

    gt_min = gt_positions.min(axis=0)
    gt_max = gt_positions.max(axis=0)
    gt_center = 0.5 * (gt_min + gt_max)

    # 1) Mask IMU points beyond imu_max_scale * 3D ground-truth radius for Figure 1
    gt_max_radius = np.max(np.linalg.norm(gt_positions - gt_center, axis=1))
    if gt_max_radius < 1e-6:
        gt_max_radius = max(float(np.max(np.linalg.norm(gt_positions, axis=1))), 1.0)

    imu_positions_3d = imu_positions.astype(float, copy=True)
    imu_out_of_bounds_3d = np.linalg.norm(imu_positions_3d - gt_center, axis=1) > (imu_max_scale * gt_max_radius)
    imu_positions_3d[imu_out_of_bounds_3d] = np.nan

    # 2) Mask IMU points per axis beyond imu_max_scale * GT half-span for Figure 2
    gt_half_span = 0.5 * (gt_max - gt_min)
    gt_half_span = np.where(gt_half_span < 1e-6, 1.0, gt_half_span)

    imu_positions_ts = imu_positions.astype(float, copy=True)
    imu_out_of_bounds_ts = np.abs(imu_positions_ts - gt_center) > (imu_max_scale * gt_half_span)
    imu_positions_ts[imu_out_of_bounds_ts] = np.nan

    # --- Figure 1: Full-Screen 3D Trajectory ---
    fig_3d = go.Figure()

    fig_3d.add_trace(go.Scatter3d(
        x=gt_positions[:, 0], y=gt_positions[:, 1], z=gt_positions[:, 2],
        mode="lines", name="Ground Truth",
        line=dict(color="black", width=6),
    ))

    fig_3d.add_trace(go.Scatter3d(
        x=imu_positions_3d[:, 0], y=imu_positions_3d[:, 1], z=imu_positions_3d[:, 2],
        mode="lines", name=f"IMU Propagated (≤ {imu_max_scale:g}× GT)",
        line=dict(color="darkorange", width=4, dash="dash"),
    ))

    fig_3d.add_trace(go.Scatter3d(
        x=est_positions[:, 0], y=est_positions[:, 1], z=est_positions[:, 2],
        mode="lines", name="MSCKF Filter Estimate",
        line=dict(color="royalblue", width=6),
    ))

    fig_3d.update_layout(
        title=dict(text="3D Trajectory: Ground Truth vs. IMU Propagation vs. MSCKF Estimate", x=0.02, y=0.96),
        autosize=False,
        width=1000,
        height=650,
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(x=0.02, y=0.90, bgcolor="rgba(255,255,255,0.8)"),
        scene=dict(
            xaxis_title="X (m)",
            yaxis_title="Y (m)",
            zaxis_title="Z (m)",
            aspectmode="data",
            camera=dict(eye=dict(x=1.4, y=1.4, z=1.0)),
        ),
    )
    fig_3d.show(config={"responsive": True})

    # --- Figure 2: Position X, Y, Z & Filter ±3σ Uncertainty Cone Over Time ---
    sigma_xyz = np.sqrt(np.maximum(np.diagonal(pos_covs, axis1=1, axis2=2), 0.0))
    axis_labels = ["X (m)", "Y (m)", "Z (m)"]

    fig_ts = make_subplots(rows=3, cols=1, shared_xaxes=True, subplot_titles=axis_labels, vertical_spacing=0.06)

    for ax_i in range(3):
        row = ax_i + 1
        upper = est_positions[:, ax_i] + 3.0 * sigma_xyz[:, ax_i]
        lower = est_positions[:, ax_i] - 3.0 * sigma_xyz[:, ax_i]

        fig_ts.add_trace(go.Scatter(
            x=np.concatenate([times_sec, times_sec[::-1]]),
            y=np.concatenate([upper, lower[::-1]]),
            fill="toself",
            fillcolor="rgba(65, 105, 225, 0.2)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Filter ±3σ Bound",
            showlegend=(ax_i == 0),
        ), row=row, col=1)

        fig_ts.add_trace(go.Scatter(
            x=times_sec, y=gt_positions[:, ax_i],
            mode="lines", name="Ground Truth",
            line=dict(color="black", width=2.5),
            showlegend=(ax_i == 0),
        ), row=row, col=1)

        fig_ts.add_trace(go.Scatter(
            x=times_sec, y=imu_positions_ts[:, ax_i],
            mode="lines", name=f"IMU Propagated (≤ {imu_max_scale:g}× GT)",
            line=dict(color="darkorange", width=2.0, dash="dash"),
            showlegend=(ax_i == 0),
        ), row=row, col=1)

        fig_ts.add_trace(go.Scatter(
            x=times_sec, y=est_positions[:, ax_i],
            mode="lines", name="MSCKF Estimate",
            line=dict(color="royalblue", width=2.5),
            showlegend=(ax_i == 0),
        ), row=row, col=1)

    fig_ts.update_xaxes(title_text="Time (s)", row=3, col=1)
    fig_ts.update_layout(
        title=dict(text="Position Estimates & Filter ±3σ Uncertainty vs. Ground Truth", x=0.02),
        autosize=True,
        width=1000,
        height=700,
        margin=dict(l=60, r=30, t=115, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="right", x=1.0),
    )
    fig_ts.show(config={"responsive": True})

    # --- Figure 3: Position Errors (X, Y, Z) & RMSE vs. Ground Truth ---
    pos_err = est_positions - gt_positions
    rmse_xyz = np.sqrt(np.mean(pos_err ** 2, axis=0))
    ate_rmse = float(np.sqrt(np.mean(np.sum(pos_err ** 2, axis=1))))

    pos_err_titles = [
        f"X Error (m) — RMSE: {rmse_xyz[0]:.3f} m",
        f"Y Error (m) — RMSE: {rmse_xyz[1]:.3f} m",
        f"Z Error (m) — RMSE: {rmse_xyz[2]:.3f} m",
    ]

    fig_pos_err = make_subplots(rows=3, cols=1, shared_xaxes=True, subplot_titles=pos_err_titles, vertical_spacing=0.07)

    for ax_i in range(3):
        row = ax_i + 1
        bound = 3.0 * sigma_xyz[:, ax_i]

        fig_pos_err.add_trace(go.Scatter(
            x=np.concatenate([times_sec, times_sec[::-1]]),
            y=np.concatenate([bound, -bound[::-1]]),
            fill="toself",
            fillcolor="rgba(65, 105, 225, 0.2)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Filter ±3σ Bound",
            showlegend=(ax_i == 0),
        ), row=row, col=1)

        fig_pos_err.add_trace(go.Scatter(
            x=times_sec, y=np.zeros_like(times_sec),
            mode="lines", name="Zero Error",
            line=dict(color="black", width=1.5, dash="dot"),
            showlegend=(ax_i == 0),
        ), row=row, col=1)

        fig_pos_err.add_trace(go.Scatter(
            x=times_sec, y=pos_err[:, ax_i],
            mode="lines", name="MSCKF Position Error",
            line=dict(color="royalblue", width=2.5),
            showlegend=(ax_i == 0),
        ), row=row, col=1)

    fig_pos_err.update_xaxes(title_text="Time (s)", row=3, col=1)
    fig_pos_err.update_layout(
        title=dict(text=f"Position Errors (X, Y, Z) vs. Ground Truth — 3D ATE RMSE: {ate_rmse:.3f} m", x=0.02),
        autosize=True,
        width=1000,
        height=700,
        margin=dict(l=60, r=30, t=115, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="right", x=1.0),
    )
    fig_pos_err.show(config={"responsive": True})

    # --- Figure 4: Attitude Errors (Roll, Pitch, Yaw) in Global Frame ---
    if gt_rotations is not None and est_rotations is not None:
        R_gt = np.asarray(gt_rotations, dtype=float).reshape(-1, 3, 3)
        R_est = np.asarray(est_rotations, dtype=float).reshape(-1, 3, 3)

        # Convert R_IG (global-to-body) -> R_GI (body-to-global) so Z is global yaw
        if is_global_to_body:
            R_gt = np.swapaxes(R_gt, -1, -2)
            R_est = np.swapaxes(R_est, -1, -2)

        # Global-frame rotation error: R_err = R_GI_est @ R_GI_gt^T
        R_err = R_est @ np.swapaxes(R_gt, -1, -2)
        rpy_err_deg = _rotmat_to_rpy_deg(R_err)

        sigma_rpy_deg = None
        if rot_covs is not None:
            P_rot = np.asarray(rot_covs, dtype=float).reshape(-1, 3, 3)
            if is_global_to_body:
                # Rotate body-frame attitude covariance into global frame: R_GI @ P_I @ R_GI^T
                P_rot = R_est @ P_rot @ np.swapaxes(R_est, -1, -2)
            sigma_rpy_deg = np.rad2deg(np.sqrt(np.maximum(np.diagonal(P_rot, axis1=1, axis2=2), 0.0)))

        rmse_rpy = np.sqrt(np.mean(rpy_err_deg ** 2, axis=0))
        rpy_titles = [
            f"Roll Error (deg) — RMSE: {rmse_rpy[0]:.2f}°",
            f"Pitch Error (deg) — RMSE: {rmse_rpy[1]:.2f}°",
            f"Yaw Error (deg) — RMSE: {rmse_rpy[2]:.2f}°",
        ]

        fig_rpy = make_subplots(rows=3, cols=1, shared_xaxes=True, subplot_titles=rpy_titles, vertical_spacing=0.07)

        for ax_i in range(3):
            row = ax_i + 1

            if sigma_rpy_deg is not None:
                bound = 3.0 * sigma_rpy_deg[:, ax_i]
                fig_rpy.add_trace(go.Scatter(
                    x=np.concatenate([times_sec, times_sec[::-1]]),
                    y=np.concatenate([bound, -bound[::-1]]),
                    fill="toself",
                    fillcolor="rgba(65, 105, 225, 0.2)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name="Filter ±3σ Bound",
                    showlegend=(ax_i == 0),
                ), row=row, col=1)

            fig_rpy.add_trace(go.Scatter(
                x=times_sec, y=np.zeros_like(times_sec),
                mode="lines", name="Zero Error",
                line=dict(color="black", width=1.5, dash="dot"),
                showlegend=(ax_i == 0),
            ), row=row, col=1)

            fig_rpy.add_trace(go.Scatter(
                x=times_sec, y=rpy_err_deg[:, ax_i],
                mode="lines", name="MSCKF Attitude Error",
                line=dict(color="royalblue", width=2.5),
                showlegend=(ax_i == 0),
            ), row=row, col=1)

        fig_rpy.update_xaxes(title_text="Time (s)", row=3, col=1)
        fig_rpy.update_layout(
            title=dict(text="Global Attitude Errors (Roll, Pitch, Yaw) vs. Ground Truth", x=0.02),
            autosize=True,
            width=1000,
            height=700,
            margin=dict(l=60, r=30, t=115, b=50),
            legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="right", x=1.0),
        )
        fig_rpy.show(config={"responsive": True})