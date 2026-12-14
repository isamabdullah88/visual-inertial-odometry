import json

with open("config.json", "r") as f:
    config = json.load(f)

tracking_config = config["Tracking"]
# Camera State params
CAM_STATE_DIMS: int = 6
NUM_ACTIVE_FEATURES_THRESHOLD = tracking_config["max_features"] * 0.8
NUM_RUNNING_CAMERA_STATES = tracking_config["max_running_camera_states"]
# PIXEL_NOISE_STD = tracking_config["pixel_noise_std"]


# Triangulation params
NUM_MAX_FEATURES = tracking_config["max_features"]
MIN_NUM_POINTS_FOR_TRIANGULATION = tracking_config["min_points_for_triangulation"]
BASELINE_THRESHOLD = tracking_config["baseline_threshold"]
PARALLAX_THRESHOLD = tracking_config["parallax_threshold"]
RESIDUAL_NORM_THRESHOLD = tracking_config["residual_norm_threshold"]


optimizer_config = config["Optimizer"]
# Optimizer parameters
MAX_OPTIMIZER_ITERATIONS = optimizer_config["max_iterations"]
RMSE_NORM_CONV_TRESHOLD = optimizer_config["rmse_norm_conv_threshold"]
PSI_CONV_THRESHOLD = optimizer_config["psi_conv_threshold"]
DAMPING_FACTOR = optimizer_config["damping_factor"]