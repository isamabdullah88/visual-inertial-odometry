import json

with open("config/config.json", "r") as f:
    config = json.load(f)

tracking_config = config["Tracking"]
# Camera State params
CAM_STATE_DIMS: int = 6
NUM_ACTIVE_FEATURES_THRESHOLD = tracking_config["max_features"] * 0.8
NUM_RUNNING_CAMERA_STATES = tracking_config["max_running_camera_states"]
NUM_STATES_TO_MARGINALIZE = tracking_config["num_states_to_marginalize"]

# Tracking params
# TODO: Create a dedicated config for tracking and triangulation separaetly
NUM_MAX_FEATURES = tracking_config["max_features"]
CORNER_QUALITY = tracking_config["corner_quality"]
# Forward-backward tracking error threshold
MAX_ERROR_FB = tracking_config["max_error_fb"]
ERROR_THRESH_FB = tracking_config["error_threh_fb"]
MIN_DISTANCE_BETWEEN_FEATURES = tracking_config["min_distance_between_features"]
BORDER_SIZE = tracking_config["border_size"]

# Triangulation params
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


# RANSAC parameters
ransac_config = config["RANSAC"]
RUN_RANSAC = ransac_config["run_ransac"]
RANSAC_NUM_ITERATIONS = ransac_config["num_iterations"]
TAU_THRESH = ransac_config["tau_thresh"]


# ZUPT parameters
ZUPT_CONFIG = config.get("ZUPT", {})
FEATURES_BASELINE_THRESHOLD = ZUPT_CONFIG.get("features_baseline_threshold", 0.5)
OMEGA_VARIANCE_THRESHOLD = ZUPT_CONFIG.get("omega_variance_threshold", 0.01)
ACC_VARIANCE_THRESHOLD = ZUPT_CONFIG.get("acc_variance_threshold", 0.01)