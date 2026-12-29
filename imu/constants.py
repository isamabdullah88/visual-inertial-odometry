import json

with open('config/config.json', 'r') as f:
    config = json.load(f)

IMU_STATE_DIMS: int = 15 # IMU state dimensions treating quaternion as 3 DoF (error state representation)

# ZUPT parameters
config_ZUPT = config["ZUPT"]
ZUPT_ENABLED = config_ZUPT["enabled"]
ZUPT_VEL_NOISE = config_ZUPT["noise"]["velocity"]**2
ZUPT_OMEGA_NOISE = config_ZUPT["noise"]["gyro"]**2
ZUPT_ACC_NOISE = config_ZUPT["noise"]["accel"]**2
OMEGA_VARIANCE_THRESHOLD = config_ZUPT.get("omega_variance_threshold", 0.01) # rad/s
ACC_VARIANCE_THRESHOLD = config_ZUPT.get("acc_variance_threshold", 0.01) # m/s^2