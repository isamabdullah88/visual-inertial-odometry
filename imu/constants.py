import json

with open('config/config.json', 'r') as f:
    config = json.load(f)

IMU_STATE_DIMS: int = 15 # IMU state dimensions treating quaternion as 3 DoF (error state representation)

config_ZUPT = config.get("ZUPT", {})
ZUPT_VEL_NOISE = config_ZUPT["noise"]["velocity"]**2