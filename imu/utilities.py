import numpy as np
from core.datatypes import EulerAngles
from imu import Quaternion



def euler2quat(euler: EulerAngles) -> Quaternion:
    cy = np.cos(euler.yaw / 2.0)
    sy = np.sin(euler.yaw / 2.0)
    cp = np.cos(euler.pitch / 2.0)
    sp = np.sin(euler.pitch / 2.0)
    cr = np.cos(euler.roll / 2.0)
    sr = np.sin(euler.roll / 2.0)

    w = cr * cp * cy + sr * sp * sy
    x = -(sr * cp * cy - cr * sp * sy)
    y = -(cr * sp * cy + sr * cp * sy)
    z = -(cr * cp * sy - sr * sp * cy)

    quat = Quaternion(np.array([x, y, z, w]))
    # quat.normalize()
    return quat


def quat2euler(quat: Quaternion) -> EulerAngles:
    sinp = -2.0 * (quat.w * quat.y + quat.x * quat.z)
    if abs(sinp) >= 1.0 - 1e-7:
        pitch = np.copysign(np.pi / 2.0, sinp)
        roll = 0.0
        yaw = 2.0 * np.arctan2(quat.x, quat.w) * (1.0 if sinp > 0 else -1.0)
    else:
        roll = np.arctan2(
            2.0 * (quat.y * quat.z - quat.w * quat.x),
            1.0 - 2.0 * (quat.x**2 + quat.y**2),
        )
        pitch = np.arcsin(np.clip(sinp, -1.0, 1.0))
        yaw = np.arctan2(
            2.0 * (quat.x * quat.y - quat.w * quat.z),
            1.0 - 2.0 * (quat.y**2 + quat.z**2),
        )

    return EulerAngles(np.array([yaw, pitch, roll]))