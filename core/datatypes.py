from dataclasses import dataclass
from numpy.typing import NDArray
import numpy as np

@dataclass(frozen=True, slots=True)
class EulerAngles:
    # ZYX convention: yaw, pitch, roll
    _array: NDArray[np.float64]

    @property
    def array(self) -> NDArray[np.float64]:
        return self._array.copy()

    @property
    def yaw(self) -> float:
        return self.array[0]
    @property
    def pitch(self) -> float:
        return self.array[1]
    @property
    def roll(self) -> float:
        return self.array[2]
    

@dataclass(frozen=True, slots=True)
class AngularVelocity:
    _array: NDArray[np.float64]

    @property
    def array(self) -> NDArray[np.float64]:
        return self._array.copy()

    @property
    def wx(self) -> float:
        return self.array[0]
    @property
    def wy(self) -> float:
        return self.array[1]
    @property
    def wz(self) -> float:
        return self.array[2]

    def copy(self) -> "AngularVelocity":
        return AngularVelocity(self.array.copy())

@dataclass(frozen=True, slots=True)
class LinearAcceleration:
    array: NDArray[np.float64]

    @property
    def ax(self) -> float:
        return self.array[0]
    @property
    def ay(self) -> float:
        return self.array[1]
    @property
    def az(self) -> float:
        return self.array[2]

    def copy(self) -> "LinearAcceleration":
        return LinearAcceleration(self.array.copy())


