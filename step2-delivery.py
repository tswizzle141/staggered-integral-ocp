"""Shared SIH QuadX hover scenario for the 11-input RotorPy workflow."""
import copy
from dataclasses import dataclass
import numpy as np
from rotorpy.vehicles.px4_sihsim_quadx_params import quad_params
from wind_profiles import wind_on_off


@dataclass(frozen=True)
class HoverScenario:
    target_m: tuple[float, float, float] = (0., 0., .98)
    yaw_rad: float = 0.
    duration_s: float = 10.
    wind_mode: str = 'none'
    seed: int = 26886
    inner_loop_gain: float = 20.

    def __post_init__(self):
        if (not np.isfinite(self.duration_s) or self.duration_s < 1.
                or not np.isclose(self.duration_s/.05,round(self.duration_s/.05),rtol=0,atol=1e-8)):
            raise ValueError('Duration must be at least 1 second and a multiple of 0.05 s')
        if self.wind_mode not in ('none','on-off'):
            raise ValueError('Wind mode must be none or on-off')
        if len(self.target_m)!=3 or not np.isfinite(self.target_m).all() or not np.isfinite(self.yaw_rad):
            raise ValueError('Target and yaw must be finite')
        if not np.isfinite(self.inner_loop_gain) or self.inner_loop_gain<=0:
            raise ValueError('Inner-loop gain must be positive')

    def vehicle_params(self):
        params=copy.deepcopy(quad_params)
        # Keep the established benchmark body-rate loop; preserve physical preset.
        params['k_w']=self.inner_loop_gain
        params['motor_noise_std']=0.
        return params

    def wind_at(self,t):
        return np.zeros(3) if self.wind_mode=='none' else wind_on_off(t)
