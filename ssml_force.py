"""SSML with acceleration training and world-frame force output in newtons.

Input order is [vx, vy, vz, roll, pitch], using SI units and radians.
Offline FOMAML uses LQR-weighted acceleration errors by default.
The exported model multiplies its acceleration prediction by mass exactly once.
"""
import os
import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

# Giới hạn số thread để chạy CPU ổn định.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.integrate import solve_ivp
from scipy.optimize import root
from scipy.linalg import expm, solve_continuous_lyapunov


torch.set_num_threads(1)

# Giữ tương thích với các script cũ gọi không có tham số.
WEIGHTS_PATH = "ssml_force_weights.pt"
DRAG_COEFFICIENTS_BODY = (0.15, 0.15, 0.30)
TRAIN_WIND_SPEEDS_Y_MPS = (0.0, 2.0, 4.0, 6.0)
OFFLINE_DT_S = 0.02
WIND_SEGMENT_DURATION_S = 60.0
OFFLINE_SAMPLES = 12000
OFFLINE_DURATION_S = OFFLINE_SAMPLES * OFFLINE_DT_S
HOVER_SAMPLES = 0
SLOW_SAMPLES = 0 #1500
RECOVERY_SAMPLES = 0 #1500
XY_SAMPLES = 0 #1000
# Zero disables a whole episode; positive episodes must fit 25+25 samples
# and three temporal strata (at least 52 samples).
EPISODE_SPECS = (
    ("open_loop", OFFLINE_SAMPLES),
    ("hover", HOVER_SAMPLES),
    ("slow_y", SLOW_SAMPLES),
    ("slow_x", SLOW_SAMPLES),
    ("combined_xy", XY_SAMPLES),
    ("recovery", RECOVERY_SAMPLES),
)
for _kind, _count in EPISODE_SPECS:
    if (not isinstance(_count, (int, np.integer)) or isinstance(_count, (bool, np.bool_))
            or _count < 0 or 0 < _count < 52):
        raise ValueError(f"{_kind} samples must be 0 (disabled) or an integer >=52")
ACTIVE_EPISODE_SPECS = tuple((kind, count) for kind, count in EPISODE_SPECS if count > 0)
if not ACTIVE_EPISODE_SPECS:
    raise ValueError("At least one training episode must be enabled")
if (not TRAIN_WIND_SPEEDS_Y_MPS
        or not np.isfinite(TRAIN_WIND_SPEEDS_Y_MPS).all()
        or any(w < 0 for w in TRAIN_WIND_SPEEDS_Y_MPS)):
    raise ValueError("Training winds must be nonempty, finite and nonnegative")
EPISODE_LENGTHS_PER_WIND = tuple(count for _, count in ACTIVE_EPISODE_SPECS)
EPISODE_KINDS_PER_WIND = tuple(kind for kind, _ in ACTIVE_EPISODE_SPECS)
TRAIN_EPISODE_LENGTHS = (OFFLINE_SAMPLES,)
TRAIN_EPISODE_KINDS = ("continuous_open_loop",)
TRAIN_EPISODE_WINDS_Y_MPS = TRAIN_WIND_SPEEDS_Y_MPS
TRAIN_EPISODE_IDS = ("continuous_240s_wind_0_2_4_6",)
LEGACY_CHECKPOINT_FORMAT = "ssml-acceleration-continuous-240s-v1"
CHECKPOINT_FORMAT = "ssml-acceleration-continuous-240s-dryden-v2"

# Số epoch mặc định. Có thể ghi đè bằng --epochs trong main.py.
DEFAULT_EPOCHS = 2000

INPUT_DIM = 5
HIDDEN_DIM = 50
OUTPUT_DIM = 3


# Offline training objective. Set to "mse" for the baseline.
TRAINING_LOSS = "lqr"

# E.T @ P @ E at the reference checkpoint hover trim (1 kg, controller dt=0.05 s).
# Rows/columns are world-frame acceleration axes x, y, z.
LQR_W = np.array([
    [9.162006218915029476e-02, 1.301752933190354961e-05, -6.694339107911432283e-05],
    [1.301752933190354961e-05, 8.992331975725126325e-02, 8.726662161944516438e-03],
    [-6.694339107911432283e-05, 8.726662161944516438e-03, 5.669779714645966501e-02],
])


def acceleration_loss(prediction, target, weight):
    residual = prediction - target
    if weight is None:
        return residual.square().mean()
    # Average over samples and axes, matching the reduction used by MSE.
    return ((residual @ weight) * residual).mean()


class AccelerationSSMLNet(nn.Module):
    def __init__(self, input_dim=INPUT_DIM):
        super().__init__()

        self.fc1 = nn.Linear(input_dim, HIDDEN_DIM)
        self.fc2 = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
        self.fc3 = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
        self.fc4 = nn.Linear(HIDDEN_DIM, OUTPUT_DIM)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        return self.fc4(x)



@dataclass(frozen=True)
class DrydenConfig:
    """Synthetic frozen-turbulence parameters in world XYZ; mean wind is +Y.

    Sigma is stationary RMS in m/s, lengths in m, advection speed in m/s.
    The positive reference speed keeps the zero-mean-wind segment excited.
    These are configurable experiment settings, not an altitude/terrain model.
    """

    sigma_mps_xyz: tuple = (1.0, 1.0, 0.5)
    length_scale_m_xyz: tuple = (10.0, 20.0, 10.0)
    advection_speed_mps: float = 5.0
    seed: int = 6886

    def __post_init__(self):
        for name, allow_zero in (("sigma_mps_xyz", True), ("length_scale_m_xyz", False)):
            values = np.asarray(getattr(self, name), dtype=float)
            if (values.shape != (3,) or not np.isfinite(values).all()
                    or np.any(values < 0 if allow_zero else values <= 0)):
                raise ValueError(f"{name} must contain three finite {'nonnegative' if allow_zero else 'positive'} values")
        if not np.isfinite(self.advection_speed_mps) or self.advection_speed_mps <= 0:
            raise ValueError("Dryden advection speed must be finite and positive")
        if not isinstance(self.seed, (int, np.integer)) or isinstance(self.seed, (bool, np.bool_)) or self.seed < 0:
            raise ValueError("Dryden seed must be a nonnegative integer")

    def metadata(self):
        return dict(model="dryden", longitudinal_axis="+Y", discretization="exact_zoh_white_noise",
                    interpolation="linear", stationary_initialization=True,
                    sigma_mps_xyz=list(map(float, self.sigma_mps_xyz)),
                    length_scale_m_xyz=list(map(float, self.length_scale_m_xyz)),
                    advection_speed_mps=float(self.advection_speed_mps), seed=int(self.seed))


DEFAULT_DRYDEN_CONFIG = DrydenConfig()


class DrydenWind:
    """Precomputed three-axis Dryden wind velocity, deterministic for every t.

    With a=V/L, the continuous white-noise transfer functions are:
      H_y(s) = sigma_y sqrt(2a)/(s+a)                 (longitudinal)
      H_x,z(s) = sigma sqrt(3a)(s+a/sqrt(3))/(s+a)^2 (transverse)
    Each has stationary variance sigma**2. Exact discrete process covariance
    avoids Euler/filter normalization errors. Independent streams drive XYZ.
    The ODE solver only interpolates this trace; it never draws random samples.
    """

    def __init__(self, config=DEFAULT_DRYDEN_CONFIG, duration_s=OFFLINE_DURATION_S, dt_s=OFFLINE_DT_S):
        if (not np.isfinite(duration_s) or duration_s <= 0
                or not np.isfinite(dt_s) or dt_s <= 0):
            raise ValueError("Dryden duration and dt must be finite and positive")
        self.config = config
        self.dt_s = float(dt_s)
        self.times = np.arange(int(np.ceil(duration_s / dt_s)) + 1) * dt_s
        self.samples = np.zeros((len(self.times), 3))
        streams = np.random.SeedSequence(config.seed).spawn(3)
        for axis, stream in enumerate(streams):
            a = config.advection_speed_mps / config.length_scale_m_xyz[axis]
            if axis == 1:
                A, B = np.array([[-a]]), np.array([[1.]])
                C = np.array([config.sigma_mps_xyz[axis] * np.sqrt(2 * a)])
            else:
                A, B = np.array([[-a, 0.], [1., -a]]), np.array([[1.], [0.]])
                C = config.sigma_mps_xyz[axis] * np.sqrt(3 * a) * np.array([1., a * (1 / np.sqrt(3) - 1)])
            n = len(A)
            BB = B @ B.T
            transition = expm(np.block([[A, BB], [np.zeros_like(A), -A.T]]) * dt_s)
            F = transition[:n, :n]
            Q = transition[:n, n:] @ F.T
            stationary = solve_continuous_lyapunov(A, -BB)
            rng = np.random.default_rng(stream)
            state = np.linalg.cholesky((stationary + stationary.T) / 2) @ rng.standard_normal(n)
            innovations = rng.standard_normal((len(self.times) - 1, n)) @ np.linalg.cholesky((Q + Q.T) / 2).T
            self.samples[0, axis] = C @ state
            for i, innovation in enumerate(innovations, 1):
                state = F @ state + innovation
                self.samples[i, axis] = C @ state

    def __call__(self, t):
        if not np.isfinite(t) or t < 0 or t > self.times[-1] + 1e-9:
            raise ValueError("Dryden time must be inside its precomputed interval")
        f = np.clip(t / self.dt_s, 0., len(self.times) - 1.)
        i = min(int(np.floor(f)), len(self.times) - 2)
        return (1 - (f - i)) * self.samples[i] + (f - i) * self.samples[i + 1]


class Plant:
    """
    Quadcopter Simulation (3D with Attitude).
    State x = [px, py, pz, vx, vy, vz, phi, theta]^T
    Control u = [p, q, T]^T (Roll rate, Pitch rate, Net Thrust)
    """

    def __init__(
        self,
        noise_source: Callable[[float], np.ndarray] | None = None,
        wind_y_mps: float = 5.,
        mass_kg: float = 1.0,
        drag_coefficients_body=DRAG_COEFFICIENTS_BODY,
    ):
        if not np.isfinite(mass_kg) or mass_kg <= 0:
            raise ValueError("mass_kg must be positive and finite")
        self.m = float(mass_kg)  # kg
        coefficients = np.asarray(drag_coefficients_body, dtype=float)
        if coefficients.shape != (3,) or not np.isfinite(coefficients).all() or np.any(coefficients < 0):
            raise ValueError("drag_coefficients_body must contain three finite nonnegative values")
        self.drag_coefficients_body = coefficients.copy()
        self.g = np.array([0, 0, -9.81])
        if not np.isfinite(wind_y_mps) or wind_y_mps < 0:
            raise ValueError("wind_y_mps must be finite and nonnegative")
        self.wind_y_mps = float(wind_y_mps)
        self.noise_source = noise_source

    def wind_velocity(self, t, p):
        """Only constant wind along +Oy; independent of time and position."""
        return np.array([0., self.wind_y_mps, 0.])

    def unmodeled_dynamics(self, t, p, v, angles):
        """Realistic unmodeled drag using body-frame relative velocity."""
        phi, theta = angles
        # Additive noise
        if self.noise_source is None:
            noise = np.random.randn(3) * np.array([0.2, 0.2, 0.1])
        else:
            noise = np.asarray(self.noise_source(float(t)), dtype=float)
            if noise.shape != (3,) or not np.all(np.isfinite(noise)):
                raise ValueError("noise_source must return a finite length-3 vector")
        v_wind = self.wind_velocity(t, p)
        v_rel = v - v_wind

        # Rotation matrix R_X(phi) @ R_Y(theta) from body to world
        cx, sx = np.cos(phi), np.sin(phi)
        cy, sy = np.cos(theta), np.sin(theta)
        R = np.array([[cy, 0, sy], [sx * sy, cx, -sx * cy], [-cx * sy, sx, cx * cy]])

        v_b = R.T @ v_rel
        # Body frame quadratic drag coefficients
        D_body = np.diag(self.drag_coefficients_body)

        # Drag force in world frame: F = - R * D * (v_b * |v_b|)
        drag_force = -self.m * R @ D_body @ (v_b * np.abs(v_b))

        return drag_force + noise




    def dynamics(self, t, state, u):
        """True dynamics: includes velocity- and angle-dependent disturbance."""
        # state = [px, py, pz, vx, vy, vz, phi, theta]
        p = state[0:3]
        v = state[3:6]
        angles = state[6:8]
        phi, theta = angles

        # True disturbance depends on velocity and body angles
        d = self.unmodeled_dynamics(t, p, v, angles)

        dp = v
        # m a = m g + R * T + d
        dv = self.g + d / self.m
        # Control u = [p, q, T]
        p_rate = u[0]
        q_rate = u[1]
        thrust = u[2]

        dv[0] += thrust / self.m * np.sin(theta)
        dv[1] += thrust / self.m * (-np.cos(theta) * np.sin(phi))
        dv[2] += thrust / self.m * (np.cos(theta) * np.cos(phi))

        dAngles = np.array([p_rate, q_rate])

        return np.concatenate((dp, dv, dAngles))

    def step(self, x: np.ndarray, u: np.ndarray, t: float, dt: float) -> np.ndarray:
        """Computes the state derivative and integrates one step forward."""
        sol = solve_ivp(self.dynamics, [t, t + dt], x, args=(u,), method="RK45")
        if not sol.success:
            raise RuntimeError(f"Plant integration failed: {sol.message}")
        return sol.y[:, -1]

class SSMLNet(nn.Module):
    """Wrap the original acceleration network and return disturbance force (N)."""

    def __init__(self, mass_kg=1.0, acceleration_model=None):
        super().__init__()
        if not np.isfinite(mass_kg) or mass_kg <= 0:
            raise ValueError("mass_kg must be positive and finite")
        self.mass_kg = float(mass_kg)
        self.acceleration_model = (
            acceleration_model if acceleration_model is not None
            else AccelerationSSMLNet()
        )

    def forward(self, x):
        return self.mass_kg * self.acceleration_model(x)

    def predict_force(self, state):
        """Predict [Fx, Fy, Fz] from an 8-state measurement in world axes."""
        state = np.asarray(state, dtype=float)
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError("state must be a finite length-8 vector")
        x_in = torch.tensor(state[3:8], dtype=torch.float32)
        with torch.no_grad():
            force = self(x_in).cpu().numpy()
        if not np.isfinite(force).all():
            raise FloatingPointError("Nonfinite SSML force prediction")
        return force


def spectral_normalization_clip(model, v_max=10.0):
    for param in model.parameters():
        norm = torch.linalg.norm(param)

        if norm > v_max:
            param.data = param.data * (v_max / norm)


def collect_offline_data(plant=None, wind_schedule=None, dryden_wind=None):
    print("Collecting Offline Data...")

    sim = Plant() if plant is None else plant
    dt = OFFLINE_DT_S
    times = np.arange(OFFLINE_SAMPLES) * dt
    state = np.zeros(8)

    data_x = []
    data_y = []
    base_wind_velocity = sim.wind_velocity
    if dryden_wind is not None:
        # Both acceleration labels and every RK45 stage see the same wind.
        sim.wind_velocity = lambda t, p: base_wind_velocity(t, p) + dryden_wind(t)

    try:
        for t in times:
            if wind_schedule is not None:
                segment = min(int(t / WIND_SEGMENT_DURATION_S), len(wind_schedule) - 1)
                sim.wind_y_mps = float(wind_schedule[segment])
            p_u = 0.5 * np.sin(t)
            q_u = 0.5 * np.cos(1.5 * t)
            T_u = 9.81 * sim.m + 2.0 * np.sin(0.5 * t)
            u = np.array([p_u, q_u, T_u])

            v = state[3:6]
            angles = state[6:8]

            d_true = sim.unmodeled_dynamics(
                t, state[0:3], v, angles
            )

            x_in = np.concatenate((
                state[3:6],
                state[6:8],
            ))
            y_target = d_true / sim.m

            data_x.append(x_in)
            data_y.append(y_target)

            sol = solve_ivp(
                sim.dynamics,
                [t, t + dt],
                state,
                args=(u,),
                method="RK45",
            )
            if not sol.success:
                raise RuntimeError(f"Offline integration failed: {sol.message}")
            state = sol.y[:, -1]

    finally:
        sim.wind_velocity = base_wind_velocity
    return np.array(data_x), np.array(data_y)



def hover_equilibrium(plant):
    """Return (roll, pitch, thrust) solving the CURRENT noise-free Plant.

    Use only for trim/initialization, not cancellation of actual noisy force.
    It automatically follows drag coefficients, wind and mass. No hardcoded
    0.3 coefficient or 29.34 N assumption is used.
    """
    nominal = copy.deepcopy(plant)
    nominal.noise_source = lambda t: np.zeros(3)
    target = np.array([0., 0., 1.])
    state = np.r_[target, np.zeros(5)]
    force = nominal.unmodeled_dynamics(0., target, np.zeros(3), np.zeros(2))
    vector = -nominal.m * nominal.g - force
    guess = np.array([np.arctan2(-vector[1], vector[2]),
                      np.arctan2(vector[0], np.hypot(vector[1], vector[2])),
                      np.linalg.norm(vector)])

    def residual(trim):
        trial = state.copy()
        trial[6:8] = trim[:2]
        return nominal.dynamics(0., trial, np.array([0., 0., trim[2]]))[3:6]

    solution = root(residual, guess)
    trim = np.asarray(solution.x)
    if (not np.isfinite(trim).all() or np.linalg.norm(residual(trim)) > 1e-7
            or trim[2] <= 0. or np.cos(trim[0])*np.cos(trim[1]) <= 0.):
        raise RuntimeError("Unable to solve a positive upright hover trim for the current Plant")
    return float(trim[0]), float(trim[1]), float(trim[2])


def collect_hover_data(plant=None):
    """Collect HOVER_SAMPLES continuous hover samples at the episode wind.

    Start near the noise-free equilibrium, not in the previous open-loop state.
    A position/velocity PD controller uses constant equilibrium feedforward.
    It does not use SSML predictions or cancel instantaneous true drag/noise.
    Labels remain measured plant disturbance acceleration, as in open-loop data.
    """
    if HOVER_SAMPLES == 0:
        return np.empty((0, INPUT_DIM), dtype=float), np.empty((0, OUTPUT_DIM), dtype=float)
    sim = Plant(wind_y_mps=TRAIN_WIND_SPEEDS_Y_MPS[0]) if plant is None else copy.deepcopy(plant)
    if sim.wind_y_mps not in TRAIN_WIND_SPEEDS_Y_MPS:
        raise ValueError(f"Collection wind must belong to {TRAIN_WIND_SPEEDS_Y_MPS}")
    gravity = 9.81
    roll_eq, pitch_eq, thrust_eq = hover_equilibrium(sim)
    if thrust_eq > 30.:
        raise RuntimeError(f"Hover trim requires {thrust_eq:.3f} N, exceeding the 30 N limit")
    target = np.array([0., 0., 1.])
    state = np.zeros(8)
    state[:3] = target + np.array([0.02, 0.02, 0.02])
    state[6:8] = [roll_eq, pitch_eq]
    # Evaluate only the constant, noise-free equilibrium compensation.
    equilibrium_plant = copy.deepcopy(sim)
    equilibrium_plant.noise_source = lambda t: np.zeros(3)
    equilibrium_drag = equilibrium_plant.unmodeled_dynamics(
        0., target, np.zeros(3), np.array([roll_eq, pitch_eq])
    ) / sim.m
    data_x, data_y = [], []
    for k in range(HOVER_SAMPLES):
        t = k * OFFLINE_DT_S
        acceleration = 1.0 * (target - state[:3]) - 2.0 * state[3:6]
        thrust_acceleration = acceleration + np.array([0., 0., gravity]) - equilibrium_drag
        norm = np.linalg.norm(thrust_acceleration)
        desired_pitch = np.arcsin(np.clip(thrust_acceleration[0] / norm, -1., 1.))
        desired_roll = np.arctan2(-thrust_acceleration[1], thrust_acceleration[2])
        rates = np.clip(6.0 * (np.array([desired_roll, desired_pitch]) - state[6:8]), -20., 20.)
        control = np.array([*rates, np.clip(sim.m * norm, 0., 30.)])
        data_x.append(state[3:8].copy())
        data_y.append(sim.unmodeled_dynamics(t, state[:3], state[3:6], state[6:8]) / sim.m)
        sol = solve_ivp(sim.dynamics, [t, t + OFFLINE_DT_S], state,
                        args=(control,), method="RK45")
        if not sol.success:
            raise RuntimeError(f"Hover integration failed: {sol.message}")
        state = sol.y[:, -1]
        if not np.isfinite(state).all():
            raise FloatingPointError("Nonfinite hover state")
    data_x, data_y = np.asarray(data_x), np.asarray(data_y)
    # Fail rather than silently train on a drifting trajectory.
    if (not np.isfinite(data_y).all()
            or np.max(np.linalg.norm(data_x[:, :3], axis=1)) > 0.5
            or np.max(np.abs(data_x[:, 3] - roll_eq)) > np.deg2rad(5.)
            or np.max(np.abs(data_x[:, 4] - pitch_eq)) > np.deg2rad(5.)):
        raise RuntimeError("Hover rollout did not remain near equilibrium")
    return data_x, data_y


def slow_flight_reference(t, axis):
    """30 s: hover, +low, stop, -low, stop, +high, stop, -high, stop.

    Each moving leg lasts 5 s with 1 s smooth acceleration/deceleration.
    Y uses conservative 0.025/0.05 m/s at both training winds.
    X uses 0.2/0.4 m/s. The returned position, velocity and acceleration
    are continuous and describe the same path.
    """
    if axis not in (0, 1):
        raise ValueError("Slow-flight axis must be 0 (X) or 1 (Y)")
    low, high = ((0.2, 0.4) if axis == 0 else (0.025, 0.05))
    position, velocity, acceleration = np.array([0., 0., 1.]), np.zeros(3), np.zeros(3)
    for start, speed in ((2., low), (9., -low), (16., high), (23., -high)):
        q = np.clip(t - start, 0., 5.)
        if q <= 1.:
            displacement = q**3 - 0.5*q**4
            v, acc = 3*q*q - 2*q**3, 6*q - 6*q*q
        elif q <= 4.:
            displacement = q - 0.5
            v, acc = 1., 0.
        else:
            r = q - 4.
            displacement = 3.5 + r - r**3 + 0.5*r**4
            v, acc = 1. - 3*r*r + 2*r**3, -6*r + 6*r*r
        position[axis] += speed * displacement
        if start <= t < start + 5.:
            velocity[axis] = speed * v
            acceleration[axis] = speed * acc
    return position, velocity, acceleration


def collect_slow_flight_data(axis, plant=None):
    """Independent, continuous 1500-sample position/velocity feedback flight.

    Reference feedforward is solved on the noise-free plant at desired
    velocity/acceleration. Feedback uses measured position and velocity;
    instantaneous true drag and SSML predictions are not used by the controller.
    Thrust and angular-rate limits match the existing hover collector.
    """
    if axis not in (0, 1):
        raise ValueError("Slow-flight axis must be 0 (X) or 1 (Y)")
    sim = Plant(wind_y_mps=TRAIN_WIND_SPEEDS_Y_MPS[0]) if plant is None else copy.deepcopy(plant)
    if sim.wind_y_mps not in TRAIN_WIND_SPEEDS_Y_MPS:
        raise ValueError(f"Collection wind must belong to {TRAIN_WIND_SPEEDS_Y_MPS}")
    nominal = copy.deepcopy(sim)
    nominal.noise_source = lambda t: np.zeros(3)
    roll_eq, pitch_eq, thrust_eq = hover_equilibrium(sim)
    state = np.array([0., 0., 1., 0., 0., 0., roll_eq, pitch_eq])
    feedforward = np.array([roll_eq, pitch_eq, thrust_eq])
    data_x, data_y, errors, commands = [], [], [], []
    for k in range(SLOW_SAMPLES):
        t = k * OFFLINE_DT_S
        ref_pos, ref_v, ref_acc = slow_flight_reference(t, axis)

        def residual(variables):
            roll, pitch, thrust = variables
            drag = nominal.unmodeled_dynamics(t, ref_pos, ref_v, [roll, pitch]) / sim.m
            direction = np.array([np.sin(pitch), -np.cos(pitch)*np.sin(roll),
                                  np.cos(pitch)*np.cos(roll)])
            return thrust/sim.m * direction + drag + sim.g - ref_acc

        solution = root(residual, feedforward)
        if not solution.success or np.linalg.norm(residual(solution.x)) > 1e-7:
            raise RuntimeError("Slow-flight reference feedforward solve failed")
        feedforward = solution.x
        roll, pitch, thrust = feedforward
        if not 0. < thrust <= 30.:
            raise RuntimeError("Slow-flight reference exceeds 30 N; lower speed/acceleration")
        direction = np.array([np.sin(pitch), -np.cos(pitch)*np.sin(roll),
                              np.cos(pitch)*np.cos(roll)])
        vector = thrust/sim.m * direction + (ref_pos-state[:3]) + 2.*(ref_v-state[3:6])
        norm = np.linalg.norm(vector)
        desired_angles = np.array([np.arctan2(-vector[1], vector[2]),
                                   np.arcsin(np.clip(vector[0]/norm, -1., 1.))])
        rates = np.clip(6.*(desired_angles-state[6:8]), -20., 20.)
        control = np.array([*rates, np.clip(sim.m*norm, 0., 30.)])
        data_x.append(state[3:8].copy())
        data_y.append(sim.unmodeled_dynamics(t, state[:3], state[3:6], state[6:8])/sim.m)
        errors.append(np.linalg.norm(state[:3]-ref_pos))
        commands.append(control)
        sol = solve_ivp(sim.dynamics, [t, t+OFFLINE_DT_S], state,
                        args=(control,), method="RK45")
        if not sol.success:
            raise RuntimeError(f"Slow-flight integration failed: {sol.message}")
        state = sol.y[:, -1]
        if not np.isfinite(state).all():
            raise FloatingPointError("Nonfinite slow-flight state")
    data_x, data_y = np.asarray(data_x), np.asarray(data_y)
    velocity = data_x[:, axis]
    min_direction_speed = 0.01 if axis == 1 else 0.1
    if (not np.isfinite(data_y).all() or max(errors) > 0.1
            or np.max(np.linalg.norm(data_x[:, :3], axis=1)) > 0.6
            or velocity.min() >= -min_direction_speed or velocity.max() <= min_direction_speed):
        raise RuntimeError("Slow flight failed tracking/speed/two-direction checks")
    return data_x, data_y


def combined_xy_reference(t):
    """20 s ellipse: hold 0--2, forward 2--10, reverse 10--18, hold 18--20.

    Radii are X=0.15 m, Y=0.025 m. Quintic angular timing makes position,
    velocity and acceleration continuous at launch, reversal and stop.
    Use the same physical schedule when changing sample count: extra samples
    after 20 s are hover; fewer samples truncate the flight.
    """
    if t <= 2.:
        angle, rate, accel = 0., 0., 0.
    elif t < 18.:
        reverse = t >= 10.
        start = 10. if reverse else 2.
        q = (t-start)/8.
        h = 10*q**3-15*q**4+6*q**5
        hd = (30*q**2-60*q**3+30*q**4)/8.
        hdd = (60*q-180*q**2+120*q**3)/64.
        sign = -1. if reverse else 1.
        angle = 2*np.pi*((1.-h) if reverse else h)
        rate, accel = sign*2*np.pi*hd, sign*2*np.pi*hdd
    else:
        angle, rate, accel = 0., 0., 0.
    rx, ry = .15, .025
    position = np.array([rx*(1.-np.cos(angle)),ry*np.sin(angle),1.])
    velocity = np.array([rx*np.sin(angle)*rate,ry*np.cos(angle)*rate,0.])
    acceleration = np.array([rx*(np.cos(angle)*rate**2+np.sin(angle)*accel),
                             ry*(-np.sin(angle)*rate**2+np.cos(angle)*accel),0.])
    return position,velocity,acceleration


def collect_combined_xy_data(plant=None):
    """One independent XY_SAMPLES-long, continuous two-axis ellipse flight.

    Uses noise-free reference feedforward plus measured position/velocity PD.
    No SSML or instantaneous noisy label is used to control collection.
    """
    sim = Plant(wind_y_mps=TRAIN_WIND_SPEEDS_Y_MPS[0]) if plant is None else copy.deepcopy(plant)
    if sim.wind_y_mps not in TRAIN_WIND_SPEEDS_Y_MPS:
        raise ValueError(f"Collection wind must belong to {TRAIN_WIND_SPEEDS_Y_MPS}")
    nominal = copy.deepcopy(sim)
    nominal.noise_source = lambda t: np.zeros(3)
    roll_eq, pitch_eq, thrust_eq = hover_equilibrium(sim)
    state = np.array([0.,0.,1.,0.,0.,0.,roll_eq,pitch_eq])
    feedforward = np.array([roll_eq,pitch_eq,thrust_eq])
    data_x,data_y,errors = [],[],[]
    for k in range(XY_SAMPLES):
        t = k*OFFLINE_DT_S
        ref_pos,ref_v,ref_acc = combined_xy_reference(t)

        def residual(variables):
            roll,pitch,thrust = variables
            drag = nominal.unmodeled_dynamics(t,ref_pos,ref_v,[roll,pitch])/sim.m
            direction = np.array([np.sin(pitch),-np.cos(pitch)*np.sin(roll),
                                  np.cos(pitch)*np.cos(roll)])
            return thrust/sim.m*direction+drag+sim.g-ref_acc

        solution = root(residual,feedforward)
        if not solution.success or np.linalg.norm(residual(solution.x)) > 1e-7:
            raise RuntimeError("Combined XY reference feedforward solve failed")
        feedforward = solution.x
        roll,pitch,thrust = feedforward
        if not 0. < thrust <= 30.:
            raise RuntimeError("Combined XY reference exceeds 30 N; reduce path speed/size")
        direction = np.array([np.sin(pitch),-np.cos(pitch)*np.sin(roll),
                              np.cos(pitch)*np.cos(roll)])
        vector = thrust/sim.m*direction+(ref_pos-state[:3])+2.*(ref_v-state[3:6])
        norm = np.linalg.norm(vector)
        desired = np.array([np.arctan2(-vector[1],vector[2]),
                            np.arcsin(np.clip(vector[0]/norm,-1.,1.))])
        rates = np.clip(6.*(desired-state[6:8]),-20.,20.)
        control = np.array([*rates,np.clip(sim.m*norm,0.,30.)])
        data_x.append(state[3:8].copy())
        data_y.append(sim.unmodeled_dynamics(t,state[:3],state[3:6],state[6:8])/sim.m)
        errors.append(np.linalg.norm(state[:3]-ref_pos))
        sol = solve_ivp(sim.dynamics,[t,t+OFFLINE_DT_S],state,args=(control,),method="RK45")
        if not sol.success:
            raise RuntimeError(f"Combined XY integration failed: {sol.message}")
        state = sol.y[:,-1]
        if not np.isfinite(state).all():
            raise FloatingPointError("Nonfinite combined XY state")
    data_x,data_y = np.asarray(data_x),np.asarray(data_y)
    vx,vy = data_x[:,0],data_x[:,1]
    if (not np.isfinite(data_y).all() or max(errors) > .1
            or np.max(np.linalg.norm(data_x[:,:3],axis=1)) > .6
            or vx.min() >= -.02 or vx.max() <= .02
            or vy.min() >= -.005 or vy.max() <= .005):
        raise RuntimeError("Combined XY failed tracking/speed/two-axis coverage checks")
    return data_x,data_y


def recovery_reference(t):
    """20 s: recover to hover; +X, brake, -X, brake and hold.

    Smooth 3-second legs at +/-0.12 m/s start at 9 and 14 seconds.
    Their 1-second ramps give continuous position/velocity/acceleration.
    """
    position, velocity, acceleration = np.array([0., 0., 1.]), np.zeros(3), np.zeros(3)
    for start, speed in ((9., 0.12), (14., -0.12)):
        q = np.clip(t-start, 0., 3.)
        if q <= 1.:
            displacement = q**3 - 0.5*q**4
            v, acc = 3*q*q - 2*q**3, 6*q - 6*q*q
        elif q <= 2.:
            displacement = q - 0.5
            v, acc = 1., 0.
        else:
            r = q-2.
            displacement = 1.5 + r-r**3+0.5*r**4
            v, acc = 1.-3*r*r+2*r**3, -6*r+6*r*r
        position[0] += speed*displacement
        if start <= t < start+3.:
            velocity[0], acceleration[0] = speed*v, speed*acc
    return position, velocity, acceleration


def collect_recovery_data(plant=None):
    """One continuous episode: level start, wind rejection, starts/stops/reversal.

    No state resets occur inside this episode. A model-based PD collector uses
    noise-free nominal drag at the measured state, never noisy labels or SSML.
    Vertical thrust compensation reduces lift transients while tilting.
    """
    sim = Plant(wind_y_mps=TRAIN_WIND_SPEEDS_Y_MPS[0]) if plant is None else copy.deepcopy(plant)
    if sim.wind_y_mps not in TRAIN_WIND_SPEEDS_Y_MPS:
        raise ValueError(f"Collection wind must belong to {TRAIN_WIND_SPEEDS_Y_MPS}")
    nominal = copy.deepcopy(sim)
    nominal.noise_source = lambda t: np.zeros(3)
    state = np.array([0., 0., 1., 0., 0., 0., 0., 0.])
    data_x, data_y, positions = [], [], []
    for k in range(RECOVERY_SAMPLES):
        t = k*OFFLINE_DT_S
        ref_pos, ref_v, ref_acc = recovery_reference(t)
        acceleration = ref_acc + (ref_pos-state[:3]) + 2.*(ref_v-state[3:6])
        nominal_drag = nominal.unmodeled_dynamics(t,state[:3],state[3:6],state[6:8])/sim.m
        vector = acceleration - sim.g - nominal_drag
        norm = np.linalg.norm(vector)
        desired = np.array([np.arctan2(-vector[1],vector[2]),
                            np.arcsin(np.clip(vector[0]/norm,-1.,1.))])
        rates = np.clip(12.*(desired-state[6:8]),-20.,20.)
        vertical_projection = np.cos(state[6])*np.cos(state[7])
        if vertical_projection <= 0.2:
            raise RuntimeError("Recovery tilt outside supported flight envelope")
        thrust = np.clip(sim.m*max(vector[2],0.)/vertical_projection,0.,30.)
        control = np.array([*rates,thrust])
        data_x.append(state[3:8].copy());positions.append(state[:3].copy())
        data_y.append(sim.unmodeled_dynamics(t,state[:3],state[3:6],state[6:8])/sim.m)
        sol = solve_ivp(sim.dynamics,[t,t+OFFLINE_DT_S],state,args=(control,),method="RK45")
        if not sol.success:
            raise RuntimeError(f"Recovery integration failed: {sol.message}")
        state = sol.y[:,-1]
        if not np.isfinite(state).all():
            raise FloatingPointError("Nonfinite recovery state")
    data_x,data_y,positions = np.asarray(data_x),np.asarray(data_y),np.asarray(positions)
    # Fail rather than quietly train a failed recovery. Check the last second,
    # not only a potentially lucky final sample.
    last = max(1,int(round(1./OFFLINE_DT_S)))
    if (not np.isfinite(data_y).all()
            or np.max(np.linalg.norm(data_x[-last:,:3],axis=1)) > 0.1
            or np.max(np.linalg.norm(positions[-last:]-[0.,0.,1.],axis=1)) > 0.1):
        raise RuntimeError("Recovery did not settle back to hover")
    return data_x,data_y


def collect_offline_episodes(mass_kg=1.0, plant=None, dryden_config=DEFAULT_DRYDEN_CONFIG):
    """Collect one 240 s open-loop flight without resetting state or time.

    Mean +Y wind is 0, 2, 4 and 6 m/s for consecutive 60 s intervals.
    By default independent XYZ Dryden velocity is superimposed on that mean.
    Each integration step uses the wind of its interval, including its endpoint.
    """
    if not np.isfinite(mass_kg) or mass_kg <= 0:
        raise ValueError("mass_kg must be positive and finite")
    if plant is not None and not np.isclose(plant.m, mass_kg):
        raise ValueError("Training plant mass must match mass_kg")
    sim = Plant(mass_kg=mass_kg) if plant is None else copy.deepcopy(plant)
    print("Collecting one continuous 240 s flight: 0/2/4/6 m/s, 60 s each", flush=True)
    turbulence = None if dryden_config is None else DrydenWind(dryden_config)
    if turbulence is not None:
        print(f"Adding XYZ Dryden turbulence: {dryden_config.metadata()}", flush=True)
    x, y = collect_offline_data(sim, wind_schedule=TRAIN_WIND_SPEEDS_Y_MPS, dryden_wind=turbulence)
    if (x.shape != (OFFLINE_SAMPLES, INPUT_DIM)
            or y.shape != (OFFLINE_SAMPLES, OUTPUT_DIM)
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise RuntimeError("Invalid continuous-flight training data")
    return x, y, [OFFLINE_SAMPLES]


def sample_task_window(lengths, episode_index, adaptation=25, query=25, segment_index=None, segments=3):
    """Return consecutive adaptation/query inside one continuous flight.

    Optional segment_index stratifies VALID WINDOW STARTS into early/middle/late
    thirds. A task may cross a smooth flight phase change, never an episode reset. Wind transitions inside a flight are allowed.
    Without segment_index, the entire valid start range is sampled as before.
    """
    lengths = np.asarray(lengths)
    if (lengths.ndim != 1 or not np.issubdtype(lengths.dtype, np.integer)
            or np.any(lengths < adaptation + query)
            or not 0 <= episode_index < len(lengths)
            or adaptation < 1 or query < 1):
        raise ValueError("Invalid episode/window lengths")
    offset = int(lengths[:episode_index].sum())
    count = int(lengths[episode_index]) - adaptation - query + 1
    low, high = 0, count
    if segment_index is not None:
        if (not isinstance(segments, (int, np.integer)) or segments < 1
                or not isinstance(segment_index, (int, np.integer))
                or not 0 <= segment_index < segments or count < segments):
            raise ValueError("Invalid temporal window stratum")
        low = int(segment_index) * count // int(segments)
        high = (int(segment_index) + 1) * count // int(segments)
    start = offset + np.random.randint(low, high)
    return start, start + adaptation, start + adaptation + query


def train_ssml(
    data_x,
    data_y,
    weights_path=WEIGHTS_PATH,
    epochs=DEFAULT_EPOCHS,
    mass_kg=1.0,
    episode_lengths=None,
    wind_speeds_y_mps=None,
    drag_coefficients_body=DRAG_COEFFICIENTS_BODY,
    dryden_config=DEFAULT_DRYDEN_CONFIG,
):
    """Train tasks from the continuous flight; windows may cross a wind transition."""
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive integer")

    print("Training SSML...")
    model = AccelerationSSMLNet()

    Ha = 25
    Ht = 25
    alpha = 0.05
    beta = 0.01
    lambda_dir = 0.5
    lambda_norm = 0.05

    N = len(data_x)
    if (np.shape(data_x) != (N, INPUT_DIM)
            or np.shape(data_y) != (N, OUTPUT_DIM)
            or N < Ha + Ht + 2
            or not np.isfinite(data_x).all()
            or not np.isfinite(data_y).all()):
        raise ValueError("Need at least 52 finite (5-input, 3-acceleration) samples")
    if episode_lengths is None:
        raise ValueError(f"Pass episode_lengths={list(TRAIN_EPISODE_LENGTHS)}; episode boundaries are required")
    lengths = np.asarray(episode_lengths)
    if (lengths.ndim != 1 or len(lengths) == 0
            or not np.issubdtype(lengths.dtype, np.integer)
            or np.any(lengths < Ha + Ht + 2) or lengths.sum() != N):
        raise ValueError("Episode lengths must be integers >= 52 and sum to sample count")
    if lengths.tolist() != list(TRAIN_EPISODE_LENGTHS):
        raise ValueError(f"Expected episode lengths {TRAIN_EPISODE_LENGTHS}")
    if wind_speeds_y_mps is None and len(lengths) != 1:
        raise ValueError("Multiple rollouts require wind_speeds_y_mps metadata")
    if wind_speeds_y_mps is not None:
        winds = np.asarray(wind_speeds_y_mps, dtype=float)
        if (winds.shape != (len(TRAIN_WIND_SPEEDS_Y_MPS),) or not np.isfinite(winds).all()
                or np.any(winds < 0)):
            raise ValueError("Provide the four finite nonnegative scheduled wind speeds")
        wind_speeds_y_mps = winds.tolist()
        if wind_speeds_y_mps != list(TRAIN_EPISODE_WINDS_Y_MPS):
            raise ValueError("Training wind metadata must match the continuous flight wind schedule")
    drag_coefficients_body = Plant(mass_kg=mass_kg,
        drag_coefficients_body=drag_coefficients_body).drag_coefficients_body.tolist()
    # Validate mass before starting the training or writing a checkpoint.
    force_model = SSMLNet(mass_kg, model)
    force_model.training_wind_speeds_y_mps = (
        list(TRAIN_EPISODE_WINDS_Y_MPS)
        if wind_speeds_y_mps is None
        else wind_speeds_y_mps
    )
    force_model.training_turbulence = None if dryden_config is None else dryden_config.metadata()
    optimizer = optim.SGD(model.parameters(), lr=beta)

    X_tensor = torch.tensor(data_x, dtype=torch.float32)
    Y_tensor = torch.tensor(data_y, dtype=torch.float32)

    if TRAINING_LOSS not in ("lqr", "mse"):
        raise ValueError("TRAINING_LOSS must be lqr or mse")
    weight = None
    if TRAINING_LOSS == "lqr":
        weight = Y_tensor.new_tensor(3 * LQR_W / np.trace(LQR_W))
    print(f"Offline acceleration loss: {TRAINING_LOSS}")

    for epoch in range(epochs):
        epoch_loss = 0.0
        optimizer.zero_grad()

        num_tasks = 3 * len(lengths)

        for task_index in range(num_tasks):
            # Equal tasks per wind/flight: one early, one middle and one late.
            # Fast weights below are recomputed from the shared model for EACH
            # task; adapted weights are never carried into another flight/wind.
            episode_index = task_index % len(lengths)
            segment_index = task_index // len(lengths)
            start_idx, split_idx, end_idx = sample_task_window(
                lengths, episode_index, Ha, Ht, segment_index=segment_index, segments=3)
            X_a, Y_a = X_tensor[start_idx:split_idx], Y_tensor[start_idx:split_idx]
            X_t, Y_t = X_tensor[split_idx:end_idx], Y_tensor[split_idx:end_idx]

            pred_a = model(X_a)
            loss_a = acceleration_loss(pred_a, Y_a, weight)

            inner_grads = torch.autograd.grad(
                loss_a,
                model.parameters(),
                create_graph=False,
            )

            fast_weights = [
                p - alpha * g.detach()
                for p, g in zip(
                    model.parameters(), inner_grads
                )
            ]

            def inner_forward(x, weights):
                h1 = torch.nn.functional.relu(
                    torch.nn.functional.linear(
                        x, weights[0], weights[1]
                    )
                )
                h2 = torch.nn.functional.relu(
                    torch.nn.functional.linear(
                        h1, weights[2], weights[3]
                    )
                )
                h3 = torch.nn.functional.relu(
                    torch.nn.functional.linear(
                        h2, weights[4], weights[5]
                    )
                )
                return torch.nn.functional.linear(
                    h3, weights[6], weights[7]
                )

            pred_t = inner_forward(X_t, fast_weights)
            loss_t_adapt = acceleration_loss(pred_t, Y_t, weight)

            pred_t_dir = model(X_t)
            loss_t_dir = acceleration_loss(pred_t_dir, Y_t, weight)

            meta_loss = (
                loss_t_adapt + lambda_dir * loss_t_dir
            ) / num_tasks

            meta_loss.backward()
            epoch_loss += meta_loss.item()

        for p in model.parameters():
            if p.grad is not None:
                p.grad += 2 * lambda_norm * p.data

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1.0
        )

        optimizer.step()
        spectral_normalization_clip(model)

        if epoch % 5 == 0:
            print(
                f"Epoch {epoch}/{epochs}, "
                f"Loss: {epoch_loss:.4f}"
            )

    print("Pre-training Complete.")
    Path(weights_path).parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "format": LEGACY_CHECKPOINT_FORMAT if dryden_config is None else CHECKPOINT_FORMAT,
        "training_turbulence": force_model.training_turbulence,
        "epochs": epochs,
        "training_loss": TRAINING_LOSS,
        "normalized_loss_weight": weight.tolist() if weight is not None else None,
        "drag_coefficients_body": drag_coefficients_body,
        "wind_speeds_y_mps": force_model.training_wind_speeds_y_mps,
        "episode_lengths": lengths.tolist(),
        "episode_kinds": list(TRAIN_EPISODE_KINDS),
        "episode_ids": list(TRAIN_EPISODE_IDS),
        "window_sampling": "three_strata_per_episode",
        "adaptation_samples": Ha,
        "query_samples": Ht,
        "dt_s": OFFLINE_DT_S,
        "mass_kg": float(mass_kg),
        "state_dict": model.state_dict(),
    }
    torch.save(checkpoint, weights_path)
    print(f"Weights saved to {weights_path}")

    return force_model


def get_or_train_model(
    weights_path=WEIGHTS_PATH,
    epochs=DEFAULT_EPOCHS,
    force_retrain=False,
    mass_kg=1.0,
    plant=None,
    dryden_config=DEFAULT_DRYDEN_CONFIG,
):
    """Load matching weights or collect the continuous 240 s flight.

    Older single-wind checkpoints require explicit retraining.
    """
    model = SSMLNet(mass_kg)
    if os.path.exists(weights_path) and not force_retrain:
        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict):
            raise ValueError("Unsupported SSML checkpoint")
        checkpoint_format = checkpoint.get("format")
        expected_format = LEGACY_CHECKPOINT_FORMAT if dryden_config is None else CHECKPOINT_FORMAT
        expected_turbulence = None if dryden_config is None else dryden_config.metadata()
        if checkpoint_format == expected_format:
            if checkpoint.get("training_turbulence") != expected_turbulence:
                raise ValueError("Checkpoint Dryden parameters differ from requested training; retrain")
            expected_drag = (plant.drag_coefficients_body if plant is not None
                             else np.asarray(DRAG_COEFFICIENTS_BODY))
            saved_drag = np.asarray(checkpoint.get("drag_coefficients_body"), dtype=float)
            if saved_drag.shape != (3,) or not np.array_equal(saved_drag, expected_drag):
                raise ValueError("Checkpoint drag coefficients differ from current Plant; retrain")
            winds = checkpoint.get("wind_speeds_y_mps")
            if winds != list(TRAIN_EPISODE_WINDS_Y_MPS):
                raise ValueError("Checkpoint wind/episode metadata differs from current configuration; retrain")
            lengths = np.asarray(checkpoint.get("episode_lengths"))
            if (lengths.shape != (len(TRAIN_EPISODE_LENGTHS),)
                    or not np.issubdtype(lengths.dtype, np.integer)
                    or lengths.tolist() != list(TRAIN_EPISODE_LENGTHS)
                    or checkpoint.get("episode_kinds") != list(TRAIN_EPISODE_KINDS)
                    or checkpoint.get("episode_ids") != list(TRAIN_EPISODE_IDS)
                    or checkpoint.get("window_sampling") != "three_strata_per_episode"
                    or checkpoint.get("adaptation_samples") != 25
                    or checkpoint.get("query_samples") != 25
                    or checkpoint.get("dt_s") != OFFLINE_DT_S):
                raise ValueError("Invalid continuous-flight/window metadata; retrain this checkpoint")
        else:
            raise ValueError("Unsupported SSML checkpoint; use force_retrain=True")
        model.acceleration_model.load_state_dict(checkpoint["state_dict"])
        model.training_wind_speeds_y_mps = winds
        model.training_turbulence = expected_turbulence
        print(f"Loaded offline weights from {weights_path}; training winds {winds} m/s")
        return model
    data_x, data_y, lengths = collect_offline_episodes(mass_kg, plant, dryden_config)
    return train_ssml(
        data_x, data_y, weights_path, epochs, mass_kg,
        episode_lengths=lengths,
        dryden_config=dryden_config,
        wind_speeds_y_mps=TRAIN_EPISODE_WINDS_Y_MPS,
        drag_coefficients_body=(plant.drag_coefficients_body if plant is not None
                                else DRAG_COEFFICIENTS_BODY),
    )


def flatten_params(model):
    return torch.cat([
        p.flatten() for p in model.parameters()
    ])


def assign_params(model, flat_params):
    idx = 0

    for p in model.parameters():
        numel = p.numel()

        p.data.copy_(
            flat_params[idx:idx + numel].view_as(p)
        )
        idx += numel


def compute_jacobian(model, x_in):
    model.eval()

    x_tensor = torch.tensor(
        x_in, dtype=torch.float32
    ).unsqueeze(0)

    J_list = []

    for i in range(OUTPUT_DIM):
        model.zero_grad()

        out = model(x_tensor)[0, i]
        out.backward(retain_graph=True)

        grad_flat = torch.cat([
            p.grad.flatten()
            for p in model.parameters()
        ])
        J_list.append(grad_flat)

    return torch.stack(J_list)


class OnlineSSMLAdapter:
    """Update the acceleration network from one measured transition.

    nominal_next_state must be computed with zero disturbance and the exact
    applied actuator command, including feedback and command saturation.
    All learning errors use m/s^2. The public NN output remains force in N.
    """

    def __init__(self, model, gamma=0.1, regularization=0.1,
                 damping_relative=1e-3, damping_floor=1e-6):
        if (not np.isfinite(gamma) or not 0 <= gamma <= 1
                or not np.isfinite(regularization) or regularization < 0):
            raise ValueError("gamma must be in [0, 1]; regularization must be nonnegative")
        if (not np.isfinite(damping_relative) or damping_relative <= 0
                or not np.isfinite(damping_floor) or damping_floor <= 0):
            raise ValueError("Damping relative scale and floor must be positive and finite")
        self.model = model
        # Online adaptation uses every layer, including previously frozen models.
        model.acceleration_model.requires_grad_(True)
        self.gamma = float(gamma)  # Per-update gain, not a continuous-time rate.
        self.damping_relative = float(damping_relative)
        self.damping_floor = float(damping_floor)
        self.regularization = float(regularization)
        self.initial_parameters = flatten_params(
            model.acceleration_model
        ).detach().clone()

    def update(self, state, next_state, nominal_next_state, dt):
        states = np.asarray([state, next_state, nominal_next_state], dtype=float)
        if states.shape != (3, 8) or not np.isfinite(states).all():
            raise ValueError("Online learning requires three finite length-8 states")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        measured_acceleration = (states[1, 3:6] - states[0, 3:6]) / dt
        nominal_acceleration = (states[2, 3:6] - states[0, 3:6]) / dt
        disturbance_acceleration = measured_acceleration - nominal_acceleration
        force_before = self.model.predict_force(states[0])
        error_acceleration = disturbance_acceleration - force_before / self.model.mass_kg
        network = self.model.acceleration_model
        parameters = flatten_params(network).detach().clone()
        damping_mu = 0.0
        if self.gamma > 0:
            jacobian = compute_jacobian(network, states[0, 3:8]).detach()
            error = torch.tensor(error_acceleration, dtype=parameters.dtype)
            # Solve only a 3x3 system; do not form an inverse or a PxP matrix.
            gram = jacobian @ jacobian.T
            damping_mu = max(
                self.damping_floor,
                self.damping_relative * torch.trace(gram).item() / OUTPUT_DIM,
            )
            system = gram + damping_mu * torch.eye(
                OUTPUT_DIM, dtype=gram.dtype, device=gram.device,
            )
            q = torch.linalg.solve(system, error)
            data_step = self.gamma * (jacobian.T @ q)
            # Preserve the existing continuous-time pull to offline initialization.
            # dt applies to this regularizer only, never to the normalized data step.
            candidate = (parameters + data_step
                         - dt * self.regularization * (parameters - self.initial_parameters))
            if not torch.isfinite(candidate).all():
                raise FloatingPointError("Nonfinite online SSML update")
            with torch.no_grad():
                assign_params(network, candidate)
                spectral_normalization_clip(network)
        force_after = self.model.predict_force(states[0])
        parameter_change = torch.linalg.vector_norm(
            flatten_params(network).detach() - parameters
        ).item()
        return {
            "measured_force_N": self.model.mass_kg * disturbance_acceleration,
            "force_before_N": force_before,
            "force_after_N": force_after,
            "error_acceleration": error_acceleration,
            "parameter_change_norm": parameter_change,
            "damping_mu": damping_mu,
        }
