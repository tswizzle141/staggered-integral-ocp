"""Nonlinear MPC with online SSML adaptation and LQR innovation feedback."""
from __future__ import annotations
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/fixed-tube-matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/fixed-tube-cache")
import argparse
import copy
import csv
import json
import hashlib
import platform
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable
import casadi as ca
from ssml_force import DEFAULT_EPOCHS, WEIGHTS_PATH, Plant, get_or_train_model, OnlineSSMLAdapter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_discrete_are, solve
from scipy.optimize import root

DT = 0.05
FAST_TICKS = 10
FAST_DT = DT / FAST_TICKS
SHAPES = ("hover", "line", "sine", "circle", "ellipse", "infinity")
U_MIN = np.array([-5., -5., 0.])
U_MAX = np.array([5., 5., 30.])
STATE_MIN = np.array([-20., -20., .8, -2., -2., -1., -.6, -.6])
STATE_MAX = np.array([20., 20., 1.2, 2., 2., 1., .6, .6])

@dataclass(frozen=True)
class Config:
    # Retain physical limits; use MPC position weights 20, 20, 30.
    horizontal_position_limit: float = 60.
    altitude_bounds: tuple = (-10., 20.)
    vertical_speed_limit: float = 15.
    body_rate_limit: float = 20.
    horizontal_speed_limit: float = 15.
    thrust_limit: float = 30.
    input_norm_limit: float = 70.
    angle_limit: float = 2.5
    horizon: int = 10
    trajectory: str = "hover"
    mass_kg: float = 1.0
    wind_y_mps: float = 5.
    radius: float = 1.
    line_length: float = 6.
    sine_amplitude: float = .5
    ellipse_a: float = 2.
    ellipse_b: float = 1.
    flight_seconds: float = 20.
    seed: int = 6886
    solver_max_iter: int = 200
    residual_feedback: bool = True
    gain_mode: str = "both"
    gust: bool = False
    wind_profile: str = "constant"
    shear_center_x_m: float = 4.
    shear_center_y_m: float | None = None
    shear_axis: str = "x"
    line_axis: str = "x"
    shear_width_m: float = 1.
    line_speed_mps: float | None = None
    online_learning: bool = True
    online_gamma: float = 0.1  # Per-update normalized gain; no extra dt multiplier.
    online_damping_relative: float = 1e-3
    online_damping_floor: float = 1e-6
    online_regularization: float = 0.1
    event_scale: float = 1.0
    ancillary_feedback: bool = True
    # LQR ancillary weights; these do not change the MPC objective.
    # State order: [x, y, z, vx, vy, vz, roll, pitch].
    # Input order: [roll_rate, pitch_rate, thrust_N].
    lqr_state_weights: tuple = (60., 60., 80., 2., 2., 2., 5., 5.)
    lqr_input_weights: tuple = (0.15, 0.15, 0.1)
    @property
    def steps(self):
        return round(self.flight_seconds / DT)

class MPCModel:
    """Physical limits and cost weights for the nonlinear MPC."""
    def __init__(self, cfg):
        self.state_min, self.state_max = STATE_MIN.copy(), STATE_MAX.copy()
        self.state_min[:2] = -cfg.horizontal_position_limit
        self.state_max[:2] = cfg.horizontal_position_limit
        self.state_min[2], self.state_max[2] = cfg.altitude_bounds
        self.state_min[5] = -cfg.vertical_speed_limit
        self.state_max[5] = cfg.vertical_speed_limit
        self.input_min, self.input_max = U_MIN.copy(), U_MAX.copy()
        self.input_min[:2] = -cfg.body_rate_limit
        self.input_max[:2] = cfg.body_rate_limit
        self.input_max[2] = cfg.thrust_limit
        self.input_norm_limit = cfg.input_norm_limit
        self.state_min[3:5] = -cfg.horizontal_speed_limit
        self.state_max[3:5] = cfg.horizontal_speed_limit
        self.state_min[-2:] = -np.inf #-cfg.angle_limit
        self.state_max[-2:] = np.inf #cfg.angle_limit
        self.Q = np.diag([20., 20., 30., 2., 2., 2., 0., 0.])
        self.R = np.diag([0.15, 0.15, 0.1])
        self.terminal_weight = self.Q.copy() #np.diag([75., 75., 75., 50., 50., 50., 0.,  0.,]) #self.Q.copy()


def make_nonlinear_thrust_step(mass_kg, dt=DT):
    """Integrate thrust and estimated world-frame disturbance force by RK4."""
    state = ca.SX.sym("x", 8)
    control = ca.SX.sym("u", 3)
    force = ca.SX.sym("force_N", 3)

    def rhs(x):
        roll, pitch = x[6], x[7]
        thrust = control[2] / mass_kg
        return ca.vertcat(
            x[3:6],
            thrust * ca.sin(pitch) + force[0] / mass_kg,
            -thrust * ca.cos(pitch) * ca.sin(roll) + force[1] / mass_kg,
            thrust * ca.cos(pitch) * ca.cos(roll) - 9.81 + force[2] / mass_kg,
            control[:2],
        )

    k1 = rhs(state)
    k2 = rhs(state + 0.5 * dt * k1)
    k3 = rhs(state + 0.5 * dt * k2)
    k4 = rhs(state + dt * k3)
    next_state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return ca.Function("nonlinear_thrust_step", [state, control, force], [next_state])



def horizontal_axis_index(axis):
    if axis not in ('x', 'y'):
        raise ValueError("Axis must be x or y")
    return 0 if axis == 'x' else 1


def active_shear_center(cfg):
    return cfg.shear_center_y_m if cfg.shear_axis == 'y' else cfg.shear_center_x_m


def shear_wind_velocity(position, target_mps, center_m, width_m, axis='x'):
    """Spatial +Y wind; smoothstep along the selected position coordinate."""
    if not np.isfinite(width_m) or width_m <= 0:
        raise ValueError("Shear width must be positive and finite")
    phase = np.clip((np.asarray(position)[horizontal_axis_index(axis)] - center_m) / width_m + 0.5, 0., 1.)
    return np.array([0., target_mps * phase**2 * (3. - 2. * phase), 0.])


def wind_description(cfg):
    if cfg.wind_profile == "shear":
        return (f"spatial +Y wind 0 -> {cfg.wind_y_mps:g} m/s, "
                f"{cfg.shear_axis}={active_shear_center(cfg):g} +/- {cfg.shear_width_m / 2:g} m")
    if cfg.gust:
        return f"time gust 0 -> {cfg.wind_y_mps:g} m/s at 8.0-8.1 s"
    return f"constant +Y wind {cfg.wind_y_mps:g} m/s"


def reference(t, cfg):
    if cfg.trajectory == "line" and cfg.line_speed_mps is not None:
        # Already in level flight at t=0; no start/stop manoeuvre in this case.
        state = np.zeros(8)
        axis = horizontal_axis_index(cfg.line_axis)
        state[axis], state[2], state[axis+3] = cfg.line_speed_mps * t, 1., cfg.line_speed_mps
        return state, np.zeros(3)
    if getattr(cfg, "trajectory", "hover") == "hover":
        state = np.zeros(8)
        state[2] = 1.0  # giữ vị trí (0, 0, 1) m
        return state, np.zeros(3)

    a = np.clip(t / cfg.flight_seconds, 0.0, 1.0)
    s = 10 * a**3 - 15 * a**4 + 6 * a**5
    ds = (30 * a**2 - 60 * a**3 + 30 * a**4) / cfg.flight_seconds
    dds = (60 * a - 180 * a**2 + 120 * a**3) / cfg.flight_seconds**2

    if t >= cfg.flight_seconds:
        ds = dds = 0.0

    th, w, wd = 2 * np.pi * s, 2 * np.pi * ds, 2 * np.pi * dds
    x, acc = np.zeros(8), np.zeros(3)
    x[2] = 1.0

    if getattr(cfg, "trajectory", "hover") in ("line", "sine"):
        x[0] = cfg.line_length * s
        x[3] = cfg.line_length * ds
        acc[0] = cfg.line_length * dds

        if getattr(cfg, "trajectory", "hover") == "sine":
            r = cfg.sine_amplitude
            x[1] = r * np.sin(th)
            x[4] = r * np.cos(th) * w
            acc[1] = r * (-np.sin(th) * w * w + np.cos(th) * wd)

    elif getattr(cfg, "trajectory", "hover") == "infinity":
        x[0], x[1] = 2 * np.sin(th), 0.75 * np.sin(2 * th)
        x[3], x[4] = 2 * np.cos(th) * w, 1.5 * np.cos(2 * th) * w
        acc[0] = 2 * (-np.sin(th) * w * w + np.cos(th) * wd)
        acc[1] = 1.5 * (-2 * np.sin(2 * th) * w * w + np.cos(2 * th) * wd)

    else:
        rx, ry = (
            (cfg.radius, cfg.radius)
            if getattr(cfg, "trajectory", "hover") == "circle"
            else (cfg.ellipse_a, cfg.ellipse_b)
        )
        x[0], x[1] = rx * (1 - np.cos(th)), ry * np.sin(th)
        x[3], x[4] = rx * np.sin(th) * w, ry * np.cos(th) * w
        acc[0] = rx * (np.cos(th) * w * w + np.sin(th) * wd)
        acc[1] = ry * (-np.sin(th) * w * w + np.cos(th) * wd)

    if cfg.trajectory == 'line' and cfg.line_axis == 'y':
        x[[0, 1]] = x[[1, 0]]
        x[[3, 4]] = x[[4, 3]]
        acc[[0, 1]] = acc[[1, 0]]
    return x, acc

def nearest_points_on_path(positions, path_points):
    """Project each XYZ position onto the nearest segment of a finite 3D polyline.

    This geometric measure ignores reference timing, direction and lap progress.
    Repeated vertices (including the hover path) are treated as points.
    """
    positions = np.asarray(positions, dtype=float)
    path_points = np.asarray(path_points, dtype=float)
    for values in (positions, path_points):
        if (values.ndim != 2 or values.shape[1] != 3
                or len(values) == 0 or not np.isfinite(values).all()):
            raise ValueError('Expected nonempty, finite XYZ arrays with shape (N, 3)')
    if len(path_points) == 1:
        return np.repeat(path_points, len(positions), axis=0)
    starts = path_points[:-1]
    segments = np.diff(path_points, axis=0)
    length_sq = np.einsum('ij,ij->i', segments, segments)
    nearest = np.empty_like(positions)
    for i, point in enumerate(positions):
        numerators = np.einsum('ij,ij->i', point - starts, segments)
        fractions = np.divide(numerators, length_sq,
                              out=np.zeros_like(numerators), where=length_sq > 0)
        projections = starts + np.clip(fractions, 0., 1.)[:, None] * segments
        delta = projections - point
        nearest[i] = projections[np.argmin(np.einsum('ij,ij->i', delta, delta))]
    return nearest


def geometric_path_errors(positions, cfg):
    """Use the entire intended path, not only its time-aligned target points.

    Curved paths are approximated with a dense polyline (at least 10,001
    vertices). Distance is to segments, not just to sampled vertices.
    """
    count = 1 if cfg.trajectory == 'hover' else max(10001, cfg.steps * 10 + 1)
    path_times = np.linspace(0., cfg.flight_seconds, count)
    path_points = np.array([reference(t, cfg)[0][:3] for t in path_times])
    nearest = nearest_points_on_path(positions, path_points)
    return positions - nearest, nearest, path_points


def design_lqr_feedback(cfg, ssml_model):
    """Design a fixed discrete-time LQR at the offline learned hover trim.

    Same design as the previous LQR-on-innovation benchmark. The trim uses
    only the supplied SSML model, never true plant drag/wind. Force is held
    constant when differentiating the RK4 predictor, just as in the MPC.
    Return the POSITIVE convention K: delta_u = -K @ (actual - predicted).
    Design once before online adaptation; do not recompute every solve.
    """
    step = make_nonlinear_thrust_step(cfg.mass_kg, FAST_DT)
    trim_state = np.array([0., 0., 1., 0., 0., 0., 0., 0.])

    def trim_residual(variables):
        trial = trim_state.copy()
        trial[6:8] = variables[:2]
        control = np.array([0., 0., variables[2]])
        next_state = np.asarray(
            step(trial, control, ssml_model.predict_force(trial))
        ).reshape(8)
        return (next_state - trial)[3:6] / DT

    solution = root(trim_residual, [0., 0., cfg.mass_kg * 9.81], tol=1e-7)
    if (not np.isfinite(solution.x).all()
            or np.linalg.norm(trim_residual(solution.x)) > 1e-6):
        raise RuntimeError("Unable to find the SSML hover trim for LQR")
    trim_state[6:8] = solution.x[:2]
    trim_input = np.array([0., 0., solution.x[2]])
    if trim_input[2] <= 0.:
        raise RuntimeError("LQR hover trim must have positive thrust")
    trim_force = np.asarray(ssml_model.predict_force(trim_state), dtype=float)

    state = ca.SX.sym("lqr_state", 8)
    control = ca.SX.sym("lqr_control", 3)
    force = ca.SX.sym("lqr_force", 3)
    next_state = step(state, control, force)
    linearize = ca.Function(
        "lqr_linearization", [state, control, force],
        [ca.jacobian(next_state, state), ca.jacobian(next_state, control)],
    )
    A, B = [np.asarray(value, dtype=float) for value in
            linearize(trim_state, trim_input, trim_force)]
    q = np.asarray(cfg.lqr_state_weights, dtype=float)
    r = np.asarray(cfg.lqr_input_weights, dtype=float)
    if (q.shape != (8,) or r.shape != (3,) or not np.isfinite(q).all()
            or not np.isfinite(r).all() or np.any(q <= 0.) or np.any(r <= 0.)):
        raise ValueError("LQR requires 8 positive Q weights and 3 positive R weights")
    Q, R = np.diag(q), np.diag(r)
    if cfg.gain_mode in ("feedback", "force", "both"):
        Q[3:6, 3:6] *= 1.0
    P = solve_discrete_are(A, B, Q, R)
    K = solve(R + B.T @ P @ B, B.T @ P @ A, assume_a="pos")
    spectral_radius = float(np.max(np.abs(np.linalg.eigvals(A - B @ K))))
    if not np.isfinite(K).all() or not spectral_radius < 1.:
        raise RuntimeError("The designed LQR does not stabilize the linearized model")
    return {
        "gain": K, "P": P,
        "linearize": linearize,
        "Q": Q,
        "R": R,
        "trim_state": trim_state,
        "trim_input": trim_input,
        "closed_loop_spectral_radius": spectral_radius,
    }


class NominalMPC:
    """Receding-horizon nonlinear MPC initialized from the measured state."""
    def __init__(self, model, cfg, ssml_model=None):
        self.model, self.cfg = model, cfg
        self.last_point = None
        self.update_times = []
        self.lqr_design = None
        if cfg.ancillary_feedback:
            if ssml_model is None:
                raise ValueError("Pass the offline SSML model to design ancillary LQR")
            self.lqr_design = design_lqr_feedback(cfg, ssml_model)
        self.thrust_step = make_nonlinear_thrust_step(cfg.mass_kg)
        n = cfg.horizon
        op = ca.Opti()
        self.z, self.v = op.variable(8, n + 1), op.variable(3, n)
        self.initial_state = op.parameter(8)
        self.force_N = op.parameter(3)
        self.ref = op.parameter(8, n + 1)
        z, v = self.z, self.v
        op.subject_to(z[:, 0] == self.initial_state)
        cost = 0.
        for j in range(n):
            op.subject_to(z[:, j+1] == self.thrust_step(z[:, j], v[:, j], self.force_N))
            op.subject_to(op.bounded(model.input_min,
                                     v[:, j], model.input_max))
            op.subject_to(ca.sumsqr(v[:, j]) <=
                          model.input_norm_limit ** 2)

            error = z[:, j] - self.ref[:, j]

            # Vận tốc: so với 0, thay vì vận tốc tham chiếu
            stage_error = ca.vertcat(
                error[:3],       # vị trí vẫn so với tham chiếu
                z[3:6, j],       # vận tốc thực dự đoán: vx, vy, vz
                error[6:8],      # góc vẫn so với tham chiếu
            )

            cost += (
                ca.mtimes([stage_error.T, model.Q, stage_error])
                + ca.mtimes([v[:, j].T, model.R, v[:, j]])
            )
            
            op.subject_to(op.bounded(model.state_min, z[:, j],
                                     model.state_max))
        error = z[:, n] - self.ref[:, n]
        op.minimize(cost + ca.mtimes([error.T, model.terminal_weight, error]))
        op.solver("ipopt", {"expand": True, "print_time": False},
                  {"print_level": 0, "sb": "yes", "tol": 1e-8, "max_iter": cfg.solver_max_iter})
        self.op, self.previous = op, None
        self.predicted_state = None

    def reference_state(self, t):
        state, acceleration = reference(t, self.cfg)
        state[6], state[7] = -acceleration[1] / 9.81, acceleration[0] / 9.81
        return state

    def solve(self, actual, t, force_N):
        force_N = np.asarray(force_N, dtype=float)
        if force_N.shape != (3,) or not np.isfinite(force_N).all():
            raise ValueError("force_N must be a finite length-3 vector")
        self.op.set_value(self.force_N, force_N)
        n = self.cfg.horizon
        self.op.set_value(self.initial_state, actual)
        self.op.set_value(self.ref, np.column_stack([self.reference_state(t+j*DT) for j in range(n+1)]))
        if self.previous is not None:
            z, v = self.previous
            self.op.set_initial(self.z, np.column_stack([z[:, 1:], z[:, -1]]))
            self.op.set_initial(self.v, np.column_stack([v[:, 1:], v[:, -1]]))
        tick = time.perf_counter()
        solution = self.op.solve()
        elapsed = time.perf_counter() - tick
        self.previous = solution.value(self.z), solution.value(self.v)
        self.nominal_input = self.previous[1][:, 0].copy()
        self.nominal_state = self.previous[0][:, 0].copy()
        return elapsed

    def fast_command(self, actual):
        self.prediction_error = self.nominal_state - actual
        if self.cfg.ancillary_feedback and self.cfg.gain_mode != "force":
            self.requested_feedback = self.lqr_design["gain"] @ self.prediction_error
        else:
            self.requested_feedback = np.zeros(3)
        command = np.clip(
            self.nominal_input + self.requested_feedback,
            self.model.input_min, self.model.input_max,
        )
        command_norm = np.linalg.norm(command)
        if command_norm > self.model.input_norm_limit:
            command *= self.model.input_norm_limit / command_norm
        self.applied_feedback = command - self.nominal_input
        return command

def run(cfg, noise_enabled, destination, initial_drop=0., ssml_model=None):
    if ssml_model is None or not np.isclose(ssml_model.mass_kg, cfg.mass_kg):
        raise ValueError("Pass an SSML force model with the configured drone mass")
    destination.mkdir(parents=True, exist_ok=True)
    # Each trajectory starts from the same offline initialization.
    ssml_model = copy.deepcopy(ssml_model)
    online = OnlineSSMLAdapter(
        ssml_model,
        gamma=cfg.online_gamma if cfg.online_learning else 0.0,
        regularization=cfg.online_regularization,
        damping_relative=cfg.online_damping_relative,
        damping_floor=cfg.online_damping_floor,
    )
    model = MPCModel(cfg)
    controller = NominalMPC(model, cfg, ssml_model=ssml_model)
    samples = np.random.default_rng(cfg.seed).uniform(-1., 1., (cfg.steps+3, 3)) * np.array([.02, .02, .01])
    if not noise_enabled:
        samples[:] = 0.
    def noise(t):
        f = np.clip(t / DT, 0., len(samples)-1.)
        i = min(int(np.floor(f)), len(samples)-2)
        return (1-(f-i))*samples[i] + (f-i)*samples[i+1]
    plant = Plant(noise_source=noise, wind_y_mps=cfg.wind_y_mps, mass_kg=cfg.mass_kg)
    x = controller.reference_state(0.)
    x[2] -= initial_drop
    states, inputs, nominal_inputs, timings = [x.copy()], [], [], []
    force_rows = []
    observer_rows = []
    lateral_axis = 1 - horizontal_axis_index(cfg.line_axis) if cfg.trajectory == 'line' else 1
    online_rows, feedback_rows = [], []
    fast_step = make_nonlinear_thrust_step(cfg.mass_kg, FAST_DT)
    zero_force = np.zeros(3)
    if cfg.wind_profile == "shear":
        plant.wind_velocity = lambda t, position: shear_wind_velocity(
            position, cfg.wind_y_mps, active_shear_center(cfg), cfg.shear_width_m, cfg.shear_axis)
    elif cfg.gust:
        def wind_velocity(t, position):
            phase = np.clip((t - 8.) / .1, 0., 1.)
            return np.array([0., cfg.wind_y_mps * phase**2 * (3. - 2. * phase), 0.])
        plant.wind_velocity = wind_velocity

    observer_enabled = (cfg.residual_feedback and cfg.ancillary_feedback
                        and cfg.gain_mode != "feedback")
    estimated_force = np.asarray(ssml_model.predict_force(x), dtype=float).copy()
    beta = 0.2
    if observer_enabled:
        state_symbol = ca.SX.sym("state", 8)
        input_symbol = ca.SX.sym("input", 3)
        force_symbol = ca.SX.sym("force", 3)
        next_state = fast_step(state_symbol, input_symbol, force_symbol)
        jacobian = ca.Function("fast_jacobian", [state_symbol, input_symbol, force_symbol],
                               [ca.jacobian(next_state, input_symbol),
                                ca.jacobian(next_state, force_symbol)])
        P = controller.lqr_design["P"]
        R = controller.lqr_design["R"]
    peak_y = 0.0
    fast_times = []
    loop_start = time.perf_counter()
    for k in range(cfg.steps):
        t = k * DT
        force_N = ssml_model.predict_force(x)
        true_force_N = plant.unmodeled_dynamics(t, x[:3], x[3:6], x[6:8])
        force_rows.append([t, *force_N, *true_force_N])
        # Hold the current estimate over the horizon, as in the SI-OCP baseline.
        elapsed = controller.solve(x, t, force_N)
        if observer_enabled and cfg.gain_mode in ("force", "both"):
            # Frozen nominal dynamics; sum the linear cost terms for ten
            # future intervals under a constant residual force forecast.
            A, B = (np.asarray(v) for v in controller.lqr_design["linearize"](
                controller.nominal_state, controller.nominal_input, force_N))
            _, force_jacobian = jacobian(controller.nominal_state, controller.nominal_input, force_N)
            E = np.asarray(force_jacobian)
            terminal = P.copy()
            cross = np.zeros((8, 3))
            for horizon in range(1, FAST_TICKS + 1):
                hessian = R + B.T @ terminal @ B
                gain = np.linalg.solve(hessian, B.T @ terminal @ A)
                disturbance_cost = terminal @ E + cross
                force_gain = np.linalg.solve(hessian, B.T @ disturbance_cost)
                closed_loop = A - B @ gain
                cross = closed_loop.T @ disturbance_cost
                terminal = controller.lqr_design["Q"] + closed_loop.T @ terminal @ closed_loop + gain.T @ R @ gain
        previous_state = x.copy()
        nominal_next_state = x.copy()
        for substep in range(FAST_TICKS):
            fast_time = t + substep * FAST_DT
            started = time.perf_counter()
            u = controller.fast_command(x)
            if observer_enabled:
                residual = estimated_force - force_N
                if cfg.gain_mode in ("force", "both"):
                    correction = -force_gain @ residual
                else:
                    B, E = [np.asarray(value) for value in jacobian(x, u, force_N)]
                    correction = -np.linalg.solve(R + B.T @ P @ B, B.T @ P @ E @ residual)
                controller.requested_feedback += correction
                u = np.clip(u + correction, model.input_min, model.input_max)
                norm = np.linalg.norm(u)
                if norm > model.input_norm_limit:
                    u *= model.input_norm_limit / norm
                controller.applied_feedback = u - controller.nominal_input
                predicted_velocity = np.asarray(fast_step(x, u, zero_force)).reshape(8)[3:6]
            controller.nominal_state = np.asarray(
                fast_step(controller.nominal_state, controller.nominal_input, force_N)
            ).reshape(8)
            fast_times.append(time.perf_counter() - started)
            if not np.isfinite(u).all():
                raise RuntimeError("Nonfinite control")
            inputs.append(u.copy())
            nominal_inputs.append(controller.nominal_input.copy())
            feedback_rows.append([fast_time, *controller.prediction_error,
                                  *controller.requested_feedback, *controller.applied_feedback,
                                  *controller.nominal_state])
            nominal_next_state = np.asarray(fast_step(nominal_next_state, u, zero_force)).reshape(8)
            x = plant.step(x, u, fast_time, FAST_DT)
            if observer_enabled:
                observer_start = time.perf_counter()
                measured_force = cfg.mass_kg * (x[3:6] - predicted_velocity) / FAST_DT
                estimated_force += beta * (measured_force - estimated_force)
                fast_times[-1] += time.perf_counter() - observer_start
            # Diagnostic truth never enters the controller or learning update.
            endpoint_time = fast_time + FAST_DT
            endpoint_force = plant.unmodeled_dynamics(endpoint_time, x[:3], x[3:6], x[6:8])
            observer_rows.append([
                endpoint_time, *x[:3], *plant.wind_velocity(endpoint_time, x[:3]),
                *(estimated_force if observer_enabled else [np.nan] * 3),
                *endpoint_force,
                x[lateral_axis] - controller.reference_state(endpoint_time)[lateral_axis],
            ])
            if cfg.gust and 8.0 <= fast_time + FAST_DT <= 9.1:
                peak_y = max(peak_y, abs(x[1] - controller.reference_state(fast_time + FAST_DT)[1]))
            if (not np.isfinite(x).all() or np.any(x < model.state_min-1e-6)
                    or np.any(x > model.state_max+1e-6)):
                raise RuntimeError("Invalid plant state")
        # Only measured states and the nominal model enter learning.
        # true_force_N above is used exclusively for diagnostic logging.
        update = online.update(previous_state, x, nominal_next_state, DT)
        online_rows.append([
            t, *update["measured_force_N"], *update["force_before_N"],
            *update["force_after_N"], *update["error_acceleration"],
            update["parameter_change_norm"],
        ])
        states.append(x.copy())
        timings.append(elapsed)
    loop_seconds = time.perf_counter() - loop_start
    states = np.asarray(states)
    times = np.arange(cfg.steps+1)*DT
    refs = np.array([controller.reference_state(t) for t in times])
    # Include every flight sample including t=0; no transient trimming.
    errors = states[:, :3]-refs[:, :3]
    # Additional geometry-only metrics; the controller and old errors are unchanged.
    path_errors, nearest_path, path_points = geometric_path_errors(states[:, :3], cfg)
    path_distances = np.linalg.norm(path_errors, axis=1)
    summary = dict(feedback_active=bool(cfg.ancillary_feedback and cfg.gain_mode != "force"),
                   force_compensation_active=bool(observer_enabled), gain_mode=cfg.gain_mode, gust_peak_y_m=peak_y if cfg.gust else None, update_times_s=controller.update_times, position_weights=[20., 20., 30.], input_cost='0.15*p^2 + 0.15*q^2 + 0.1*T^2', control_representation='absolute', trajectory=cfg.trajectory, completed=True, steps=cfg.steps, duration_s=cfg.flight_seconds,
                   wind_mps=[0., cfg.wind_y_mps, 0.], force_noise_enabled=noise_enabled,
                   force_noise_bounds_N=([.02, .02, .01] if noise_enabled else [0., 0., 0.]),
                   seed=cfg.seed, initial_drop_m=initial_drop,
                   rmse_3d_m=float(np.sqrt(np.mean(np.sum(errors**2, axis=1)))),
                   rmse_path_distance_m=float(np.sqrt(np.mean(path_distances**2))),
                   max_path_distance_m=float(np.max(path_distances)),
                   rmse_path_z_m=float(np.sqrt(np.mean(path_errors[:, 2]**2))),
                   path_distance_method='nearest segment of full reference polyline in XYZ',
                   path_reference_vertex_count=len(path_points),
                   rmse_xyz_m=np.sqrt(np.mean(errors**2, axis=0)).tolist(),
                   rmse_z_m=float(np.sqrt(np.mean(errors[:, 2]**2))),
                   max_abs_z_error_m=float(np.max(np.abs(errors[:, 2]))),
                   max_altitude_drop_m=float(max(0., -errors[:, 2].min())),
                   mean_z_error_m=float(np.mean(errors[:, 2])),
                   final_z_m=float(states[-1, 2]),
                   mean_solver_seconds=float(np.mean(timings)))
    for name, durations, period in (("ipopt", timings, DT), ("fast_control", fast_times, FAST_DT)):
        summary[name] = dict(calls=len(durations), simulated_hz=1/period, mean_ms=1000*float(np.mean(durations)), p99_ms=1000*float(np.percentile(durations, 99)), max_ms=1000*max(durations), over_budget=sum(v > period for v in durations), wall_loop_hz=len(durations)/loop_seconds)
    summary.update(
        controller="Multirate MPC + SSML force + ancillary LQR", mass_kg=cfg.mass_kg,
        gust=cfg.gust, observer_beta=beta if observer_enabled else None,
        ancillary_method="residual_observer_lqr" if observer_enabled else "fixed_gain_multirate_lqr" if cfg.ancillary_feedback else "disabled",
        lqr_hover_gain=(controller.lqr_design["gain"].tolist()
                  if controller.lqr_design is not None else None),
        lqr_trim_state=(controller.lqr_design["trim_state"].tolist()
                        if controller.lqr_design is not None else None),
        lqr_trim_input=(controller.lqr_design["trim_input"].tolist()
                        if controller.lqr_design is not None else None),
        lqr_closed_loop_spectral_radius=(
            controller.lqr_design["closed_loop_spectral_radius"]
            if controller.lqr_design is not None else None),
        ssml_output_units="N", force_forecast="current estimate held over horizon",
        online_learning=cfg.online_learning,
        ancillary_feedback=cfg.ancillary_feedback,
        online_update_method="normalized_jacobian_all_layers",
        online_gamma=cfg.online_gamma,
        online_damping_relative=cfg.online_damping_relative,
        online_damping_floor=cfg.online_damping_floor,
        online_regularization=cfg.online_regularization,
        online_updates=sum(row[-1] > 0 for row in online_rows),
        offline_training_wind_y_mps=getattr(ssml_model, "training_wind_speeds_y_mps", None),
    )
    summary.update(
        wind_profile="shear" if cfg.wind_profile == "shear" else "gust" if cfg.gust else "constant",
        shear_axis=cfg.shear_axis,
        line_axis=cfg.line_axis,
        lateral_error_axis='xy'[lateral_axis],
        shear_center_x_m=cfg.shear_center_x_m if cfg.wind_profile == "shear" and cfg.shear_axis == 'x' else None,
        shear_center_y_m=cfg.shear_center_y_m if cfg.wind_profile == "shear" and cfg.shear_axis == 'y' else None,
        shear_width_m=cfg.shear_width_m if cfg.wind_profile == "shear" else None,
        line_speed_mps=cfg.line_speed_mps,
        max_abs_lateral_error_m=float(np.max(np.abs(np.asarray(observer_rows)[:, -1]))),
        rmse_x_m=summary["rmse_xyz_m"][0], rmse_y_m=summary["rmse_xyz_m"][1],
        rmse_sample_count=len(times), rmse_sample_period_s=DT,
        rmse_definition="time-aligned XYZ reference; all samples including t=0; no trimming",
    )
    diagnostics = np.asarray(observer_rows)
    if cfg.wind_profile == "shear":
        start_coordinate = active_shear_center(cfg) - cfg.shear_width_m / 2
        end_coordinate = active_shear_center(cfg) + cfg.shear_width_m / 2
        position_column = 1 + horizontal_axis_index(cfg.shear_axis)
        for label, boundary in (("entry", start_coordinate), ("exit", end_coordinate)):
            crossing = np.flatnonzero(diagnostics[:, position_column] >= boundary)
            summary[f"shear_{label}_time_s"] = float(diagnostics[crossing[0], 0]) if len(crossing) else None
        summary["shear_crossed"] = summary["shear_exit_time_s"] is not None
    with (destination/'observer.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['time_s', 'x_m', 'y_m', 'z_m', 'wind_x_mps', 'wind_y_mps', 'wind_z_mps',
                         'observer_fx_N', 'observer_fy_N', 'observer_fz_N',
                         'true_fx_N', 'true_fy_N', 'true_fz_N', 'lateral_error_m'])
        writer.writerows(observer_rows)
    if cfg.wind_profile == "shear":
        fig, axes = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
        axes[0].plot(diagnostics[:, 0], diagnostics[:, 5], label='actual +Y wind')
        axes[0].set_ylabel('Wind (m/s)')
        axes[1].plot(diagnostics[:, 0], diagnostics[:, 11], label='true Fy (diagnostic)')
        if observer_enabled:
            axes[1].plot(diagnostics[:, 0], diagnostics[:, 8], '--', label='residual observer Fy')
        axes[1].set_ylabel('Force (N)')
        if observer_enabled:
            axes[2].plot(diagnostics[:, 0], diagnostics[:, 8] - diagnostics[:, 11], label='observer Fy - true Fy')
        axes[2].set_ylabel('Force error (N)')
        axes[3].plot(diagnostics[:, 0], diagnostics[:, -1], label=f"Lateral {'XY'[lateral_axis]} tracking error")
        axes[3].set_ylabel('Lateral error (m)'); axes[3].set_xlabel('Time (s)')
        for ax in axes:
            ax.grid(True)
            handles, _ = ax.get_legend_handles_labels()
            if handles:
                ax.legend()
            for key in ('shear_entry_time_s', 'shear_exit_time_s'):
                if summary[key] is not None:
                    ax.axvline(summary[key], color='gray', ls=':')
        fig.suptitle(wind_description(cfg))
        fig.tight_layout(); fig.savefig(destination/'shear_diagnostics.png', dpi=160); plt.close(fig)
    with (destination/'online_learning.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow([
            'time_s', 'measured_fx_N', 'measured_fy_N', 'measured_fz_N',
            'before_fx_N', 'before_fy_N', 'before_fz_N',
            'after_fx_N', 'after_fy_N', 'after_fz_N',
            'error_ax_mps2', 'error_ay_mps2', 'error_az_mps2', 'parameter_change_norm',
        ])
        writer.writerows(online_rows)
    with (destination/'feedback.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow([
            'time_s', *['prediction_error_'+name for name in
                        ('x', 'y', 'z', 'vx', 'vy', 'vz', 'roll', 'pitch')],
            'requested_roll_rate', 'requested_pitch_rate', 'requested_thrust_N',
            'applied_delta_roll_rate', 'applied_delta_pitch_rate', 'applied_delta_thrust_N',
            *['predicted_next_'+name for name in
              ('x', 'y', 'z', 'vx', 'vy', 'vz', 'roll', 'pitch')],
        ])
        writer.writerows(feedback_rows)
    with (destination/'ssml_force.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['time_s', 'estimated_fx_N', 'estimated_fy_N', 'estimated_fz_N',
                         'true_fx_N', 'true_fy_N', 'true_fz_N'])
        writer.writerows(force_rows)
    (destination/'summary.json').write_text(json.dumps(summary, indent=2))
    (destination/'config.json').write_text(json.dumps(asdict(cfg), indent=2))
    with (destination/'path_tracking.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['time_s', 'nearest_path_x_m', 'nearest_path_y_m',
                         'nearest_path_z_m', 'path_error_x_m', 'path_error_y_m',
                         'path_error_z_m', 'path_distance_m'])
        writer.writerows(np.column_stack([times, nearest_path, path_errors, path_distances]))
    np.savetxt(destination/'reference_path.csv', path_points, delimiter=',',
               header='x_m,y_m,z_m', comments='')
    with (destination/'tracking.csv').open('w', newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['time_s', 'x_m', 'y_m', 'z_m', 'vx', 'vy', 'vz', 'roll', 'pitch',
                         'ref_x_m', 'ref_y_m', 'ref_z_m', 'error_x_m', 'error_y_m', 'error_z_m'])
        writer.writerows(np.column_stack([times, states, refs[:, :3], errors]))
    with (destination/'commands.csv').open('w', newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['time_s', 'roll_rate', 'pitch_rate', 'thrust_N', 'nominal_roll_rate', 'nominal_pitch_rate', 'nominal_thrust_N'])
        writer.writerows(np.column_stack([np.arange(len(inputs))*FAST_DT, inputs, nominal_inputs]))
    with (destination/'environment.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['time_s', 'wind_x_mps', 'wind_y_mps', 'wind_z_mps',
                         'force_noise_x_N', 'force_noise_y_N', 'force_noise_z_N'])
        writer.writerows([t, *plant.wind_velocity(t, states[i, :3]), *noise(t)]
                         for i, t in enumerate(times))
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for i, axis_name in enumerate('xyz'):
        axes[0].plot(times, errors[:, i], label=axis_name)
    axes[0].plot(times, path_distances, 'k--', label='3D distance to path')
    axes[0].set_ylabel('Position error (m)'); axes[0].legend()
    axes[1].plot(times, states[:, 2], label='actual z')
    axes[1].plot(times, refs[:, 2], '--', label='reference z')
    axes[1].set_ylabel('Altitude (m)'); axes[1].legend()
    axes[2].plot(np.arange(len(inputs))*FAST_DT, np.asarray(inputs)[:, 2], label='thrust')
    axes[2].axhline(9.81 * cfg.mass_kg, ls='--', color='gray', label='weight mg (reference line only)')
    axes[2].set_ylabel('Thrust (N)'); axes[2].set_xlabel('Time (s)'); axes[2].legend()
    for ax in axes: ax.grid(True)
    fig.suptitle(f'MPC + SSML force {cfg.trajectory}, {wind_description(cfg)}; force noise '
                 + ('on' if noise_enabled else 'off'))
    fig.tight_layout(); fig.savefig(destination/'tracking.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(refs[:, 0], refs[:, 1], '--', label='reference')
    ax.plot(states[:, 0], states[:, 1], label='actual')
    ax.set(xlabel='X (m)', ylabel='Y (m)', title=f'{cfg.trajectory}: XY tracking')
    ax.set_aspect('equal', adjustable='datalim'); ax.grid(True); ax.legend()
    fig.tight_layout(); fig.savefig(destination/'trajectory_xy.png', dpi=160); plt.close(fig)
    print(json.dumps(summary, indent=2))
    return summary


def plot_suite(destination, summaries):
    """Compare full-flight 3D error and altitude error without trimming transients."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for summary in summaries:
        data = np.genfromtxt(destination/summary['trajectory']/'tracking.csv',
                             delimiter=',', names=True)
        error_3d = np.sqrt(sum(data[f'error_{axis}_m']**2 for axis in 'xyz'))
        line, = axes[0].plot(data['time_s'], error_3d,
                             label=summary['trajectory'] + ': time reference')
        path_data = np.genfromtxt(destination/summary['trajectory']/'path_tracking.csv',
                                  delimiter=',', names=True)
        axes[0].plot(path_data['time_s'], path_data['path_distance_m'], '--',
                     color=line.get_color(), label=summary['trajectory'] + ': path distance')
        axes[1].plot(data['time_s'], data['error_z_m'], label=summary['trajectory'])
    axes[0].set_ylabel('3D position error (m)')
    axes[1].set_ylabel('Z error (m)'); axes[1].set_xlabel('Time (s)')
    axes[1].axhline(0., color='gray', ls='--')
    for ax in axes:
        ax.grid(True); ax.legend(ncol=3)
    fig.suptitle('MPC + SSML force: ' + summaries[0]['wind_profile'] + ' wind')
    fig.tight_layout(); fig.savefig(destination/'comparison.png', dpi=160); plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration', type=float, default=20.)
    parser.add_argument('--seed', type=int, default=6886)
    parser.add_argument('--trajectory', choices=('all', *SHAPES), default='hover')
    parser.add_argument('--wind-y', type=float, default=5., metavar='M/S',
                        help='Target wind along +Oy; X and Z wind are always zero')
    parser.add_argument('--wind-profile', choices=('constant', 'shear'), default='constant')
    centers = parser.add_mutually_exclusive_group()
    centers.add_argument('--shear-center-x', type=float, default=None, metavar='M')
    centers.add_argument('--shear-center-y', type=float, default=None, metavar='M',
                         help='Shear boundary along Y; line defaults to +Y with this option')
    parser.add_argument('--line-axis', choices=('x', 'y'), default=None,
                        help='Line direction; inferred from shear-center axis, otherwise +X')
    parser.add_argument('--shear-width', type=float, default=1., metavar='M',
                        help='Full spatial transition width; smoothstep, not an instantaneous jump')
    parser.add_argument('--line-speed', type=float, default=None, metavar='M/S',
                        help='Constant-speed line on selected axis, already flying at t=0; omitted: quintic line')
    parser.add_argument('--force-noise', choices=['replay', 'off'], default='off')
    parser.add_argument('--initial-drop', type=float, default=0., help='Optional altitude-recovery diagnostic in meters')
    parser.add_argument('--output-dir', type=Path, default=Path('output/two_rate_mpc_lqr'))
    parser.add_argument('--mass', type=float, default=1.0, help='Drone mass in kg')
    parser.add_argument('--epochs', type=int, default=DEFAULT_EPOCHS)
    parser.add_argument('--weights', type=Path, default=Path(WEIGHTS_PATH))
    parser.add_argument('--retrain', action='store_true')
    parser.add_argument('--no-online-learning', action='store_true',
                        help='Keep offline NN weights fixed for comparison')
    parser.add_argument('--online-gamma', type=float, default=0.1,
                        help='Normalized per-update gain in [0, 1]; not multiplied by dt')
    parser.add_argument('--online-damping-relative', type=float, default=1e-3)
    parser.add_argument('--online-damping-floor', type=float, default=1e-6)
    parser.add_argument('--gain-mode', choices=('old','feedback','force','both'), default='both',
                        help='feedback: K only; force: L10 only; both: K + L10; old: legacy K + one-step compensation')
    parser.add_argument('--no-residual', action='store_true', help='Use the fixed LQR baseline')
    parser.add_argument('--gust', action='store_true', help='Ramp to wind-y from 8.0 to 8.1 seconds')
    parser.add_argument('--no-feedback', action='store_true',
                        help='Apply the optimized MPC command directly for comparison')
    parser.add_argument("--event-scale", type=float, default=1.)
    args=parser.parse_args()
    args.shear_axis = 'y' if args.shear_center_y is not None else 'x'
    if args.shear_center_x is None:
        args.shear_center_x = 4.
    args.line_axis = args.line_axis or args.shear_axis
    shear_center = args.shear_center_y if args.shear_axis == 'y' else args.shear_center_x
    if args.line_axis == 'y' and args.trajectory != 'line':
        parser.error('line-axis y / shear-center-y requires --trajectory line')
    if not np.isfinite(args.event_scale) or args.event_scale <= 0:
        parser.error("Event scale must be positive and finite")
    if not np.isfinite(args.duration) or args.duration <= 0 or not np.isclose(args.duration/DT, round(args.duration/DT)):
        parser.error('duration must be positive and a multiple of 0.05 s')
    if args.seed < 0 or not np.isfinite(args.initial_drop) or args.initial_drop < 0:
        parser.error('seed and initial-drop must be nonnegative')
    if not np.isfinite(args.wind_y) or args.wind_y < 0:
        parser.error('wind-y must be finite and nonnegative')
    if not np.isfinite(args.mass) or args.mass <= 0 or args.epochs < 1:
        parser.error('mass must be positive and finite; epochs must be positive')
    if not np.isfinite(args.shear_width) or args.shear_width <= 0 or not np.isfinite(shear_center):
        parser.error('shear-width must be positive and finite; shear center must be finite')
    if args.line_speed is not None and (not np.isfinite(args.line_speed) or args.line_speed <= 0 or args.trajectory != 'line'):
        parser.error('line-speed must be positive and finite and requires --trajectory line')
    if args.wind_profile == 'shear':
        if args.gust or args.trajectory != 'line':
            parser.error('spatial shear requires --trajectory line and cannot be combined with --gust')
        if args.line_axis != args.shear_axis:
            parser.error('the reference line must cross the selected shear axis')
        line_end = args.line_speed * args.duration if args.line_speed is not None else Config().line_length
        if not (0 < shear_center - args.shear_width / 2
                < shear_center + args.shear_width / 2 < line_end):
            parser.error('the full shear region must lie strictly inside the reference line')
    import torch
    if not np.isfinite(args.online_gamma) or not 0 <= args.online_gamma <= 1:
        parser.error('online-gamma must be finite and in [0, 1]')
    if (not np.isfinite(args.online_damping_relative) or args.online_damping_relative <= 0
            or not np.isfinite(args.online_damping_floor) or args.online_damping_floor <= 0):
        parser.error('online damping values must be positive and finite')
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    # Offline initialization: +Y wind 8 m/s, open 3000 + hover 2000 + slow Y/X 1500 each.
    # --wind-y controls the evaluation flight.
    ssml_model = get_or_train_model(
        weights_path=args.weights, epochs=args.epochs, force_retrain=args.retrain,
        mass_kg=args.mass,
    )
    shapes = SHAPES if args.trajectory == 'all' else (args.trajectory,)
    summaries = []
    for shape in shapes:
        print(f'Running {shape} with target +Oy wind {args.wind_y:g} m/s', flush=True)
        cfg = Config(wind_profile=args.wind_profile, shear_center_x_m=args.shear_center_x,
                     shear_center_y_m=args.shear_center_y, shear_axis=args.shear_axis,
                     line_axis=args.line_axis, shear_width_m=args.shear_width, line_speed_mps=args.line_speed,
                     gain_mode=args.gain_mode, gust=args.gust, residual_feedback=not args.no_residual, event_scale=args.event_scale,flight_seconds=args.duration, seed=args.seed, trajectory=shape,
                     wind_y_mps=args.wind_y, mass_kg=args.mass,
                     online_learning=not args.no_online_learning,
                     online_gamma=args.online_gamma,
                     online_damping_relative=args.online_damping_relative,
                     online_damping_floor=args.online_damping_floor,
                     ancillary_feedback=not args.no_feedback)
        summaries.append(run(cfg, args.force_noise=='replay', args.output_dir/shape, args.initial_drop, ssml_model))
    (args.output_dir/'summary.json').write_text(json.dumps(summaries, indent=2))
    with (args.output_dir/'summary.csv').open('w', newline='') as stream:
        fields = ['trajectory', 'completed', 'steps', 'rmse_3d_m', 'rmse_x_m', 'rmse_y_m',
                  'rmse_path_distance_m', 'max_path_distance_m', 'rmse_path_z_m', 'rmse_z_m',
                  'max_altitude_drop_m', 'max_abs_z_error_m', 'final_z_m']
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(summaries)
    plot_suite(args.output_dir, summaries)
    import scipy
    manifest = dict(
        argv=sys.argv, arguments={key: str(value) if isinstance(value, Path) else value
                                  for key, value in vars(args).items()},
        python=platform.python_version(), platform=platform.platform(),
        versions=dict(numpy=np.__version__, scipy=scipy.__version__, casadi=ca.__version__,
                      torch=torch.__version__, matplotlib=matplotlib.__version__),
        sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (Path(__file__), Path(__file__).with_name('ssml_force.py'), args.weights)},
    )
    (args.output_dir/'run_manifest.json').write_text(json.dumps(manifest, indent=2))

if __name__ == '__main__':
    main()

#uv run python main0.py --trajectory line --line-speed 0.5 --duration 40 --wind-y 6 --wind-profile shear --shear-center-y 5 --shear-width 1 --force-noise off --seed 6886 --gain-mode both --output-dir output/line-shear