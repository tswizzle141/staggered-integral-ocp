"""Generate four RotorPy flights in one self-describing NPZ; no PX4 required."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from rotorpy.vehicles.multirotor import Multirotor
from rotorpy.vehicles.px4_sihsim_quadx_params import quad_params
from rotorpy.controllers.quadrotor_control import SE3Control
from ssml_force import DrydenConfig, DrydenWind

CHANNELS = ['vx', 'vy', 'vz', 'qx', 'qy', 'qz', 'qw', 'rotor1', 'rotor2', 'rotor3', 'rotor4']

def features(state):
    q = np.array(state['q'], dtype=float, copy=True)
    if (q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12
            or np.shape(state['v']) != (3,) or np.shape(state['rotor_speeds']) != (4,)):
        raise ValueError('Need a nonzero xyzw quaternion, world velocity(3), and rotor speeds(4)')
    q /= np.linalg.norm(q)
    if q[3] < 0:
        q = -q
    x = np.r_[state['v'], q, state['rotor_speeds']]
    if not np.isfinite(x).all():
        raise ValueError('All input channels must be finite')
    return x

def reference(t):
    # Noncommensurate frequencies excite XYZ velocity, attitude, and motors.
    amplitudes = np.array([2., 2., .7])
    frequencies = np.array([.41, .57, .73])
    phases = np.array([0., .6, 1.])
    phase = frequencies * t + phases
    out = {}
    for order, key in enumerate(['x', 'x_dot', 'x_ddot', 'x_dddot', 'x_ddddot']):
        out[key] = amplitudes * frequencies**order * np.sin(phase + order*np.pi/2)
    out['x'][2] += 4.
    out.update(yaw=.35*np.sin(.23*t), yaw_dot=.35*.23*np.cos(.23*t),
               yaw_ddot=-.35*.23**2*np.sin(.23*t))
    return out

def split_for_time(t, duration):
    # Five-second guard bands isolate temporal train/validation/test blocks.
    if t < duration*.5:
        return 0
    if duration*.5+5 <= t < duration*.7:
        return 1
    if t >= duration*.7+5:
        return 2
    return -1

def generate(path, duration=120., dt=.02, seed=6886, sigma=(2., 2., 1.5)):
    if duration < 60 or dt <= 0 or not np.isfinite([duration, dt]).all():
        raise ValueError('Use duration >=60 s and a finite positive dt')
    if not np.isclose(duration/dt, round(duration/dt)):
        raise ValueError('duration must be an integer number of time steps')
    params = copy.deepcopy(quad_params)  # Unmodified 1 kg SIH preset, including aero.
    actual = Multirotor(params, aero=True)
    nominal = Multirotor(params, aero=False)
    controller = SE3Control(params)
    rows = {k: [] for k in ['X', 'Y_acc', 'force_N', 'force_instant_N', 'time_s',
                            'flight_id', 'mean_wind_y_mps', 'wind_world_mps',
                            'position_world_m', 'rates_body_radps', 'command_radps',
                            'next_velocity_mps', 'nominal_next_velocity_mps', 'split']}
    saturation = []
    for flight, speed in enumerate([0., 2., 4., 6.]):
        np.random.seed(seed+flight)
        config = DrydenConfig(sigma_mps_xyz=tuple(sigma), length_scale_m_xyz=(10.,20.,10.),
                              advection_speed_mps=5., seed=seed+flight)
        turbulence = DrydenWind(config, duration_s=duration, dt_s=dt)
        state = dict(x=reference(0)['x'].copy(), v=np.zeros(3), q=np.array([0.,0.,0.,1.]),
                     w=np.zeros(3), wind=np.zeros(3),
                     rotor_speeds=np.full(4, np.sqrt(params['mass']*9.81/(4*params['k_eta']))))
        clipped = 0
        for i in range(round(duration/dt)):
            t = i*dt
            # One deterministic gust sample held over this integration interval.
            state['wind'] = np.array([0.,speed,0.]) + turbulence(t)
            control = controller.update(t, state, reference(t))
            cmd = np.clip(control['cmd_motor_speeds'],0.,params['rotor_speed_max'])
            clipped += bool(np.any((cmd <= 0) | (cmd >= params['rotor_speed_max'])))
            applied = {'cmd_motor_speeds': cmd}
            nxt = actual.step(state, applied, dt)
            nom = nominal.step(state, applied, dt)
            acc = (nxt['v']-nom['v'])/dt
            R = Rotation.from_quat(state['q']).as_matrix()
            air = R.T @ (state['v']-state['wind'])
            true_wrench = actual.compute_body_wrench(state['w'],state['rotor_speeds'],air)[0]
            nom_wrench = nominal.compute_body_wrench(state['w'],state['rotor_speeds'],air)[0]
            values = [features(state), acc, params['mass']*acc, R@(true_wrench-nom_wrench),
                      t, flight, speed, state['wind'], state['x'], state['w'], cmd,
                      nxt['v'], nom['v'], split_for_time(t,duration)]
            for key,value in zip(rows,values):
                rows[key].append(np.array(value,copy=True))
            if not np.isfinite(np.r_[features(nxt),nxt['x'],nxt['w']]).all():
                raise RuntimeError(f'Nonfinite flight {flight}, t={t}')
            state = nxt
        saturation.append(clipped/round(duration/dt))
        print(f'Flight {flight}: +Y {speed:g} m/s, {duration:g}s, saturation {saturation[-1]:.2%}',flush=True)
    arrays = {k:np.asarray(v) for k,v in rows.items()}
    metadata = dict(format='rotorpy-ssml-11-v1', channels=CHANNELS, input_units=['m/s']*3+['unitless']*4+['rad/s']*4,
                    target='interval-equivalent world disturbance acceleration; (v_next-v_nominal_next)/dt',
                    force_units='N', quaternion='xyzw, normalized, qw>=0', mass_kg=params['mass'], dt_s=dt,
                    duration_per_flight_s=duration, winds_y_mps=[0,2,4,6], seed=seed,
                    dryden={**config.metadata(),'flight_seeds':[seed+i for i in range(4)],'interval_hold':True},
                    splits={'train':0,'validation':1,'test':2,'guard_unused':-1}, guard_s=5,
                    saturation_fraction=saturation, vehicle='px4_sihsim_quadx_params (unchanged)',
                    drag_body=[params[k] for k in ['c_Dx','c_Dy','c_Dz']],
                    rotor_drag=[params[k] for k in ['k_d','k_z','k_h','k_flap']],
                    nominal='same state and applied motor command, motor lag and gravity, aero=False',
                    note='Wind and label columns are diagnostics/targets, never NN input. Four reset flights; disjoint chronological splits.')
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path, **arrays, metadata_json=np.array(json.dumps(metadata)))
    validate(path)
    return path

def validate(path):
    with np.load(path,allow_pickle=False) as d:
        m=json.loads(str(d['metadata_json']))
        n=len(d['X'])
        assert d['X'].shape==(n,11) and d['Y_acc'].shape==(n,3)
        for key in d.files:
            if key!='metadata_json':
                assert len(d[key])==n and np.isfinite(d[key]).all(),key
        assert np.allclose(np.linalg.norm(d['X'][:,3:7],axis=1),1,atol=1e-6)
        assert np.allclose(d['force_N'],m['mass_kg']*d['Y_acc'])
        assert np.allclose(d['Y_acc'],(d['next_velocity_mps']-d['nominal_next_velocity_mps'])/m['dt_s'])
        assert np.array_equal(np.unique(d['flight_id']),np.arange(4))
        for f in range(4):
            idx=d['flight_id']==f
            assert np.allclose(d['mean_wind_y_mps'][idx],2*f)
            assert set(d['split'][idx])=={-1,0,1,2}
            assert all(np.sum(idx & (d['split']==s))>=52 for s in [0,1,2])
        print(f'Validated {n} samples, 11 inputs, 3 targets: {path}',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default='artifacts/rotorpy/flights.npz')
    p.add_argument('--duration',type=float,default=120.)
    p.add_argument('--dt',type=float,default=.02)
    p.add_argument('--seed',type=int,default=6886)
    p.add_argument('--sigma',type=float,nargs=3,default=[2.,2.,1.5])
    a=p.parse_args(); generate(a.output,a.duration,a.dt,a.seed,a.sigma)
