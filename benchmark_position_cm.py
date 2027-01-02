"""11-input SSML hover benchmark: repository MPC + RotorPy SIH QuadX.

Shared step-2 scenario; fixed 11-input checkpoint, no offline retraining.
"""
import casadi as ca
import argparse
import copy
from dataclasses import asdict
import csv
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
import os
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent/'artifacts'/'.mplcache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rotorpy.vehicles.multirotor import Multirotor
from rotorpy_ssml import RotorSSMLNet, RotorOnlineAdapter
from rotorpy_data import features
from wind_profiles import masks
from step2_config import HoverScenario
from main0 import Config, MPCModel, NominalMPC, DT, FAST_DT, FAST_TICKS, finite_horizon_state_gains, numeric_fast_step, make_nonlinear_thrust_step

DEFAULT_SCENARIO=HoverScenario()
TARGET=np.array(DEFAULT_SCENARIO.target_m)
SCRIPT_DIR=Path(__file__).resolve().parent
DEFAULT_NEW_WEIGHTS='ssml_rotorpy_11ch.pt'


def local_path(path):
    """Resolve relative paths beside this script, including paths with spaces."""
    path=Path(path).expanduser()
    return path.resolve() if path.is_absolute() else (SCRIPT_DIR/path).resolve()


def load_network(path,scenario=DEFAULT_SCENARIO):
    path=Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {path}; use --weights')
    try:
        model=RotorSSMLNet.load(path)  # Rejects non-11-input checkpoint formats.
        mass=scenario.vehicle_params()['mass']
        if not np.isfinite(model.mass_kg) or not np.isclose(model.mass_kg,mass):
            raise ValueError('Checkpoint mass must match the SIH QuadX preset')
        net=model.acceleration_model
        sample=torch.tensor([0.,0.,0.,0.,0.,0.,1.,700.,700.,700.,700.])
        with torch.no_grad():
            prediction=net(sample)
        if prediction.shape!=(3,) or not torch.isfinite(prediction).all():
            raise ValueError('Invalid checkpoint prediction')
        return net
    except (KeyError,TypeError,ValueError,RuntimeError,EOFError,OSError,pickle.UnpicklingError) as error:
        raise ValueError(f'Cannot load 11-input checkpoint {path}: {error}') from error


class HoverMPC(NominalMPC):
    def reference_state(self,t):
        return np.r_[self.scenario.target_m,np.zeros(5)]

def reduced_state(s):
    rpy=Rotation.from_quat(s['q']).as_euler('xyz')
    return np.r_[s['x'],s['v'],rpy[:2]]

def body_rates(s,euler_rates,yaw_target=0.):
    # MPC commands roll/pitch Euler rates; RotorPy requires BODY rates.
    roll,pitch,yaw=Rotation.from_quat(s['q']).as_euler('xyz')
    yaw_error=np.arctan2(np.sin(yaw_target-yaw),np.cos(yaw_target-yaw))
    yaw_rate=2.*yaw_error
    r,p=euler_rates
    return np.array([r-yaw_rate*np.sin(pitch),p*np.cos(roll)+yaw_rate*np.sin(roll)*np.cos(pitch),
                     -p*np.sin(roll)+yaw_rate*np.cos(roll)*np.cos(pitch)])

def position_metrics(times,positions,scenario=DEFAULT_SCENARIO):
    error_cm=100.*(positions-np.array(scenario.target_m))
    result={}
    phase_masks=masks(times) if scenario.wind_mode=='on-off' else {
        'all':np.ones(len(times),dtype=bool),'wind_off':np.ones(len(times),dtype=bool),
        'steady_excluding_first_1s':np.asarray(times)>=1.}
    for phase,mask in phase_masks.items():
        if not mask.any():
            continue
        e=error_cm[mask]
        result[phase]=dict(n=int(mask.sum()),rmse_3d_cm=float(np.sqrt(np.mean(np.sum(e*e,axis=1)))),
                          rmse_xyz_cm=np.sqrt(np.mean(e*e,axis=0)).tolist(),
                          max_abs_xyz_cm=np.max(np.abs(e),axis=0).tolist(),
                          max_distance_3d_cm=float(np.max(np.linalg.norm(e,axis=1))))
    window=round(1./(times[1]-times[0]))
    rolling=np.array([np.sqrt(np.convolve(error_cm[:,axis]**2,np.ones(window)/window,'valid')) for axis in range(3)]).T
    idx=rolling.argmax(0);peak=np.abs(error_cm).argmax(0)
    result['all'].update(max_1s_rmse_xyz_cm=rolling.max(0).tolist(),
                         max_1s_window_start_s=times[idx].tolist(),max_abs_times_s=times[peak].tolist())
    assert np.isclose(result['all']['rmse_3d_cm']**2,np.sum(np.array(result['all']['rmse_xyz_cm'])**2))
    return error_cm,result

class TrimPredictor:
    # Offline terminal design only: reduced state -> hover rotor features.
    # Actual online prediction continues to use measured RotorPy features.
    def __init__(self,net,scenario=DEFAULT_SCENARIO):
        self.net=net; self.scenario=scenario
    def predict_force(self,x):
        params=self.scenario.vehicle_params()
        quat=Rotation.from_euler('xyz',[*x[6:8],self.scenario.yaw_rad]).as_quat()
        omega=np.sqrt(params['mass']*9.81/(4*params['k_eta']))
        features_x=np.r_[x[3:6],quat,np.full(4,omega)]
        with torch.no_grad():
            return params['mass']*self.net(torch.tensor(features_x,dtype=torch.float32)).numpy()


def make_controller(scenario=DEFAULT_SCENARIO,dp=False,net=None):
    params=scenario.vehicle_params()
    cfg=Config(trajectory='hover',flight_seconds=scenario.duration_s,mass_kg=params['mass'],
               wind_y_mps=0. if scenario.wind_mode=='none' else 7.2,
               wind_profile='constant' if scenario.wind_mode=='none' else 'wind-on-off',
               residual_feedback=dp,ancillary_feedback=dp,gain_mode='both',
               body_rate_limit=1.,thrust_limit=20.)
    model=MPCModel(cfg)
    model.Q=np.diag([60.,60.,80.,2.,2.,2.,0.,0.]);model.terminal_weight=model.Q.copy()
    controller=HoverMPC(model,cfg,ssml_model=TrimPredictor(net,scenario) if dp else None)
    controller.scenario=scenario
    return model,controller


def run_one(name,path,scenario,out,network=None,dp=False):
    duration=scenario.duration_s
    torch.set_num_threads(1);np.random.seed(scenario.seed)
    net=load_network(path,scenario) if network is None else network
    adapter=RotorOnlineAdapter(net,gamma=.1,regularization=.1)
    # Physical SIH preset retained. k_w is the common inner-loop body-rate
    # controller gain (20 s^-1), not a change to vehicle mass/aero/inertia.
    params=scenario.vehicle_params();mass=params['mass']
    actual=Multirotor(params,aero=True,control_abstraction='cmd_motor_speeds')
    nominal=Multirotor(params,aero=False,control_abstraction='cmd_motor_speeds')
    allocator=Multirotor(params,aero=True,control_abstraction='cmd_ctbr')
    model,controller=make_controller(scenario,dp,net)
    state=dict(x=np.array(scenario.target_m),v=np.zeros(3),
               q=Rotation.from_euler('z',scenario.yaw_rad).as_quat(),w=np.zeros(3),wind=scenario.wind_at(0.),
               rotor_speeds=np.full(4,np.sqrt(mass*9.81/(4*params['k_eta']))))
    records={k:[] for k in ['time_s','position_m','velocity_mps','quaternion_xyzw',
        'body_rates_radps','rotor_speeds_radps','command_rates_thrust','wind_mps',
        'yaw_error_rad','motor_command_raw_radps','motor_command_radps']}
    def record(t,s,u,raw,cmd):
        yaw=Rotation.from_quat(s['q']).as_euler('xyz')[2]
        yaw_error=np.arctan2(np.sin(yaw-scenario.yaw_rad),np.cos(yaw-scenario.yaw_rad))
        values=[t,s['x'],s['v'],s['q'],s['w'],s['rotor_speeds'],u,s['wind'],yaw_error,raw,cmd]
        for key,value in zip(records,values):
            records[key].append(np.array(value,copy=True))
    # t=0 command columns are initial hover placeholders, not an applied interval.
    record(0.,state,np.array([0.,0.,mass*9.81]),state['rotor_speeds'],state['rotor_speeds'])
    estimated_force=TrimPredictor(net,scenario).predict_force(reduced_state(state)).copy()
    beta=.2; preview_tau=.15
    preview_times=(np.arange(controller.cfg.horizon)+.5)*DT
    preview_offsets=preview_tau*(-np.expm1(-preview_times/preview_tau))
    force_rate=np.zeros(3);position_trim=np.zeros(3)
    fast_step=make_nonlinear_thrust_step(mass,FAST_DT)
    xs=ca.SX.sym('x',8);us=ca.SX.sym('u',3);fs=ca.SX.sym('f',3)
    nxt=fast_step(xs,us,fs)
    jacobian=ca.Function('both_force_jacobian',[xs,us,fs],[ca.jacobian(nxt,us),ca.jacobian(nxt,fs)])
    feedback_trace=[];gain_trace=[]
    saturated=0;solves=[];online_updates=0;plant_steps=0;tic=time.perf_counter()
    for k in range(round(duration/DT)):
        t=k*DT;x=reduced_state(state)
        feat=features(state)
        x_nn=feat
        with torch.no_grad():
            prediction=mass*net(torch.tensor(x_nn,dtype=torch.float32)).numpy()
        if not np.isfinite(prediction).all():raise RuntimeError('Invalid prediction')
        if dp:
            position_trim=np.clip(position_trim+DT*.65*(controller.reference_state(t)[:3]-x[:3]),-.25,.25)
            blend=min(1.,np.linalg.norm(force_rate)/5.) if k>=10 else 0.
            blend=blend*np.array([.5,.5,.5])
            anchor=prediction+blend*(estimated_force-prediction)
            preview=anchor[:,None]+(blend*force_rate)[:,None]*preview_offsets
        else:
            preview=prediction
        # Preview and observer settings match main0 gain_mode=both.
        try:
            solves.append(controller.solve(x,t,preview))
        except RuntimeError:
            print(f'MPC failure: {name}, t={t:g}s, position error cm={100*(state["x"]-np.array(scenario.target_m))}',flush=True)
            np.savez_compressed(out/(name+'_failed_trace.npz'),**{k:np.asarray(v) for k,v in records.items()})
            raise
        force_N=preview[:,0] if dp else prediction
        dp_gains=None
        if dp:
            design=controller.dp_design
            A,B=(np.asarray(v) for v in design['linearize'](controller.nominal_state,controller.nominal_input,force_N))
            _,force_jacobian=jacobian(controller.nominal_state,controller.nominal_input,force_N)
            E=np.asarray(force_jacobian);P=design['P'];R=design['R']
            terminal=P.copy();cross=np.zeros((8,6))
            for horizon in range(1,FAST_TICKS+1):
                hessian=R+B.T@terminal@B
                gain=np.linalg.solve(hessian,B.T@terminal@A)
                lead=(FAST_TICKS-horizon+.5)*FAST_DT
                slope_weight=-preview_tau*np.expm1(-lead/preview_tau)
                injection=np.hstack((E,E*slope_weight))
                disturbance_cost=terminal@injection+cross
                force_gain=np.linalg.solve(hessian,B.T@disturbance_cost)
                closed_loop=A-B@gain
                cross=closed_loop.T@disturbance_cost
                terminal=design['Q']+closed_loop.T@terminal@closed_loop+gain.T@R@gain
            gain_trace.append([np.linalg.norm(force_gain[:,:3]),np.linalg.norm(force_gain[:,3:])])
            dp_gains=finite_horizon_state_gains(A,B,design['Q'],design['R'],design['P'],FAST_TICKS)
        nominal_state=copy.deepcopy(state)
        for sub in range(FAST_TICKS):
            now=t+sub*FAST_DT
            state['wind']=scenario.wind_at(now);nominal_state['wind']=state['wind'].copy()
            u=controller.fast_command(reduced_state(state),None if dp_gains is None else dp_gains[sub])
            if dp:
                state_feedback=controller.requested_feedback.copy()
                force_feedback=-force_gain[:,:3]@(estimated_force-force_N)
                slope_feedback=-force_gain[:,3:]@(blend*force_rate)
                trim_feedback=dp_gains[sub][:,:3]@position_trim
                correction=force_feedback+slope_feedback+trim_feedback
                u=u+correction
                feedback_trace.append([now,*state_feedback,*force_feedback,*slope_feedback,*trim_feedback,*estimated_force,*force_rate])
            controller.nominal_state=numeric_fast_step(controller.nominal_state,controller.nominal_input,force_N,mass)
            u=np.clip(u,model.input_min,model.input_max)
            unorm=np.linalg.norm(u)
            if unorm>model.input_norm_limit:u*=model.input_norm_limit/unorm
            if dp:
                predicted_velocity=numeric_fast_step(reduced_state(state),u,np.zeros(3),mass)[3:6]
            rate=body_rates(state,u[:2],scenario.yaw_rad)
            raw=allocator.get_cmd_motor_speeds(state,dict(cmd_thrust=u[2],cmd_w=rate))
            cmd=np.clip(raw,params['rotor_speed_min'],params['rotor_speed_max'])
            saturated+=bool(np.any(raw!=cmd))
            applied={'cmd_motor_speeds':cmd}
            nominal_state=nominal.step(nominal_state,applied,FAST_DT)
            state=actual.step(state,applied,FAST_DT)
            plant_steps+=1
            if dp:
                measured_force=mass*(state['v']-predicted_velocity)/FAST_DT
                innovation=beta*(measured_force-estimated_force)
                estimated_force+=innovation
                force_rate+=.1*(innovation/FAST_DT-force_rate)
            if not np.isfinite(np.r_[features(state),state['x'],state['w']]).all():
                raise RuntimeError(f'Nonfinite state in {name}, t={now}')
            if np.linalg.norm(state['x']-np.array(scenario.target_m))>10.:
                raise RuntimeError(f'Flight diverged in {name}, t={now}')
            record(now+FAST_DT,state,u,raw,cmd)
        # Only now is the completed transition available for online adaptation.
        residual=(state['v']-nominal_state['v'])/DT
        adapter.update_sample(x_nn,residual,DT)
        online_updates+=1
        if (k+1)%200==0:print(f'{name}: {(k+1)*DT:g}/{duration:g}s complete',flush=True)
    if dp:
        feedback_trace=np.asarray(feedback_trace)
        assert feedback_trace.shape==(round(duration/FAST_DT),19)
        assert np.isfinite(feedback_trace).all()
        np.savez_compressed(out/(name+'_both_diagnostics.npz'),feedback_trace=feedback_trace,gain_norms=np.asarray(gain_trace),columns=np.array(['time','kx_roll','kx_pitch','kx_thrust','kf_roll','kf_pitch','kf_thrust','kslope_roll','kslope_pitch','kslope_thrust','trim_roll','trim_pitch','trim_thrust','est_fx','est_fy','est_fz','rate_fx','rate_fy','rate_fz']))
    d={k:np.array(v) for k,v in records.items()}
    error,metrics=position_metrics(d['time_s'],d['position_m'],scenario)
    d['position_error_cm']=error
    np.savez_compressed(out/(name+'_tracking.npz'),**d)
    with (out/(name+'_tracking_cm.csv')).open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['time_s','error_x_cm','error_y_cm','error_z_cm','distance_3d_cm'])
        w.writerows(np.c_[d['time_s'],error,np.linalg.norm(error,axis=1)])
    detail=dict(metrics=metrics,completed=True,plant_steps=plant_steps,
                online_updates=online_updates,max_abs_yaw_error_rad=float(np.abs(d['yaw_error_rad']).max()),
                max_wind_mps=float(np.linalg.norm(d['wind_mps'],axis=1).max()),mpc_solves=len(solves),max_solver_s=float(max(solves)),
                saturation_fraction=saturated/(len(d['time_s'])-1),loop_seconds=time.perf_counter()-tic,
                checkpoint_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
    if dp:
        detail['gain_mode']='both'
        detail['feedback_component_max_norm']={key:float(np.linalg.norm(feedback_trace[:,a:b],axis=1).max()) for key,a,b in [('state',1,4),('force',4,7),('force_slope',7,10),('position_trim',10,13)]}
    print(name,json.dumps(metrics['all']),flush=True)
    return d,detail

def run(out='artifacts/step2_hover_11ch',duration=10.,new_weights=DEFAULT_NEW_WEIGHTS,
        check_only=False,wind='none'):
    scenario=HoverScenario(duration_s=duration,wind_mode=wind)
    path=local_path(new_weights)
    net=load_network(path,scenario)
    if check_only:
        _,controller=make_controller(scenario,dp=True,net=net)
        controller.solve(np.r_[scenario.target_m,np.zeros(5)],0.,np.zeros(3))
        print('OK: 11-input checkpoint + DP terminal design + MPC solver',flush=True)
        return
    out=local_path(out);out.mkdir(parents=True,exist_ok=True)
    params=scenario.vehicle_params()
    config=dict(scenario=asdict(scenario),vehicle_preset='px4_sihsim_quadx_params',
                vehicle_params=params,mpc_mass_kg=params['mass'],input_dim=11,
                measurement_noise=False,actual_aero=True,nominal_aero=False,
                residual_definition='(v_actual_next - v_RotorPy_aero_false_next) / outer_dt',
                checkpoint=str(path),checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    def json_default(value):
        if isinstance(value,np.ndarray):return value.tolist()
        if isinstance(value,np.generic):return value.item()
        raise TypeError(type(value).__name__)
    (out/'config.json').write_text(json.dumps(config,indent=2,default=json_default),encoding='utf-8')
    name='new_11ch'
    trace,result=run_one(name,path,scenario,out,network=net,dp=True)
    meta=dict(duration_s=duration,gain_mode='both',ancillary_feedback=True,residual_feedback=True,
              observer=True,online=True,online_gain=.1,online_regularization=.1,
              outer_dt_s=DT,plant_dt_s=FAST_DT,seed=scenario.seed,
              reference_position_m=list(scenario.target_m),yaw_target_rad=scenario.yaw_rad,
              wind=wind,scope='11-input SSML only; RotorPy aero=False online residual nominal',
              results={name:result})
    (out/'metrics_position_cm.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    with (out/'max_error_cm.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['model','max_abs_x_cm','max_abs_y_cm','max_abs_z_cm'])
        writer.writerow([name,*result['metrics']['all']['max_abs_xyz_cm']])
    report(out,meta);plot(out,{name:trace},scenario)


def report(out,meta):
    lines=['# gain_mode=both: max absolute position errors (cm)','',
           '| Model | Max abs X | Max abs Y | Max abs Z |',
           '|---|---:|---:|---:|']
    for name,result in meta['results'].items():
        values=result['metrics']['all']['max_abs_xyz_cm']
        lines.append('| '+name+' | '+' | '.join(f'{v:.6f}' for v in values)+' |')
    lines+=['',f"Wind mode: {meta['wind']}; all samples included from t=0.",
            'Enabled components: state feedback, force mismatch, force slope, position trim.',
            'Position trim uses Kx position columns, not a fourth independent gain matrix.',
            'Observer and preview follow main0.py; applied to RotorPy with motor dynamics.',
            'The 11-channel offline DP terminal design embeds the reduced state with hover rotor speeds. Runtime SSML uses actual rotor features.']
    (out/'REPORT_POSITION_CM.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)


def plot(out,traces,scenario=DEFAULT_SCENARIO):
    fig,axes=plt.subplots(4,1,figsize=(12,10),sharex=True)
    for name,label,color in [('new_11ch','11-input SSML','tab:blue')]:
        d=traces[name];t=d['time_s'];e=d['position_error_cm']
        for j in range(3):axes[j].plot(t,e[:,j],color=color,label=label,lw=1)
        axes[3].plot(t,np.linalg.norm(e,axis=1),color=color,label=label,lw=1)
    for ax,label in zip(axes,['X error (cm)','Y error (cm)','Z error (cm)','3D distance (cm)']):
        ax.set_ylabel(label);ax.grid(alpha=.2)
        if scenario.wind_mode=='on-off':
            for start,end in [(11.8,31.8),(51.,71.)]:ax.axvspan(start,end,color='gray',alpha=.12)
    axes[0].legend();axes[-1].set_xlabel('Time (s)')
    fig.suptitle('MPC + RotorPy: gain_mode=both, online SSML enabled')
    fig.tight_layout();fig.savefig(out/'position_errors_cm.png',dpi=160);plt.close(fig)

if __name__=='__main__':
    # Git Bash / Windows redirection may otherwise choose a legacy encoding.
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,'reconfigure'):
            stream.reconfigure(encoding='utf-8',errors='replace')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default='artifacts/step2_hover_11ch')
    p.add_argument('--duration',type=float,default=10.)
    p.add_argument('--weights','--new-weights',dest='weights',default=DEFAULT_NEW_WEIGHTS)
    p.add_argument('--wind',choices=['none','on-off'],default='none')
    p.add_argument('--check-only',action='store_true',help='Check 11-input checkpoint and MPC solver without flying')
    a=p.parse_args()
    try:
        run(a.output,a.duration,a.weights,a.check_only,a.wind)
    except (FileNotFoundError,ValueError) as error:
        p.exit(2,f'Loi: {error}\n')
