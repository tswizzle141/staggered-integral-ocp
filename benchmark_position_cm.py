"""Closed-loop position comparison: repository MPC + RotorPy SIH QuadX.

Reports only position error in centimetres; fixed checkpoints, no retraining.
"""
import casadi as ca
import argparse
import copy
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
from rotorpy.vehicles.px4_sihsim_quadx_params import quad_params
from ssml_force import AccelerationSSMLNet
from rotorpy_ssml import RotorSSMLNet, RotorOnlineAdapter
from rotorpy_data import features
from wind_profiles import wind_on_off, masks
from main0 import Config, MPCModel, NominalMPC, DT, FAST_DT, FAST_TICKS, finite_horizon_state_gains, numeric_fast_step, make_nonlinear_thrust_step

TARGET=np.array([0.,0.,.98])
SCRIPT_DIR=Path(__file__).resolve().parent
DEFAULT_OLD_WEIGHTS='ssml_force_weights.pt'
DEFAULT_NEW_WEIGHTS='artifacts/rotorpy/benchmark/ssml_rotorpy_11ch.pt'


def local_path(path):
    """Resolve relative paths beside this script, including paths with spaces."""
    path=Path(path).expanduser()
    return path.resolve() if path.is_absolute() else (SCRIPT_DIR/path).resolve()


def load_network(name,path):
    path=Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Khong tim thay checkpoint: {path}')
    try:
        if name=='old_git_5ch':
            checkpoint=torch.load(path,map_location='cpu',weights_only=True)
            if not isinstance(checkpoint,dict) or 'state_dict' not in checkpoint:
                raise ValueError('Checkpoint cu phai la dictionary co state_dict cua model 5 kenh')
            mass=float(checkpoint.get('mass_kg',1.))
            net=AccelerationSSMLNet()
            net.load_state_dict(checkpoint['state_dict'])
            sample=torch.zeros(5)
        else:
            model=RotorSSMLNet.load(path)
            mass=model.mass_kg
            net=model.acceleration_model
            sample=torch.tensor([0.,0.,0.,0.,0.,0.,1.,700.,700.,700.,700.])
        if not np.isfinite(mass) or not np.isclose(mass,quad_params['mass']):
            raise ValueError('Khoi luong checkpoint phai khop preset SIH QuadX 1 kg')
        with torch.no_grad():
            prediction=net(sample)
        if prediction.shape!=(3,) or not torch.isfinite(prediction).all():
            raise ValueError('Dau ra checkpoint khong hop le')
        return net
    except (KeyError,TypeError,ValueError,RuntimeError,EOFError,OSError,pickle.UnpicklingError) as error:
        raise ValueError(f'Khong nap duoc checkpoint {path}: {error}') from error


def checkpoint_pair(old_weights=DEFAULT_OLD_WEIGHTS,new_weights=DEFAULT_NEW_WEIGHTS):
    paths={'old_git_5ch':local_path(old_weights),'new_11ch':local_path(new_weights)}
    # Check both paths before starting either flight. Git history is irrelevant.
    for name,path in paths.items():
        if not path.is_file():
            flag='--old-weights' if name=='old_git_5ch' else '--new-weights'
            raise FileNotFoundError(f'Khong tim thay checkpoint: {path}. Dung {flag} de chi dinh file khac.')
    networks={name:load_network(name,path) for name,path in paths.items()}
    return paths,networks

class HoverMPC(NominalMPC):
    def reference_state(self,t):
        return np.r_[TARGET,np.zeros(5)]

def reduced_state(s):
    rpy=Rotation.from_quat(s['q']).as_euler('xyz')
    return np.r_[s['x'],s['v'],rpy[:2]]

def body_rates(s,euler_rates):
    # MPC commands roll/pitch Euler rates; RotorPy requires BODY rates.
    roll,pitch,yaw=Rotation.from_quat(s['q']).as_euler('xyz')
    yaw_rate=-2.*yaw
    r,p=euler_rates
    return np.array([r-yaw_rate*np.sin(pitch),p*np.cos(roll)+yaw_rate*np.sin(roll)*np.cos(pitch),
                     -p*np.sin(roll)+yaw_rate*np.cos(roll)*np.cos(pitch)])

def position_metrics(times,positions):
    error_cm=100.*(positions-TARGET)
    result={}
    phase_masks=masks(times)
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
    def __init__(self,net,name):
        self.net=net; self.name=name
    def predict_force(self,x):
        if self.name=='old_git_5ch':
            features_x=np.r_[x[3:6],x[6:8]]
        else:
            quat=Rotation.from_euler('xyz',[*x[6:8],0.]).as_quat()
            omega=np.sqrt(quad_params['mass']*9.81/(4*quad_params['k_eta']))
            features_x=np.r_[x[3:6],quat,np.full(4,omega)]
        with torch.no_grad():
            return quad_params['mass']*self.net(torch.tensor(features_x,dtype=torch.float32)).numpy()


def make_controller(duration,dp=False,net=None,name=None):
    cfg=Config(trajectory='hover',flight_seconds=duration,mass_kg=1.,wind_y_mps=7.2,
               wind_profile='constant',residual_feedback=dp,ancillary_feedback=dp,gain_mode="both",
               body_rate_limit=1.,thrust_limit=20.)
    model=MPCModel(cfg)
    model.Q=np.diag([60.,60.,80.,2.,2.,2.,0.,0.]);model.terminal_weight=model.Q.copy()
    return model,HoverMPC(model,cfg,ssml_model=TrimPredictor(net,name) if dp else None)


def run_one(name,path,duration,out,network=None,dp=False):
    torch.set_num_threads(1);np.random.seed(26886)
    net=load_network(name,path) if network is None else network
    adapter=RotorOnlineAdapter(net,gamma=.1,regularization=.1)
    # Physical SIH preset retained. k_w is the common inner-loop body-rate
    # controller gain (20 s^-1), not a change to vehicle mass/aero/inertia.
    params=copy.deepcopy(quad_params);params['k_w']=20.
    actual=Multirotor(params,aero=True,control_abstraction='cmd_motor_speeds')
    nominal=Multirotor(params,aero=False,control_abstraction='cmd_motor_speeds')
    allocator=Multirotor(params,aero=True,control_abstraction='cmd_ctbr')
    model,controller=make_controller(duration,dp,net,name)
    state=dict(x=TARGET.copy(),v=np.zeros(3),q=np.array([0.,0.,0.,1.]),w=np.zeros(3),wind=np.zeros(3),
               rotor_speeds=np.full(4,np.sqrt(9.81/(4*params['k_eta']))))
    records={k:[] for k in ['time_s','position_m','velocity_mps','quaternion_xyzw','rotor_speeds_radps','command_rates_thrust']}
    def record(t,s,u):
        for key,value in zip(records,[t,s['x'],s['v'],s['q'],s['rotor_speeds'],u]):
            records[key].append(np.array(value,copy=True))
    record(0.,state,np.array([0.,0.,9.81]))
    estimated_force=TrimPredictor(net,name).predict_force(reduced_state(state)).copy()
    beta=.2; preview_tau=.15
    preview_times=(np.arange(controller.cfg.horizon)+.5)*DT
    preview_offsets=preview_tau*(-np.expm1(-preview_times/preview_tau))
    force_rate=np.zeros(3);position_trim=np.zeros(3)
    fast_step=make_nonlinear_thrust_step(quad_params['mass'],FAST_DT)
    xs=ca.SX.sym('x',8);us=ca.SX.sym('u',3);fs=ca.SX.sym('f',3)
    nxt=fast_step(xs,us,fs)
    jacobian=ca.Function('both_force_jacobian',[xs,us,fs],[ca.jacobian(nxt,us),ca.jacobian(nxt,fs)])
    feedback_trace=[];gain_trace=[]
    saturated=0;solves=[];tic=time.perf_counter()
    for k in range(round(duration/DT)):
        t=k*DT;x=reduced_state(state)
        feat=features(state)
        x_nn=feat if name=='new_11ch' else np.r_[state['v'],x[6:8]]
        with torch.no_grad():
            prediction=net(torch.tensor(x_nn,dtype=torch.float32)).numpy()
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
            print(f'MPC failure: {name}, t={t:g}s, position error cm={100*(state["x"]-TARGET)}',flush=True)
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
            state['wind']=wind_on_off(now);nominal_state['wind']=state['wind'].copy()
            u=controller.fast_command(reduced_state(state),None if dp_gains is None else dp_gains[sub])
            if dp:
                state_feedback=controller.requested_feedback.copy()
                force_feedback=-force_gain[:,:3]@(estimated_force-force_N)
                slope_feedback=-force_gain[:,3:]@(blend*force_rate)
                trim_feedback=dp_gains[sub][:,:3]@position_trim
                correction=force_feedback+slope_feedback+trim_feedback
                u=u+correction
                feedback_trace.append([now,*state_feedback,*force_feedback,*slope_feedback,*trim_feedback,*estimated_force,*force_rate])
            controller.nominal_state=numeric_fast_step(controller.nominal_state,controller.nominal_input,force_N,quad_params['mass'])
            u=np.clip(u,model.input_min,model.input_max)
            unorm=np.linalg.norm(u)
            if unorm>model.input_norm_limit:u*=model.input_norm_limit/unorm
            if dp:
                predicted_velocity=numeric_fast_step(reduced_state(state),u,np.zeros(3),quad_params['mass'])[3:6]
            rate=body_rates(state,u[:2])
            raw=allocator.get_cmd_motor_speeds(state,dict(cmd_thrust=u[2],cmd_w=rate))
            cmd=np.clip(raw,params['rotor_speed_min'],params['rotor_speed_max'])
            saturated+=bool(np.any(raw!=cmd))
            applied={'cmd_motor_speeds':cmd}
            nominal_state=nominal.step(nominal_state,applied,FAST_DT)
            state=actual.step(state,applied,FAST_DT)
            if dp:
                measured_force=quad_params['mass']*(state['v']-predicted_velocity)/FAST_DT
                innovation=beta*(measured_force-estimated_force)
                estimated_force+=innovation
                force_rate+=.1*(innovation/FAST_DT-force_rate)
            if not np.isfinite(np.r_[features(state),state['x'],state['w']]).all():
                raise RuntimeError(f'Nonfinite state in {name}, t={now}')
            if np.linalg.norm(state['x']-TARGET)>10.:
                raise RuntimeError(f'Flight diverged in {name}, t={now}')
            record(now+FAST_DT,state,u)
        # Only now is the completed transition available for online adaptation.
        residual=(state['v']-nominal_state['v'])/DT
        adapter.update_sample(x_nn,residual,DT)
        if (k+1)%200==0:print(f'{name}: {(k+1)*DT:g}/{duration:g}s complete',flush=True)
    if dp:
        feedback_trace=np.asarray(feedback_trace)
        assert feedback_trace.shape==(round(duration/FAST_DT),19)
        assert np.isfinite(feedback_trace).all()
        np.savez_compressed(out/(name+'_both_diagnostics.npz'),feedback_trace=feedback_trace,gain_norms=np.asarray(gain_trace),columns=np.array(['time','kx_roll','kx_pitch','kx_thrust','kf_roll','kf_pitch','kf_thrust','kslope_roll','kslope_pitch','kslope_thrust','trim_roll','trim_pitch','trim_thrust','est_fx','est_fy','est_fz','rate_fx','rate_fy','rate_fz']))
    d={k:np.array(v) for k,v in records.items()}
    error,metrics=position_metrics(d['time_s'],d['position_m'])
    d['position_error_cm']=error
    np.savez_compressed(out/(name+'_tracking.npz'),**d)
    with (out/(name+'_tracking_cm.csv')).open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['time_s','error_x_cm','error_y_cm','error_z_cm','distance_3d_cm'])
        w.writerows(np.c_[d['time_s'],error,np.linalg.norm(error,axis=1)])
    detail=dict(metrics=metrics,completed=True,mpc_solves=len(solves),max_solver_s=float(max(solves)),
                saturation_fraction=saturated/(len(d['time_s'])-1),loop_seconds=time.perf_counter()-tic,
                checkpoint_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
    if dp:
        detail['gain_mode']='both'
        detail['feedback_component_max_norm']={key:float(np.linalg.norm(feedback_trace[:,a:b],axis=1).max()) for key,a,b in [('state',1,4),('force',4,7),('force_slope',7,10),('position_trim',10,13)]}
    print(name,json.dumps(metrics['all']),flush=True)
    return d,detail

def run(out='artifacts/position_cm_both',duration=80.,old_weights=DEFAULT_OLD_WEIGHTS,
        new_weights=DEFAULT_NEW_WEIGHTS,check_only=False):
    if duration<1. or not np.isfinite(duration) or not np.isclose(duration/DT,round(duration/DT)):
        raise ValueError('Duration must be at least 1 second and a multiple of MPC dt')
    paths,networks=checkpoint_pair(old_weights,new_weights)
    if check_only:
        for name,net in networks.items():
            _,controller=make_controller(duration,dp=True,net=net,name=name)
            controller.solve(np.r_[TARGET,np.zeros(5)],0.,np.zeros(3))
            print(f'OK: {name}, checkpoint + DP terminal design + MPC solver',flush=True)
        return
    out=local_path(out);out.mkdir(parents=True,exist_ok=True)
    results={};traces={}
    for name,path in paths.items():
        print(f'START: {name}, gain_mode=both',flush=True)
        traces[name],results[name]=run_one(name,path,duration,out,network=networks[name],dp=True)
        (out/'progress.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    meta=dict(duration_s=duration,gain_mode='both',ancillary_feedback=True,residual_feedback=True,
              observer=True,online=True,online_gain=.1,online_regularization=.1,
              outer_dt_s=DT,plant_dt_s=FAST_DT,seed=26886,
              reference_position_m=TARGET.tolist(),
              wind='world -Y 7.2 m/s on [11.8,31.8) and [51,71) s',
              scope='main0 both branch adapted to RotorPy; 11-channel DP terminal design uses hover rotor embedding',
              results=results)
    (out/'metrics_position_cm.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    with (out/'max_error_cm.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['model','max_abs_x_cm','max_abs_y_cm','max_abs_z_cm'])
        for name,result in results.items():
            writer.writerow([name,*result['metrics']['all']['max_abs_xyz_cm']])
    report(out,meta);plot(out,traces)


def report(out,meta):
    lines=['# gain_mode=both: max absolute position errors (cm)','',
           '| Model | Max abs X | Max abs Y | Max abs Z |',
           '|---|---:|---:|---:|']
    for name,result in meta['results'].items():
        values=result['metrics']['all']['max_abs_xyz_cm']
        lines.append('| '+name+' | '+' | '.join(f'{v:.6f}' for v in values)+' |')
    lines+=['','Includes all samples, including startup and wind switches.',
            'Enabled components: state feedback, force mismatch, force slope, position trim.',
            'Position trim uses Kx position columns, not a fourth independent gain matrix.',
            'Observer and preview follow main0.py; applied to RotorPy with motor dynamics.',
            'The 11-channel offline DP terminal design embeds the reduced state with hover rotor speeds. Runtime SSML uses actual rotor features.']
    (out/'REPORT_POSITION_CM.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)


def plot(out,traces):
    fig,axes=plt.subplots(4,1,figsize=(12,10),sharex=True)
    for name,label,color in [('old_git_5ch','Old 5-channel checkpoint','tab:orange'),('new_11ch','New 11-channel checkpoint','tab:blue')]:
        d=traces[name];t=d['time_s'];e=d['position_error_cm']
        for j in range(3):axes[j].plot(t,e[:,j],color=color,label=label,lw=1)
        axes[3].plot(t,np.linalg.norm(e,axis=1),color=color,label=label,lw=1)
    for ax,label in zip(axes,['X error (cm)','Y error (cm)','Z error (cm)','3D distance (cm)']):
        ax.set_ylabel(label);ax.grid(alpha=.2)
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
    p.add_argument('--output',default='artifacts/position_cm_both')
    p.add_argument('--duration',type=float,default=80.)
    p.add_argument('--old-weights',default=DEFAULT_OLD_WEIGHTS)
    p.add_argument('--new-weights',default=DEFAULT_NEW_WEIGHTS)
    p.add_argument('--check-only',action='store_true',help='Check both local checkpoints and MPC solver without flying')
    a=p.parse_args()
    try:
        run(a.output,a.duration,a.old_weights,a.new_weights,a.check_only)
    except (FileNotFoundError,ValueError) as error:
        p.exit(2,f'Loi: {error}\n')
