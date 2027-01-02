"""Closed-loop position comparison: repository MPC + RotorPy SIH QuadX.

Reports only position error in centimetres; fixed checkpoints, no retraining.
"""
import argparse
import copy
import csv
import hashlib
import json
import subprocess
import time
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rotorpy.vehicles.multirotor import Multirotor
from rotorpy.vehicles.px4_sihsim_quadx_params import quad_params
from ssml_force import AccelerationSSMLNet
from rotorpy_ssml import RotorSSMLNet, RotorOnlineAdapter
from rotorpy_data import features
from wind_profiles import wind_on_off, masks
from main0 import Config, MPCModel, NominalMPC, DT, FAST_DT, FAST_TICKS

TARGET=np.array([0.,0.,.98])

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

def run_one(name,path,duration,out):
    torch.set_num_threads(1);np.random.seed(26886)
    c=torch.load(path,map_location='cpu',weights_only=True)
    if name=='old_git_5ch':
        net=AccelerationSSMLNet();net.load_state_dict(c['state_dict'])
    else:
        net=RotorSSMLNet.load(path).acceleration_model
    adapter=RotorOnlineAdapter(net,gamma=.1,regularization=.1)
    # Physical SIH preset retained. k_w is the common inner-loop body-rate
    # controller gain (20 s^-1), not a change to vehicle mass/aero/inertia.
    params=copy.deepcopy(quad_params);params['k_w']=20.
    actual=Multirotor(params,aero=True,control_abstraction='cmd_motor_speeds')
    nominal=Multirotor(params,aero=False,control_abstraction='cmd_motor_speeds')
    allocator=Multirotor(params,aero=True,control_abstraction='cmd_ctbr')
    cfg=Config(trajectory='hover',flight_seconds=duration,mass_kg=1.,wind_y_mps=7.2,
               wind_profile='constant',residual_feedback=False,ancillary_feedback=False,
               body_rate_limit=1.,thrust_limit=20.)
    model=MPCModel(cfg)
    # The uploaded main0.py uses these position weights; identical in both runs.
    model.Q=np.diag([60.,60.,80.,2.,2.,2.,0.,0.]);model.terminal_weight=model.Q.copy()
    controller=HoverMPC(model,cfg)
    state=dict(x=TARGET.copy(),v=np.zeros(3),q=np.array([0.,0.,0.,1.]),w=np.zeros(3),wind=np.zeros(3),
               rotor_speeds=np.full(4,np.sqrt(9.81/(4*params['k_eta']))))
    records={k:[] for k in ['time_s','position_m','velocity_mps','quaternion_xyzw','rotor_speeds_radps','command_rates_thrust']}
    def record(t,s,u):
        for key,value in zip(records,[t,s['x'],s['v'],s['q'],s['rotor_speeds'],u]):
            records[key].append(np.array(value,copy=True))
    record(0.,state,np.array([0.,0.,9.81]))
    saturated=0;solves=[];tic=time.perf_counter()
    for k in range(round(duration/DT)):
        t=k*DT;x=reduced_state(state)
        feat=features(state)
        x_nn=feat if name=='new_11ch' else np.r_[state['v'],x[6:8]]
        with torch.no_grad():
            prediction=net(torch.tensor(x_nn,dtype=torch.float32)).numpy()
        if not np.isfinite(prediction).all():raise RuntimeError('Invalid prediction')
        # Predicted correction enters the MPC dynamics before the transition.
        try:
            solves.append(controller.solve(x,t,prediction))
        except RuntimeError:
            print(f'MPC failure: {name}, t={t:g}s, position error cm={100*(state["x"]-TARGET)}',flush=True)
            np.savez_compressed(out/(name+'_failed_trace.npz'),**{k:np.asarray(v) for k,v in records.items()})
            raise
        nominal_state=copy.deepcopy(state)
        for sub in range(FAST_TICKS):
            now=t+sub*FAST_DT
            state['wind']=wind_on_off(now);nominal_state['wind']=state['wind'].copy()
            u=controller.fast_command(reduced_state(state),None)
            u=np.clip(u,model.input_min,model.input_max)
            unorm=np.linalg.norm(u)
            if unorm>model.input_norm_limit:u*=model.input_norm_limit/unorm
            rate=body_rates(state,u[:2])
            raw=allocator.get_cmd_motor_speeds(state,dict(cmd_thrust=u[2],cmd_w=rate))
            cmd=np.clip(raw,params['rotor_speed_min'],params['rotor_speed_max'])
            saturated+=bool(np.any(raw!=cmd))
            applied={'cmd_motor_speeds':cmd}
            nominal_state=nominal.step(nominal_state,applied,FAST_DT)
            state=actual.step(state,applied,FAST_DT)
            if not np.isfinite(np.r_[features(state),state['x'],state['w']]).all():
                raise RuntimeError(f'Nonfinite state in {name}, t={now}')
            if np.linalg.norm(state['x']-TARGET)>10.:
                raise RuntimeError(f'Flight diverged in {name}, t={now}')
            record(now+FAST_DT,state,u)
        # Only now is the completed transition available for online adaptation.
        residual=(state['v']-nominal_state['v'])/DT
        adapter.update_sample(x_nn,residual,DT)
        if (k+1)%200==0:print(f'{name}: {(k+1)*DT:g}/{duration:g}s complete',flush=True)
    d={k:np.array(v) for k,v in records.items()}
    error,metrics=position_metrics(d['time_s'],d['position_m'])
    d['position_error_cm']=error
    np.savez_compressed(out/(name+'_tracking.npz'),**d)
    with (out/(name+'_tracking_cm.csv')).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['time_s','error_x_cm','error_y_cm','error_z_cm','distance_3d_cm'])
        w.writerows(np.c_[d['time_s'],error,np.linalg.norm(error,axis=1)])
    detail=dict(metrics=metrics,completed=True,mpc_solves=len(solves),max_solver_s=float(max(solves)),
                saturation_fraction=saturated/(len(d['time_s'])-1),loop_seconds=time.perf_counter()-tic,
                checkpoint_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
    print(name,json.dumps(metrics['all']),flush=True)
    return d,detail

def run(out,duration=80.):
    if duration<=0 or not np.isfinite(duration) or not np.isclose(duration/DT,round(duration/DT)):
        raise ValueError('Duration must be positive and a multiple of MPC dt')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    old=Path('ssml_force_weights.pt');new=Path('artifacts/rotorpy/benchmark/ssml_rotorpy_11ch.pt')
    if subprocess.check_output(['git','show','HEAD:ssml_force_weights.pt'])!=old.read_bytes():
        raise ValueError('Legacy weights do not match Git HEAD')
    results={};traces={}
    for name,path in [('old_git_5ch',old),('new_11ch',new)]:
        traces[name],results[name]=run_one(name,path,duration,out)
        (out/'progress.json').write_text(json.dumps(results,indent=2))
    meta=dict(duration_s=duration,plant='RotorPy SIH QuadX 1 kg, full rigid-body and motor dynamics',
              controller='main0 NominalMPC + common RotorPy body-rate inner loop; ancillary feedback and extra observer disabled',
              outer_dt_s=DT,plant_dt_s=FAST_DT,horizon=10,online=True,online_gain=.1,online_regularization=.1,
              body_rate_gain_per_s=20.,body_rate_limit_radps=1.,thrust_limit_N=20.,Q=[60,60,80,2,2,2,0,0],R=[.15,.15,.1],
              wind='world -Y 7.2 m/s on [11.8,31.8), [51,71); otherwise zero',dryden=False,
              reference_position_m=TARGET.tolist(),initial_position_m=TARGET.tolist(),measurement_noise=False,
              online_labels='exact measured simulated velocity residual from matched zero-aero transition',
              observer=False,retrained=False,checkpoints_reset='once at t=0 only, independent closed-loop flights',
              git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              scope='Adapted MPC/RotorPy integration; not a verbatim run of original main0 simplified plant. All reported errors are positions in cm.',
              results=results)
    (out/'metrics_position_cm.json').write_text(json.dumps(meta,indent=2))
    report(out,meta);plot(out,traces)

def report(out,meta):
    lines=['# Wind-on-off: sai số vị trí vòng kín (cm)','',
           'Hai chuyến độc lập, cùng MPC và plant RotorPy SIH QuadX 1 kg. Cả hai bật online, không retrain. Hover 0,98 m; gió −Y 7,2 m/s bật ở 11,8–31,8 s và 51–71 s. Không Dryden, không nhiễu đo.',
           '', '| Chỉ số (cm) | Checkpoint cũ Git | Checkpoint mới 11 kênh |','|---|---:|---:|']
    old=meta['results']['old_git_5ch']['metrics']['all'];new=meta['results']['new_11ch']['metrics']['all']
    for label,key,axis in [('RMSE 3D','rmse_3d_cm',None)]+[(f'RMSE {a}','rmse_xyz_cm',i) for i,a in enumerate('XYZ')]+[(f'Độ lệch tuyệt đối cực đại {a}','max_abs_xyz_cm',i) for i,a in enumerate('XYZ')]+[(f'RMSE cửa sổ 1 s lớn nhất {a}','max_1s_rmse_xyz_cm',i) for i,a in enumerate('XYZ')]:
        v=[d[key] if axis is None else d[key][axis] for d in [old,new]]
        lines.append(f'| {label} | {v[0]:.6f} | {v[1]:.6f} |')
    lines+=['',f'Thay đổi RMSE 3D của model mới so với cũ: {100*(new["rmse_3d_cm"]/old["rmse_3d_cm"]-1):+.2f}% (âm là tốt hơn).',
            '', 'RMSE 3D = sqrt(mean(ex²+ey²+ez²)), tính từ tất cả mẫu mô phỏng 200 Hz, gồm khởi tạo và chuyển gió. Cực đại tuyệt đối là max|e|, không phải RMSE. RMSE cửa sổ trượt dùng cửa sổ 1 giây.',
            '', 'Tích hợp MPC được điều chỉnh để chạy plant RotorPy: chuyển Euler rates sang body rates, vòng trong body-rate gain 20 s⁻¹ và động học motor. Giới hạn Euler rates ±1 rad/s, collective thrust 0–20 N giống nhau ở cả hai lượt. Tắt ancillary DP và observer bổ sung. Q vị trí 60/60/80 lấy theo main0.py người dùng gửi. Không phải chạy nguyên xi toàn bộ controller/plant đơn giản 8 state của main0.py.',
            '', 'Giới hạn: mô phỏng không nhiễu đo; online dùng residual vận tốc mô phỏng chính xác; một kịch bản deterministic. Checkpoint cũ được train từ plant khác.']
    (out/'REPORT_POSITION_CM.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines),flush=True)

def plot(out,traces):
    fig,axes=plt.subplots(4,1,figsize=(12,10),sharex=True)
    for name,label,color in [('old_git_5ch','Old Git checkpoint','tab:orange'),('new_11ch','New 11-channel checkpoint','tab:blue')]:
        d=traces[name];t=d['time_s'];e=d['position_error_cm']
        for j in range(3):axes[j].plot(t,e[:,j],color=color,label=label,lw=1)
        axes[3].plot(t,np.linalg.norm(e,axis=1),color=color,label=label,lw=1)
    for ax,label in zip(axes,['X error (cm)','Y error (cm)','Z error (cm)','3D distance (cm)']):
        ax.set_ylabel(label);ax.grid(alpha=.2)
        for start,end in [(11.8,31.8),(51.,71.)]:ax.axvspan(start,end,color='gray',alpha=.12)
    axes[0].legend();axes[-1].set_xlabel('Time (s)')
    fig.suptitle('Closed-loop MPC + RotorPy: position error, online learning enabled')
    fig.tight_layout();fig.savefig(out/'position_errors_cm.png',dpi=160);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default='artifacts/position_cm');p.add_argument('--duration',type=float,default=80.)
    a=p.parse_args();run(a.output,a.duration)
