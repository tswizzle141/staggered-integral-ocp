"""11-channel SSML and causal online adaptation; legacy 5-channel API stays intact."""
import copy
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.func import functional_call
from ssml_force import (AccelerationSSMLNet, acceleration_loss, LQR_W,
                        sample_task_window, spectral_normalization_clip,
                        flatten_params, assign_params, compute_jacobian)
from rotorpy_data import features

FORMAT='ssml-rotorpy-v1'

class RotorAccelerationNet(nn.Module):
    def __init__(self, input_dim=11, mean=None, scale=None):
        super().__init__()
        self.register_buffer('mean',torch.as_tensor(np.zeros(input_dim) if mean is None else mean,dtype=torch.float32))
        self.register_buffer('scale',torch.as_tensor(np.ones(input_dim) if scale is None else scale,dtype=torch.float32))
        self.net=AccelerationSSMLNet(input_dim=input_dim)

    def forward(self,x):
        return self.net((x-self.mean)/self.scale)

class RotorSSMLNet(nn.Module):
    """Force predictor: accepts RotorPy state dict or exactly eleven SI inputs."""
    def __init__(self, acceleration_model=None, mass_kg=1.):
        super().__init__()
        if not np.isfinite(mass_kg) or mass_kg<=0:
            raise ValueError('mass_kg must be positive')
        self.mass_kg=float(mass_kg)
        self.acceleration_model=RotorAccelerationNet() if acceleration_model is None else acceleration_model

    def forward(self,x):
        return self.mass_kg*self.acceleration_model(x)

    def predict_force(self,state):
        x=features(state) if isinstance(state,dict) else np.asarray(state,dtype=float)
        if x.shape!=(11,) or not np.isfinite(x).all():
            raise ValueError('Need [v_world(3),q_xyzw(4),actual_rotor_speed_radps(4)]')
        with torch.no_grad():
            return self(torch.as_tensor(x,dtype=torch.float32)).numpy()

    @classmethod
    def load(cls,path):
        c=torch.load(path,map_location='cpu',weights_only=True)
        if c.get('format')!=FORMAT or c['input_dim']!=11:
            raise ValueError('Not an 11-input RotorPy SSML checkpoint')
        net=RotorAccelerationNet(11)
        net.load_state_dict(c['state_dict'])
        return cls(net,c['mass_kg'])

class RotorOnlineAdapter:
    """Same normalized-Jacobian update as OnlineSSMLAdapter, explicit feature API.

    Predict before exposing y_t. Only update after the transition completes.
    y_acc is an observed residual acceleration, not total acceleration/force.
    """
    def __init__(self,network,gamma=.1,regularization=.1,damping_relative=1e-3,damping_floor=1e-6):
        if (not np.isfinite([gamma,regularization,damping_relative,damping_floor]).all()
                or not 0<=gamma<=1 or regularization<0 or damping_relative<=0 or damping_floor<=0):
            raise ValueError('Invalid online adaptation gains')
        self.network=network
        self.gamma=gamma; self.regularization=regularization
        self.relative=damping_relative; self.floor=damping_floor
        self.initial=flatten_params(network).detach().clone()

    def update_sample(self,x,y_acc,dt):
        x=np.asarray(x); y_acc=np.asarray(y_acc)
        dim=self.network.mean.numel() if hasattr(self.network,'mean') else self.network.fc1.in_features
        if x.shape!=(dim,) or y_acc.shape!=(3,) or not np.isfinite(np.r_[x,y_acc,dt]).all() or dt<=0:
            raise ValueError('Invalid feature/acceleration sample or dt')
        if self.gamma==0:
            return
        with torch.no_grad():
            pred=self.network(torch.tensor(x,dtype=torch.float32)).numpy()
        J=compute_jacobian(self.network,x).detach()
        params=flatten_params(self.network).detach()
        gram=J@J.T
        mu=max(self.floor,self.relative*torch.trace(gram).item()/3)
        error=torch.tensor(y_acc-pred,dtype=params.dtype)
        q=torch.linalg.solve(gram+mu*torch.eye(3),error)
        candidate=params+self.gamma*(J.T@q)-dt*self.regularization*(params-self.initial)
        if not torch.isfinite(candidate).all():
            raise FloatingPointError('Nonfinite adaptation')
        with torch.no_grad():
            assign_params(self.network,candidate)
            spectral_normalization_clip(self.network)

    def update_transition(self,state,next_state,nominal_next_state,dt):
        if not np.isfinite(dt) or dt<=0:
            raise ValueError('dt must be positive')
        residual=(np.asarray(next_state['v'])-np.asarray(nominal_next_state['v']))/dt
        self.update_sample(features(state),residual,dt)


def train(x,y,flight_ids,x_val,y_val,epochs=1000,seed=0,path=None,mass_kg=1.,metadata=None):
    """FOMAML: 25 support + 25 query, 3 temporal strata per flight.

    Same alpha=.05, beta=.01, direct loss=.5, weight penalty=.05,
    LQR objective and norm clipping as ssml_force.train_ssml.
    Standardization uses training rows only; no wind channel is introduced.
    """
    x=np.asarray(x); y=np.asarray(y)
    if not isinstance(epochs,int) or epochs<1:
        raise ValueError('epochs must be a positive integer')
    if x.ndim!=2 or x.shape[1] not in (5,11) or y.shape!=(len(x),3) or not np.isfinite(np.c_[x,y]).all():
        raise ValueError('Expected finite Nx5/Nx11 inputs and Nx3 accelerations')
    if (np.shape(x_val)!=(len(y_val),x.shape[1]) or np.shape(y_val)!=(len(y_val),3)
            or len(y_val)==0 or not np.isfinite(np.c_[x_val,y_val]).all()):
        raise ValueError('Expected finite nonempty validation inputs and accelerations')
    torch.manual_seed(seed); np.random.seed(seed)
    ids=np.unique(flight_ids)
    lengths=[int(np.sum(flight_ids==f)) for f in ids]
    if min(lengths)<52 or not np.array_equal(flight_ids,np.repeat(ids,lengths)):
        raise ValueError('Training rows must be contiguous by flight, >=52 each')
    net=RotorAccelerationNet(x.shape[1],x.mean(0),np.maximum(x.std(0),1e-3))
    X=torch.tensor(x,dtype=torch.float32); Y=torch.tensor(y,dtype=torch.float32)
    XV=torch.tensor(x_val,dtype=torch.float32); YV=torch.tensor(y_val,dtype=torch.float32)
    weight=Y.new_tensor(3*LQR_W/np.trace(LQR_W))
    opt=torch.optim.SGD(net.parameters(),lr=.01)
    history=[]; best=float('inf'); best_state=None; best_epoch=0
    for epoch in range(epochs):
        opt.zero_grad(); total=0.
        for stratum in range(3):
            for flight in range(len(lengths)):
                start,split,end=sample_task_window(lengths,flight,25,25,stratum,3)
                params=dict(net.named_parameters())
                loss_a=acceleration_loss(net(X[start:split]),Y[start:split],weight)
                grads=torch.autograd.grad(loss_a,tuple(params.values()))
                fast={k:p-.05*g.detach() for (k,p),g in zip(params.items(),grads)}
                adapted=functional_call(net,fast,(X[split:end],))
                loss=(acceleration_loss(adapted,Y[split:end],weight)+.5*acceleration_loss(net(X[split:end]),Y[split:end],weight))/(3*len(lengths))
                loss.backward(); total+=loss.item()
        for p in net.parameters():
            p.grad.add_(.1*p.detach())
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step(); spectral_normalization_clip(net)
        if (epoch+1)%25==0 or epoch==epochs-1:
            with torch.no_grad():
                score=float(torch.mean((net(XV)-YV)**2))
            history.append([epoch+1,total,score])
            if score<best:
                best=score; best_state=copy.deepcopy(net.state_dict()); best_epoch=epoch+1
        if (epoch+1)%250==0:
            print(f'seed={seed}, dim={x.shape[1]}, epoch={epoch+1}, val_rmse={np.sqrt(score):.5f}',flush=True)
    net.load_state_dict(best_state)
    if path:
        Path(path).parent.mkdir(parents=True,exist_ok=True)
        torch.save(dict(format=FORMAT,input_dim=x.shape[1],mass_kg=float(mass_kg),state_dict=net.state_dict(),
                        seed=seed,epochs=epochs,best_epoch=best_epoch,history=history,
                        metadata_json=json.dumps(metadata or {})),path)
    return net,dict(seed=seed,input_dim=x.shape[1],best_epoch=best_epoch,val_rmse=float(np.sqrt(best)),history=history)
