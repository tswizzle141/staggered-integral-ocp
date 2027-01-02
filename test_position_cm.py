"""Check position units/definitions and Euler-rate-to-body-rate conversion."""
import numpy as np
from scipy.spatial.transform import Rotation
from benchmark_position_cm import TARGET,position_metrics,body_rates,reduced_state


def test_position_metrics_in_cm_and_vector_rmse():
    times=np.arange(401)*.005
    positions=np.tile(TARGET+np.array([.01,.02,-.02]),(len(times),1))
    error,metrics=position_metrics(times,positions)
    np.testing.assert_allclose(error,np.tile([1.,2.,-2.],(len(times),1)))
    m=metrics['all']
    np.testing.assert_allclose(m['rmse_xyz_cm'],[1.,2.,2.])
    np.testing.assert_allclose(m['rmse_3d_cm'],3.)
    np.testing.assert_allclose(m['max_abs_xyz_cm'],[1.,2.,2.])
    np.testing.assert_allclose(m['max_1s_rmse_xyz_cm'],[1.,2.,2.])
    np.testing.assert_allclose(m['max_distance_3d_cm'],3.)


def test_body_rates_are_consistent_with_euler_derivatives():
    roll,pitch,yaw=.2,-.1,.15
    s={'x':np.array([1.,2.,3.]),'v':np.array([.1,.2,.3]),'q':Rotation.from_euler('xyz',[roll,pitch,yaw]).as_quat()}
    commanded=np.array([.3,-.4]);p,q,r=body_rates(s,commanded)
    # Standard body-rate -> ZYX Euler derivative inverse transformation.
    rdot=p+q*np.sin(roll)*np.tan(pitch)+r*np.cos(roll)*np.tan(pitch)
    pdot=q*np.cos(roll)-r*np.sin(roll)
    ydot=(q*np.sin(roll)+r*np.cos(roll))/np.cos(pitch)
    np.testing.assert_allclose([rdot,pdot,ydot],[*commanded,-2*yaw],atol=1e-12)
    np.testing.assert_allclose(reduced_state(s),[1,2,3,.1,.2,.3,roll,pitch])


def test_shared_scenario_has_explicit_no_wind_even_after_old_switches():
    from step2_config import HoverScenario
    scenario=HoverScenario()
    for t in (0.,10.,12.,25.,60.,100.):
        np.testing.assert_array_equal(scenario.wind_at(t),np.zeros(3))
    assert scenario.duration_s==10. and scenario.yaw_rad==0.
    np.testing.assert_array_equal(scenario.target_m,[0.,0.,.98])
    params=scenario.vehicle_params()
    assert params['motor_noise_std']==0.
    params['mass']=99.
    assert scenario.vehicle_params()['mass']!=99.


def test_shared_mass_reaches_mpc_and_hover_embedding(monkeypatch):
    from step2_config import HoverScenario
    import step2_config
    from benchmark_position_cm import make_controller,TrimPredictor
    import torch
    monkeypatch.setitem(step2_config.quad_params,'mass',1.3)
    scenario=HoverScenario()
    model,controller=make_controller(scenario)
    assert controller.cfg.mass_kg==scenario.vehicle_params()['mass']==1.3
    assert controller.cfg.wind_y_mps==0.
    class Acceleration(torch.nn.Module):
        def forward(self,x):
            assert x.shape==(11,)
            expected=np.sqrt(1.3*9.81/(4*scenario.vehicle_params()['k_eta']))
            np.testing.assert_allclose(x[7:].numpy(),expected,rtol=1e-6)
            return torch.ones(3)
    np.testing.assert_allclose(TrimPredictor(Acceleration(),scenario).predict_force(np.zeros(8)),[1.3]*3)


def test_invalid_duration_and_legacy_checkpoint_rejected(tmp_path):
    from step2_config import HoverScenario
    from benchmark_position_cm import load_network
    import pytest
    import torch
    for duration in (0.,-.1,1.01,float('nan'),float('inf')):
        with pytest.raises(ValueError):
            HoverScenario(duration_s=duration)
    path=tmp_path/'legacy.pt'
    torch.save({'state_dict':{},'mass_kg':1.},path)
    with pytest.raises(ValueError,match='11-input'):
        load_network(path)
