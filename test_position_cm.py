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
