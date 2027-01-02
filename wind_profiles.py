"""Shared wind-on-off schedule and evaluation phase masks."""
import numpy as np

SWITCHES = (11.8, 31.8, 51.0, 71.0)


def wind_on_off(t):
    """World -Y 7.2 m/s in two 20-second intervals; zero otherwise."""
    active = (11.8 <= t < 31.8) or (51.0 <= t < 71.0)
    return np.array([0.0, -7.2 if active else 0.0, 0.0])


def masks(times):
    times = np.asarray(times)
    on = ((times >= 11.8) & (times < 31.8)) | ((times >= 51.0) & (times < 71.0))
    transient = np.zeros(len(times), dtype=bool)
    for start in SWITCHES:
        transient |= (times >= start) & (times < start + 1.0)
    return {
        'all': np.ones(len(times), dtype=bool),
        'wind_on': on,
        'wind_off': ~on,
        'first_1s_after_switch': transient,
        'steady_excluding_first_1s': (~transient) & (times >= 1.0),
    }
