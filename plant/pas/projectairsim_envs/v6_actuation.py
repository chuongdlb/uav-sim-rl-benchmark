"""v6 actuation for ProjectAirSim -- the mode-scaled band of the other rotor stacks, mapped onto
ProjectAirSim's manual-controller rotor signal.

ProjectAirSim v1.0.1 rotors (core_sim/src/actuators/rotor.cpp:356-402) take a control signal s in
[0, 1], pass it through a first-order filter at every physics step, and produce

    thrust_i = s_f,i * max_thrust * rho_ratio,   torque_i = s_f,i * max_torque * dir_i * rho_ratio

so thrust is linear in s. airframe.py sizes max_thrust to W/2 per rotor (W = the plant's own weight),
which makes the v6 target `thrust_i = (1 + u_i) * W/4` the map

    s_i = (1 + u_i) / 2

|u| <= DC = 0.7992, so s stays in [0.1004, 0.8996] and the rotor's own [0, 1] clamp never binds.

DC and DD equal the other stacks' values by construction, not by import (separate venvs). Gate 3
verifies the band by MEASUREMENT on the live plant.
"""
import numpy as np

DC = 0.7992   # collective: 1 - 4*thrust_min/(m*g) of the reference rotor (cf21B_500)
DD = 0.1004   # differential: HALVED 2026-09-13 -> alpha ~60, CrazyFlow's measured value
assert DD <= DC, "the differential band must not exceed the collective one"


def v6_mode_scale(action):
    """Normalised action (4,) -> per-rotor thrust fraction u, |u| <= DC."""
    a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[:4], -1.0, 1.0)
    c = a.mean()
    return DC * c + DD * (a - c)


def v6_pas_signal(action):
    """Normalised action (4,) -> the four rotor control signals s in [0, 1]."""
    return (1.0 + v6_mode_scale(action)) * 0.5
