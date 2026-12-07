"""v6 actuation for Flightmare -- the same mode-scaled band gym-pybullet uses, mapped onto this
stack's own action convention.

Flightmare's C++ env takes a normalised action and applies (quadrotor_env.cpp:39-41, 101):

    thrust_i = act_mean_ + act_std_ * a_cpp_i,   act_mean_ = m*g/4,  act_std_ = m*g/2

so its native band is T/W in [0, 3] with hover at a_cpp = 0. Writing the v6 target
`thrust_i = (1 + u_i) * m*g/4` against that gives the whole mapping:

    a_cpp = u / 2

|u| <= DC = 0.7992, so |a_cpp| <= 0.3996 -- Flightmare is asked for well under half the authority its
own map offers, which is the point: it was flying a 0.73 kg racer through Crazyflie-scale geometry.

DC and DD are identical to the gym-pybullet module by construction, not by import: the two trees are
separate checkouts under separate venvs. Gate 3 verifies the band by MEASUREMENT on each live plant
rather than by comparing these files.
"""
import numpy as np

DC = 0.7992   # collective: 1 - 4*thrust_min/(m*g) of the reference rotor (cf21B_500)
DD = 0.1004   # differential: HALVED 2026-09-13 -> alpha ~60, CrazyFlow's measured value
# |u| <= DC for any DD <= DC: the maximum is at the UNIFORM action, where the differential term
# vanishes. DC + DD need not sum to 1 -- that was a coincidence of the original band, not the
# mechanism, and the collective envelope is identical at DD = 0.1004 and DD = 0.2008.
assert DD <= DC, "the differential band must not exceed the collective one"


def v6_mode_scale(action):
    """Normalised action (4,) -> per-rotor thrust fraction u, |u| <= DC."""
    a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[:4], -1.0, 1.0)
    c = a.mean()
    return DC * c + DD * (a - c)


def v6_fm_action(action):
    """Normalised action (4,) -> the action Flightmare's C++ affine map expects."""
    return (v6_mode_scale(action) * 0.5).astype(np.float32)
