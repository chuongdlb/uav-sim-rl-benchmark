"""v6 actuation for CrazyFlow -- the collective band, derived from the live plant.

CrazyFlow does not take rotor commands. It takes an ATTITUDE SETPOINT plus a collective thrust, which
its own Mellinger controller tracks. So only the collective half of the v6 contract transfers directly;
the lateral half is a tracked setpoint rather than a rotor differential, and is calibrated and disclosed
rather than matched. `DD` is carried here only so the two halves of the contract stay in one place.

The band is computed from the plant's own mass and gravity rather than written down as newtons. The
0.6 N ceiling this replaces was chosen for crazyflow 0.0.2's 0.033 kg drone (T/W 1.85); carried onto
`cf21B_500` at 0.04338 kg unchanged it is T/W 1.41, and the same file's sibling path had already been
corrected to 0.8 N (T/W 1.88) while this one had not -- so the two CrazyFlow code paths were flying
different envelopes. Deriving it removes the possibility.
"""
import numpy as np

DC = 0.7992   # collective: 1 - 4*thrust_min/(m*g) of the reference rotor (cf21B_500)
DD = 0.1004   # differential: HALVED 2026-09-13 -> alpha ~60, CrazyFlow's measured value
# |u| <= DC for any DD <= DC: the maximum is at the UNIFORM action, where the differential term
# vanishes. DC + DD need not sum to 1 -- that was a coincidence of the original band, not the
# mechanism, and the collective envelope is identical at DD = 0.1004 and DD = 0.2008.
assert DD <= DC, "the differential band must not exceed the collective one"


def v6_thrust_band(sim):
    """(floor, ceiling) collective thrust in newtons, from a live crazyflow Sim.

    Hover sits at the midpoint, so the normalised action 0.0 is exact hover on every stack. The old
    map ran [0, cap], which put hover at a = +0.079 -- a policy had to learn a non-zero trim before it
    could hold altitude at all, and the offset differed per stack.
    """
    p = sim.data.params
    mass = float(np.asarray(p.mass).ravel()[0])
    g = abs(float(np.asarray(p.gravity_vec).ravel()[2]))
    w = mass * g
    return (1.0 - DC) * w, (1.0 + DC) * w
