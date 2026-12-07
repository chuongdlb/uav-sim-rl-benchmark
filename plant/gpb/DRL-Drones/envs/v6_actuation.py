"""v6 actuation — one mode-scaled per-rotor map for every gym-pybullet scenario.

Replaces the per-scenario action bands (k = 0.15 on S1-S3, 0.10 on S4-S8, 0.20 on two TD3 seed sets),
which were never a modelling choice and which nothing in the test suite guarded outside S1-S3.

Two properties that matter:

1. **Affine in THRUST, not in rpm.** gym-pybullet thrust goes as rpm^2, so the historical
   `rpm = HOVER*(1 + k*a)` makes the *thrust* band asymmetric about hover and, at the v6 width, would
   put the floor at (1-0.7992)^2 = 0.04 rather than 0.2008. Hence the sqrt.

2. **Common and differential modes are scaled separately**, so the collective envelope and the lateral
   authority can both be set. On a rotor-differential stack they are otherwise the same knob: a
   collective band wide enough to be interesting forces an angular authority ~4x what this stack
   survives today. With DC + DD == 1 exactly, |u| <= DC (0.7992), so per-rotor thrust never leaves
   [0.2008, 1.7992] x hover -- inside the reference rotor's own thrust_min/thrust_max, and no
   saturation policy is needed.
"""
import numpy as np

DC = 0.7992   # collective: 1 - 4*thrust_min/(m*g) of the reference rotor (cf21B_500)
DD = 0.1004   # differential: HALVED 2026-09-13 -> alpha ~60, CrazyFlow's measured value
# |u| <= DC for any DD <= DC: the maximum is at the UNIFORM action, where the differential term
# vanishes. DC + DD need not sum to 1 -- that was a coincidence of the original band, not the
# mechanism, and the collective envelope is identical at DD = 0.1004 and DD = 0.2008.
assert DD <= DC, "the differential band must not exceed the collective one"


def v6_rpm(action, hover_rpm, max_rpm, n_drones=1):
    """Normalised action (4,) or (1,4) -> rotor speeds (n_drones, 4)."""
    a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[:4], -1.0, 1.0)
    c = a.mean()
    u = DC * c + DD * (a - c)                  # |u| <= 0.7992 by construction
    rpm = hover_rpm * np.sqrt(1.0 + u)         # affine in thrust
    return np.clip(rpm, 0.0, max_rpm).reshape(1, 4).repeat(n_drones, axis=0)


# ---------------------------------------------------------------- rotor lag
TAU_M = 0.0649   # first-order rotor lag of the reference airframe, seconds. Same number Flightmare
                 # carries as `motor_tau` and IsaacLab as `v6_lag_coef` -- an airframe property, not
                 # a per-simulator tuning knob. The reference is asymmetric (0.054 up / 0.072 down);
                 # 0.0649 is the single-number stand-in the other stacks need (F13).


def v6_lag_coef(physics_dt):
    """Weight on the PREVIOUS rotor speed for a first-order lag at the physics rate.

    Note the direction: this is exp(-dt/tau), the weight on the old value. The v6 design note once
    wrote it as `1 - exp(-dt/tau)`, which is the weight on the NEW one and the reciprocal mistake.
    """
    return float(np.exp(-float(physics_dt) / TAU_M))


class V6RotorLag:
    """Mixin: first-order rotor lag applied per PHYSICS step.

    Mix in BEFORE the aviary base so this `_physics` wins:
        class Foo(V6RotorLag, SomeAviary): ...

    `BaseAviary.step()` computes `clipped_action` once per CONTROL step and then calls `_physics`
    once per drone per physics sub-step with that same value, so filtering here -- and only here --
    gives a real lag rather than a zero-order hold.
    """

    def _v6_lag_reset(self):
        # Start at hover, not at zero: a filter initialised to zero spends ~4 tau spinning the rotors
        # up on every reset, which is a phantom fall the policy would have to learn around.
        self._v6_rpm_f = np.full((self.NUM_DRONES, 4), float(self.HOVER_RPM), dtype=np.float64)

    def _physics(self, rpm, nth_drone):
        if not hasattr(self, "_v6_rpm_f"):
            self._v6_lag_reset()
        a = v6_lag_coef(1.0 / self.PYB_FREQ)
        self._v6_rpm_f[nth_drone] = a * self._v6_rpm_f[nth_drone] + (1.0 - a) * np.asarray(rpm, dtype=np.float64)
        return super()._physics(self._v6_rpm_f[nth_drone], nth_drone)

    def _housekeeping(self):
        super()._housekeeping()
        self._v6_lag_reset()
