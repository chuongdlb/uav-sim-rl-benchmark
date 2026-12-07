"""v6 actuation for IsaacLab.

IsaacLab is the one stack with no actuators at all: `_apply_action` writes a body force and a body
torque straight onto the articulation. That makes the collective band trivial to set and the lateral
band a free parameter -- which is exactly why it needs pinning rather than leaving at the shipped
value, and why a wrong `moment_scale` has already invalidated this column once.

Three things here are not just transcriptions of the contract:

1. **The moment scale is PER-AXIS.** A scalar matches roll and then over-powers yaw by ~6x. On a rotor
   stack the yaw torque is not the arm times the thrust difference, it is `kappa` times it -- and
   `kappa = 0.0059` against a projected arm of 0.0354, a factor of 6. Matching "121 rad/s^2" with one
   number gives IsaacLab a yaw authority no rotor stack has.

2. **The lag filter belongs in `_apply_action`, not `_pre_physics_step`.** `_pre_physics_step` runs
   once per control step; filtering there is a zero-order hold with a fancy coefficient, not a
   first-order lag. `_apply_action` runs every physics step, which is where the 240 Hz coefficient
   below applies.

3. **The airframe is overridden at runtime**, because the Crazyflie USD lives in a binary asset on
   NVIDIA Nucleus and cannot be edited. `set_masses_index` / `set_inertias_index` take effect on the
   PhysX view; every call here is read back and asserted.
"""
import numpy as np
import torch

DC = 0.7992            # collective band: T/W in [0.2008, 1.7992], hover at a = 0
DD = 0.1004   # differential: HALVED 2026-09-13 -> alpha ~60, CrazyFlow's measured value
TAU_M = 0.0649         # first-order rotor lag of the reference airframe, seconds
MAX_TILT_RAD = 1.2     # harmonised across all four stacks (2026-09-12)

M_REF = 0.04338                       # kg
J_REF = (2.5e-5, 2.8e-5, 4.9e-5)      # kg m^2, diagonal
ARM_REF = 0.05                        # m, PHYSICAL arm; the mixer lever is ARM_REF / sqrt(2)
KAPPA_REF = 0.00593893393599368       # torque / thrust
G_REF = 9.81

# |u| <= DC for any DD <= DC: the maximum is at the UNIFORM action, where the differential term
# vanishes. DC + DD need not sum to 1 -- that was a coincidence of the original band, not the
# mechanism, and the collective envelope is identical at DD = 0.1004 and DD = 0.2008.
assert DD <= DC, "the differential band must not exceed the collective one"


def v6_moment_scale():
    """Per-axis body-moment scale (N m per unit action) matching the rotor stacks.

    Full differential on a rotor stack is `u_i = DD * s_i` with `s` a sign pattern summing to zero, so
    `|tau| = lever * W * DD` about roll and pitch, and `kappa * W * DD` about yaw.
    """
    w = M_REF * G_REF
    tau_rp = (ARM_REF / np.sqrt(2.0)) * w * DD
    tau_yaw = KAPPA_REF * w * DD
    return (tau_rp, tau_rp, tau_yaw)


def v6_lag_coef(physics_dt):
    """Weight on the previous wrench for a first-order lag at the physics rate."""
    return float(np.exp(-physics_dt / TAU_M))


def v6_wrench(actions, robot_weight, moment_scale, thrust_out, moment_out):
    """Write the v6 commanded wrench. `actions` are already clamped to [-1, 1]."""
    thrust_out[:, 0, 2] = robot_weight * (1.0 + DC * actions[:, 0])
    for k in range(3):
        moment_out[:, 0, k] = moment_scale[k] * actions[:, 1 + k]


def _np_view(x):
    """Numpy view of a warp array (IsaacSim 6.0.1) or a torch tensor (5.1, and all of .data).

    Order matters: a CUDA torch tensor HAS a .numpy() method and it raises, so torch is tested first.
    """
    if hasattr(x, "detach"):                      # torch, possibly on the GPU
        return x.detach().cpu().numpy()
    if hasattr(x, "numpy"):                       # warp
        return np.asarray(x.numpy())
    return np.asarray(x)


def v6_apply_airframe(robot, device, tol=1e-6):
    """Force the reference mass and inertia onto the live articulation. Returns (mass, J) read back.

    The USD ships a 0.0282 kg Crazyflie whose inertia is not in the repo at all. Mass is corrected on
    the heaviest body so the TOTAL equals the reference; inertia is written on that body directly.

    Two things about the setters, both of which fail unhelpfully:
      * they want WARP arrays on the CPU -- a torch tensor dies inside warp's dtype check with
        "issubclass() arg 1 must be a class", naming nothing about masses;
      * the indices must be CPU uint32. `robot._ALL_INDICES` is a CUDA array, and passing it gets
        "Failed to set articulation masses in backend" with no further detail.
    The shapes here follow the API's own documented example.

    Both writes are read back and asserted: this is the stack where a wrong actuation constant has
    already cost a whole column.
    """
    import warp as wp

    view = robot.root_physx_view
    m = _np_view(view.get_masses()).copy()
    n_env = m.shape[0]
    root = int(np.argmax(m[0]))                           # the body link, not a rotor
    m[:, root] += (M_REF - float(m[0].sum()))

    j_raw = _np_view(view.get_inertias())
    shape = j_raw.shape
    j = j_raw.copy().reshape(n_env, -1, 9)
    j[:, root, :] = 0.0

    # The CONTRACT IS ON THE COMPOSITE INERTIA, not on the root body's. This articulation is five
    # bodies -- the airframe plus four props at (+/-0.031, +/-0.031, +0.021) carrying 0.0008 kg each
    # -- and rolling the drone has to swing all of them. Writing J_REF onto the root leaves the
    # composite 18% heavy in roll and 14% in yaw, which reads as alpha 102 where the contract says
    # 121. Subtract what the other bodies contribute, so the thing a torque actually meets is J_REF.
    # (Yaw is the cross-check: the props can slip about their own z joints, so the discrepancy there
    # is smaller -- 9.1 against 10.4 -- and the same correction fixes both.)
    off = _np_view(robot.data.body_pos_w)[0] - _np_view(robot.data.root_pos_w)[0]
    other = [b for b in range(m.shape[1]) if b != root]
    extra = np.zeros(3)
    for b in other:
        x, y, z = off[b]
        extra += m[0, b] * np.array([y * y + z * z, x * x + z * z, x * x + y * y])
        extra += np.array([j[0, b, 0], j[0, b, 4], j[0, b, 8]])
    j_root = np.array(J_REF) - extra
    assert np.all(j_root > 0), (
        f"the non-root bodies contribute {extra} on their own, more than the contract {J_REF}; "
        f"the reference airframe cannot be represented on this articulation")
    j[:, root, 0], j[:, root, 4], j[:, root, 8] = j_root

    idx = wp.from_numpy(np.arange(n_env, dtype=np.uint32), dtype=wp.uint32, device="cpu")
    view.set_masses(wp.from_numpy(m.astype(np.float32), dtype=wp.float32, device="cpu"), idx)
    view.set_inertias(
        wp.from_numpy(j.reshape(shape).astype(np.float32), dtype=wp.float32, device="cpu"), idx)

    m_back = float(_np_view(view.get_masses())[0].sum())
    j_back = _np_view(view.get_inertias()).reshape(n_env, -1, 9)[0, root]
    assert abs(m_back - M_REF) < tol, f"mass read back {m_back}, wanted {M_REF}"
    for i_, k in zip((0, 4, 8), j_root):
        assert abs(float(j_back[i_]) - k) < tol, f"inertia read back {j_back}, wanted {j_root}"
    composite = tuple(float(j_back[i_]) + float(extra[a]) for a, i_ in enumerate((0, 4, 8)))
    for a in range(3):
        assert abs(composite[a] - J_REF[a]) < tol, f"composite {composite}, wanted {J_REF}"
    return m_back, composite
