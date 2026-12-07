"""The `course` reward arm on IsaacLab (S4/S6/S7), in torch.

Deploy it beside train_v6_isaac_sb3.py and eval_v6_isaac_sb3.py. BOTH import it, so training and
evaluation cannot drift. It depends on torch only (IsaacLab's euler_xyz_from_quat is passed in), which is
what lets test_course_il_equivalence.py run it on a CPU box without IsaacSim.

It is a line-for-line mirror of the CPU path in ablation_train.py (course_tail / course_R / course_terms /
course_flags / course_sum):
  r = alive + shaping + gate_event + completion + tilt + speed + clearance + failure   (this order)

install_course patches the env CLASS, the way install_v5 patches the reward; no env file is edited:
  _pre_physics_step  snapshots the counter and R of the state the agent acts FROM. DirectRLEnv.step order,
                     verified on host_A (direct_rl_env.py): _pre_physics_step -> physics ->
                     episode_length_buf += 1 -> _get_dones -> _get_rewards -> _reset_idx on done envs. So the
                     snapshot is the previous step's post-state, or the jittered reset pose after a reset.
  _get_dones         course episode ends (spec §1, amended 5ac9931): terminated = died | completed | every
                     non-timeout truncation; truncated = timeout only. The timeout comes from the env's own
                     clock, episode_length_buf >= max_episode_length - 1, not from reset_time_outs, which on S4
                     also carries tilt and out-of-bounds kills (Q1, 7ab41a7). "completed" is read BEFORE the
                     native _get_rewards advances the counter this step, so completion ends the episode ONE step
                     after the completing step. That extra step pays exactly 0 (course_terms_t, k_pre >= n).
  _reset_idx         clears the per-env course state.
It returns course_rewards(self), for the caller's _get_rewards to return after the native _get_rewards has
run for its side effects (gate and checkpoint counters, _col_count).
"""
import torch

COURSE_DEFAULTS = {"K_P": 20.0, "G": 200.0, "C": 500.0, "c_rem": 1.0, "F": 30.0}
COURSE_TERMS = ("alive", "shaping", "gate_event", "completion", "tilt", "speed", "clearance", "failure")
COURSE_TASKS = ("-S4-", "-S6-", "-S7-")


def course_params_resolved(given):
    p = dict(COURSE_DEFAULTS)
    extra = set(given or {}) - set(p)
    if extra:
        raise ValueError(f"course: unknown parameters {sorted(extra)}")
    p.update({k: float(v) for k, v in (given or {}).items()})
    return p


def course_params_of_run(meta_params):
    """ablation_train.course_params_of_run, mirrored: a run's meta.json course_params and a note (or None).
    Only F may be absent (metas from before the F flag, spec §8): read as COURSE_DEFAULTS["F"]. Any other
    missing magnitude raises."""
    mp = dict(meta_params or {})
    missing = [k for k in COURSE_DEFAULTS if k not in mp]
    if [k for k in missing if k != "F"]:
        raise ValueError(f"course: the run's course_params lack {missing}; only F may be absent")
    note = None
    if "F" in missing:
        mp["F"] = COURSE_DEFAULTS["F"]
        note = f"meta.json course_params predate the F flag: F read as {COURSE_DEFAULTS['F']} (COURSE_DEFAULTS)"
    return course_params_resolved(mp), note


def course_tail_t(gates):
    """tail[k] = sum_{j=k}^{n-2} |g_{j+1} - g_j| for k = 0..n (tail[n-1] = tail[n] = 0), float64."""
    n = gates.shape[0]
    g = gates.double()
    tail = torch.zeros(n + 1, dtype=torch.float64, device=gates.device)
    for k in range(n - 2, -1, -1):
        tail[k] = torch.linalg.norm(g[k + 1] - g[k]) + tail[k + 1]
    return tail


def course_R_t(pos_local, k, gates, tail):
    """Remaining course length per env, |p - g_k| + tail[k]; exactly 0 once k = n."""
    n = gates.shape[0]
    kc = k.clamp(0, n - 1)
    d = torch.linalg.norm(pos_local - gates[kc], dim=1)
    return torch.where(k >= n, torch.zeros_like(d), d + tail[kc].to(d.dtype))


def course_terms_t(R_prev, R_post, k_pre, k_post, n, t, T, tilt, speed, clr, collided, ended, p):
    """Per-env mirror of ablation_train.course_terms. t = episode_length_buf at reward time (steps taken, this
    one included); T = max_episode_length - 1; ended = the env's OWN dones (died | time_outs).
    A step that STARTS complete (k_pre >= n) pays exactly 0. IsaacLab's _get_dones runs BEFORE the native
    _get_rewards advances the counter, so the course-mode completion termination lands one step after the
    completing step, and that step must not pay the lump twice."""
    zero = torch.zeros_like(R_post)
    done_before = k_pre >= n
    completed_now = k_post >= n
    timeout = t >= T
    rem = (T - t).clamp(min=0).to(R_post.dtype)
    terms = {
        "alive": torch.ones_like(R_post),
        "shaping": p["K_P"] * (R_prev - R_post),
        "gate_event": p["G"] * (k_post - k_pre).to(R_post.dtype),
        "completion": torch.where(completed_now,
                                  torch.where(collided, zero, zero + p["C"]) + p["c_rem"] * rem, zero),
        "tilt": -8.0 * tilt,
        "speed": -0.05 * speed,
        "clearance": zero if clr is None else torch.where(clr < 0.5, zero - 2.0, zero),
        "failure": torch.where(ended & ~completed_now & ~timeout, zero - p["F"], zero),
    }
    return {k: torch.where(done_before, zero, v) for k, v in terms.items()}


def course_flags_t(ended, completed, timeout):
    """Per-env mirror of ablation_train.course_flags: (terminated, truncated)."""
    terminated = completed | (ended & ~timeout)
    truncated = ended & timeout & ~completed
    return terminated, truncated


def course_sum_t(terms):
    r = torch.zeros_like(terms["alive"])
    for name in COURSE_TERMS:
        r = r + terms[name]
    return r


def course_seq_t(env):
    """(LOCAL positions (n, 3), counter): S4 _gate_positions/_current_target_gate, S6 _gate_pos/_cur_gate,
    S7 _cp_positions/_cur_cp. These are the attributes install_v5's goal chain and the IL evaluator's
    course_progress read. No fallback."""
    if hasattr(env, "_gate_positions"):
        return env._gate_positions, env._current_target_gate
    if hasattr(env, "_gate_pos"):
        return env._gate_pos, env._cur_gate
    if hasattr(env, "_cp_positions"):
        return env._cp_positions, env._cur_cp
    raise RuntimeError("course: env has no gate/checkpoint sequence (S4/S6/S7 only)")


def course_clearance_t(env, pos_local):
    """install_v5's avoid-branch clearance, unchanged: XY surface distance, z-band aware on S7."""
    h = torch.linalg.norm(env._obs_pos[:, :, :2] - pos_local[:, :2].unsqueeze(1), dim=-1) - env._obs_radii
    if hasattr(env, "_obs_z_range"):
        z = pos_local[:, 2].unsqueeze(1)
        dz = torch.clamp(env._obs_z_range[:, :, 0] - z, min=0.0) + torch.clamp(z - env._obs_z_range[:, :, 1], min=0.0)
        eff = torch.where(dz > 0, torch.sqrt(torch.clamp(h, min=0.0) ** 2 + dz ** 2), h)
    else:
        eff = h
    return eff.min(dim=1).values


def install_course(EnvClass, avoid, course_params, euler_xyz_from_quat):
    """Patch EnvClass for the course arm and return course_rewards(self). Call it BEFORE gym.make and
    before install_spawn_jitter: the jitter wrapper captures the instance's _reset_idx at install time."""
    p = course_params_resolved(course_params)
    orig_pre = EnvClass._pre_physics_step
    orig_dones = EnvClass._get_dones
    orig_reset = EnvClass._reset_idx

    def _init(self):
        if not hasattr(self, "_course_R_pre"):
            gates, k = course_seq_t(self)
            self._course_tail = course_tail_t(gates)
            self._course_k_pre = torch.zeros_like(k)
            self._course_R_pre = torch.zeros(self.num_envs, device=self.device)
            self._course_k_post_prev = torch.zeros_like(k)
            self._course_was_reset = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
            self._course_env_ended = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            # runtime checks, accumulated ON DEVICE (no per-step host sync), read once at the end:
            #   the counter snapshot equals the previous post-step counter outside resets;
            #   first-step |shaping| stays <= K_P * v_max * dt (the jittered reset pose is what was snapshotted)
            self._course_k_mismatch_t = torch.zeros((), dtype=torch.long, device=self.device)
            self._course_first_shaping_t = torch.zeros((), device=self.device)

    def _pre_physics_step(self, actions):
        _init(self)
        gates, k = course_seq_t(self)
        pos_l = torch.as_tensor(self._robot.data.root_pos_w) - self._terrain.env_origins
        live = ~self._course_was_reset
        self._course_k_mismatch_t = self._course_k_mismatch_t + (live & (k != self._course_k_post_prev)).sum()
        self._course_k_pre = k.clone()
        self._course_R_pre = course_R_t(pos_l, k, gates, self._course_tail)
        return orig_pre(self, actions)

    def _get_dones(self):
        _init(self)
        died, time_outs = orig_dones(self)
        gates, k = course_seq_t(self)
        completed = k >= gates.shape[0]
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        ended = died | time_outs
        self._course_env_ended = ended                  # the env's OWN ends, for the failure term
        return course_flags_t(ended, completed, timeout)

    def _reset_idx(self, env_ids):
        orig_reset(self, env_ids)
        _init(self)
        ids = self._robot._ALL_INDICES if env_ids is None else env_ids
        self._course_was_reset[ids] = True

    EnvClass._pre_physics_step = _pre_physics_step
    EnvClass._get_dones = _get_dones
    EnvClass._reset_idx = _reset_idx

    def course_rewards(self):
        _init(self)
        gates, k_post = course_seq_t(self)
        n = gates.shape[0]
        pos_l = torch.as_tensor(self._robot.data.root_pos_w) - self._terrain.env_origins
        vel = torch.as_tensor(self._robot.data.root_lin_vel_b)
        roll, pitch, _ = euler_xyz_from_quat(torch.as_tensor(self._robot.data.root_quat_w))
        tilt = torch.arccos(torch.clamp(torch.cos(pitch) * torch.cos(roll), -1.0, 1.0))
        speed = torch.linalg.norm(vel, dim=1)
        R_post = course_R_t(pos_l, k_post, gates, self._course_tail)
        clr = course_clearance_t(self, pos_l) if avoid else None
        if hasattr(self, "_gate_pos"):                   # S6: completion's +C needs a contact-free episode
            collided = self._col_count > 0
        else:
            collided = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        t = self.episode_length_buf
        T = int(self.max_episode_length) - 1
        terms = course_terms_t(self._course_R_pre, R_post, self._course_k_pre, k_post, n, t, T, tilt, speed,
                               clr, collided, self._course_env_ended, p)
        r = course_sum_t(terms)
        first_abs = torch.where(self._course_was_reset, terms["shaping"].abs(), torch.zeros_like(r))
        self._course_first_shaping_t = torch.maximum(self._course_first_shaping_t, first_abs.max())
        self._course_k_post_prev = k_post.clone()
        self._course_was_reset = torch.zeros_like(self._course_was_reset)
        self._course_last_terms = terms
        return r

    return course_rewards, p


def course_diagnostics(raw_env):
    """The two runtime checks, for meta.json / the eval payload. Never raises."""
    try:
        return dict(course_k_mismatch=int(raw_env._course_k_mismatch_t.item()),
                    course_first_step_max_abs_shaping=float(raw_env._course_first_shaping_t.item()))
    except Exception as e:  # noqa: BLE001
        return dict(course_k_mismatch=f"unavailable: {type(e).__name__}: {e}")
