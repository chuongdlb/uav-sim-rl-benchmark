"""The `task` reward arm on IsaacLab (S5/S7/S8), in torch.

Deploy it beside train_v6_isaac_sb3.py, eval_v6_isaac_sb3.py and il_course_arm.py. It IMPORTS il_course_arm's pure functions and edits
none of them: il_course_arm.py stays byte-identical (md5 0f0e6019), so the recorded `il_course_arm_sha256` of every S4/S6 course run still
resolves. torch only (IsaacLab's euler_xyz_from_quat is passed in), so tests run without IsaacSim.

It mirrors training/common/ablation_train.py (task_terms / task_flags / the S5, S7, S8 branches of HarmonizedReward._task_step) line for line:
  r = alive + shaping + gate_event + completion + tilt + speed + clearance + failure   (the course order)

What differs from il_course_arm, and why (review B1, B2; reviewer A B4; audit cde SF4):
  * -F is paid when the PORT ends the episode, not only when the env does: `ended = died | time_outs` becomes ended | contact (B1).
    Contact on the completing step pays -F and no C.
  * Contact is an explicit per-task source that RAISES when absent (the course arm's `hasattr(_gate_pos)` fall-through read "no contact"
    on every other task). S7: the evaluator's own function, `self._obstacle_clearance_3d(pos_l)[1] < cfg.collision_distance` (B2), not
    the reward's z-band clearance. S5: `self._obstacle_sensor(pos_l)[1] < cfg.collision_distance`. S8: `self._moving_obs_sensor(pos_w)[1]
    < cfg.collision_distance` (the env's own in_col test). All three are computed in `_get_dones`, the same step as the contact (no
    one-step lag through `_col_count`), and latched until `_reset_idx`.
  * Completion is decided in `_get_dones`, so the episode ends on the completing step, on every task. S5: the first step with d < 0.5 m
    (3-D, post-physics). S8: d < 0.5 m for 30 consecutive control steps (the live target, local frame). S7: the env's checkpoint counter
    advances in the native `_get_rewards`, AFTER the dones, so the port PREDICTS it from the env's own capture test (`s7_will_complete`:
    the current checkpoint within `cfg.checkpoint_radius`, not yet reached, and the last one). The prediction is checked against the
    counter every step (meta `task_s7_pred_mismatch`, must be 0). So S7, like the CPU stacks, ends on the completing step: contact is
    never scored after it, and a completion at the horizon is terminated, as in the numpy path.
  * G is paid on S7 only (S5/S8 have one completion event and pay C alone).
  * S8's potential is the LIVE target on both sides: R_pre is snapshotted in `_pre_physics_step` BEFORE the env advances the target
    (`_target_pos += v dt` runs inside the native `_pre_physics_step`), R_post is read after the step. Never cached at reset.
  * DirectRLEnv.step runs `_reset_idx` for the done envs BEFORE it returns, so anything read from `raw` after `env.step` describes the
    NEXT episode. The port therefore keeps this step's copies for the evaluator: `_task_last_contact`, `_task_last_completed`,
    `_task_last_dist` (distance to the live goal, S5/S7/S8), `_task_last_k` (checkpoint counter).
"""
import torch

import il_course_arm as IC

TASK_DEFAULTS = {"K_P": 80.0, "G": 200.0, "C": 500.0, "c_rem": 1.0, "F": 800.0}
TASK_TERMS = IC.COURSE_TERMS
TASK_TASKS = ("-S5-", "-S7-", "-S8-")
ARRIVE_RADIUS = 0.5
HOLD_STEPS = 30          # S8: 1.0 s at the env's 30 Hz control rate (decimation 8 at 240 Hz), asserted by the trainer


def task_params_resolved(given):
    """The task constants. They are fixed for the arm (gates.md section 1): any value that differs from TASK_DEFAULTS is refused."""
    p = dict(TASK_DEFAULTS)
    extra = set(given or {}) - set(p)
    if extra:
        raise ValueError(f"task: unknown parameters {sorted(extra)}")
    bad = {k: float(v) for k, v in (given or {}).items() if float(v) != TASK_DEFAULTS[k]}
    if bad:
        raise ValueError(f"task: the constants are fixed at {TASK_DEFAULTS}; refusing {bad}")
    return p


def task_params_of_run(meta_params):
    """ablation_train.task_params_of_run, mirrored: every one of the five constants must be recorded, and equal the fixed ones."""
    mp = dict(meta_params or {})
    missing = [k for k in TASK_DEFAULTS if k not in mp]
    if missing:
        raise ValueError(f"task: the run's course_params lack {missing}")
    return task_params_resolved(mp)


def task_terms_t(R_prev, R_post, k_pre, k_post, n, t, T, tilt, speed, clr, contact, ended, p, contact_wins=True):
    """Per-env mirror of ablation_train.task_terms: course_terms_t with ended | contact, then a contact on a live step pays -F, no C and no G
    (also on the step the clock runs out). `contact_wins=False` (S8): the Catch predicate has no contact clause, so on the completing
    step the completion wins (C, no -F); a contact on an earlier step still fails the episode."""
    zero = torch.zeros_like(R_post)
    fail = contact if contact_wins else contact & ~(k_post >= n)
    terms = IC.course_terms_t(R_prev, R_post, k_pre, k_post, n, t, T, tilt, speed, clr,
                              torch.zeros_like(contact), ended | fail, p)
    live = fail & ~(k_pre >= n)
    terms["completion"] = torch.where(live, zero, terms["completion"])
    terms["gate_event"] = torch.where(live, zero, terms["gate_event"])
    terms["failure"] = torch.where(live, zero - p["F"], terms["failure"])
    return terms


def task_flags_t(ended, completed, contact, timeout, contact_wins=True):
    """Per-env mirror of ablation_train.task_flags: (terminated, truncated). Completion and every failure terminate, contact too (also
    on the clock's last step); the timeout alone truncates. `contact_wins=False` (S8): a contact on the completing step terminates as the
    completion it is."""
    fail = contact if contact_wins else contact & ~completed
    terminated = completed | fail | (ended & ~timeout)
    truncated = ended & timeout & ~completed & ~fail
    return terminated, truncated


def _scenario(env_task):
    for s in ("S5", "S7", "S8"):
        if f"-{s}-" in env_task:
            return s
    raise ValueError(f"task: {env_task} is not an S5/S7/S8 task")


def task_contact_t(env, scenario, pos_w, pos_l):
    """The episode's contact NOW, per env, from the source the evaluator scores. Raises when the env lacks it (never reads 'none')."""
    thr = float(env.cfg.collision_distance)
    if scenario == "S5":
        if not hasattr(env, "_obstacle_sensor"):
            raise RuntimeError("task: S5 env has no _obstacle_sensor (the contact source)")
        return env._obstacle_sensor(pos_l)[1] < thr
    if scenario == "S7":
        if not hasattr(env, "_obstacle_clearance_3d"):
            raise RuntimeError("task: S7 env has no _obstacle_clearance_3d (the evaluator's contact function)")
        return env._obstacle_clearance_3d(pos_l)[1] < thr
    if not hasattr(env, "_moving_obs_sensor"):
        raise RuntimeError("task: S8 env has no _moving_obs_sensor (the contact source)")
    return env._moving_obs_sensor(pos_w)[1] < thr


def s7_will_complete(env, pos_l):
    """Whether the native `_get_rewards` of THIS step will advance the S7 counter to n: the env's own capture test (S7 env l.327-333),
    evaluated in `_get_dones` on the same post-physics pose. Raises when the env lacks what it needs."""
    for a in ("_cp_positions", "_cp_reached", "_cur_cp", "_num_checkpoints"):
        if not hasattr(env, a):
            raise RuntimeError(f"task: S7 env has no {a} (needed to predict the completing step)")
    n = int(env._num_checkpoints)
    cur = env._cur_cp
    idx = cur.clamp(0, n - 1)
    cp_dist = torch.linalg.norm(env._cp_positions[idx] - pos_l, dim=1)
    ar = torch.arange(env.num_envs, device=env.device)
    just = (cp_dist < float(env.cfg.checkpoint_radius)) & (cur < n) & ~env._cp_reached[ar, idx]
    return just & (cur + 1 >= n)


def _goal_w(env, scenario):
    """World-frame goal now: S5 the fixed _target_w, S8 the live local _target_pos + origin, S7 the active checkpoint. No fallback."""
    if scenario == "S5":
        return env._target_w
    if scenario == "S7":
        n = int(env._num_checkpoints)
        return env._cp_positions[env._cur_cp.clamp(0, n - 1)] + env._terrain.env_origins
    return env._target_pos + env._terrain.env_origins


def install_task(EnvClass, scenario, task_params, euler_xyz_from_quat):
    """Patch EnvClass for the task arm and return (task_rewards(self), params). Call it BEFORE gym.make and before install_spawn_jitter
    (the jitter wrapper captures the instance's _reset_idx at install time), after install_v5's S7 canonical-maze _reset_idx is in place."""
    if scenario not in ("S5", "S7", "S8"):
        raise ValueError(f"task: scenario {scenario} (S5/S7/S8 only)")
    p = task_params_resolved(task_params)
    p_eff = p if scenario == "S7" else dict(p, G=0.0)
    orig_pre = EnvClass._pre_physics_step
    orig_dones = EnvClass._get_dones
    orig_reset = EnvClass._reset_idx
    avoid = scenario in ("S5", "S7")
    contact_wins = scenario != "S8"      # S8: completion beats a contact on the completing step (maintainer's ruling); S5/S7: contact wins

    def _init(self):
        if not hasattr(self, "_task_R_pre"):
            N, dev = self.num_envs, self.device
            self._task_R_pre = torch.zeros(N, device=dev)
            self._task_k_pre = torch.zeros(N, dtype=torch.long, device=dev)
            self._task_hold = torch.zeros(N, dtype=torch.long, device=dev)
            self._task_contact = torch.zeros(N, dtype=torch.bool, device=dev)
            self._task_completed = torch.zeros(N, dtype=torch.bool, device=dev)
            self._task_env_ended = torch.zeros(N, dtype=torch.bool, device=dev)
            self._task_was_reset = torch.ones(N, dtype=torch.bool, device=dev)
            self._task_k_post_prev = torch.zeros(N, dtype=torch.long, device=dev)
            self._task_k_mismatch_t = torch.zeros((), dtype=torch.long, device=dev)
            self._task_pred_mismatch_t = torch.zeros((), dtype=torch.long, device=dev)
            self._task_hold_mismatch_t = torch.zeros((), dtype=torch.long, device=dev)
            self._task_first_shaping_t = torch.zeros((), device=dev)
            self._task_last_contact = torch.zeros(N, dtype=torch.bool, device=dev)
            self._task_last_completed = torch.zeros(N, dtype=torch.bool, device=dev)
            self._task_last_dist = torch.zeros(N, device=dev)
            self._task_last_k = torch.zeros(N, dtype=torch.long, device=dev)
            if scenario == "S7":
                gates, _ = IC.course_seq_t(self)
                self._task_tail = IC.course_tail_t(gates)

    def _potential(self):
        """R of the state the agent acts FROM (per env) and the counter: S7 course length, S5/S8 distance to the goal."""
        pos_w = torch.as_tensor(self._robot.data.root_pos_w)
        pos_l = pos_w - self._terrain.env_origins
        if scenario == "S7":
            gates, k = IC.course_seq_t(self)
            return IC.course_R_t(pos_l, k, gates, self._task_tail), k.clone()
        d = torch.linalg.norm(_goal_w(self, scenario) - pos_w, dim=1)
        return d, torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def _pre_physics_step(self, actions):
        _init(self)
        R, k = _potential(self)
        if scenario == "S7":
            live = ~self._task_was_reset
            self._task_k_mismatch_t = self._task_k_mismatch_t + (live & (k != self._task_k_post_prev)).sum()
        self._task_R_pre, self._task_k_pre = R, k
        return orig_pre(self, actions)        # AFTER the snapshot: S8 advances its target in here

    def _get_dones(self):
        _init(self)
        died, time_outs = orig_dones(self)
        pos_w = torch.as_tensor(self._robot.data.root_pos_w)
        pos_l = pos_w - self._terrain.env_origins
        contact = task_contact_t(self, scenario, pos_w, pos_l)
        self._task_contact = self._task_contact | contact
        if scenario == "S7":
            gates, k = IC.course_seq_t(self)
            completed = (k >= gates.shape[0]) | s7_will_complete(self, pos_l)
        else:
            d = torch.linalg.norm(_goal_w(self, scenario) - pos_w, dim=1)
            close = d < ARRIVE_RADIUS
            if scenario == "S5":
                completed = close
            else:
                self._task_hold = torch.where(close, self._task_hold + 1, torch.zeros_like(self._task_hold))
                completed = self._task_hold >= HOLD_STEPS
        self._task_completed = completed
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        ended = died | time_outs
        self._task_env_ended = ended                    # the env's OWN ends; the port's contact/completion are added in the terms
        return task_flags_t(ended, completed, self._task_contact, timeout, contact_wins=contact_wins)

    def _reset_idx(self, env_ids):
        orig_reset(self, env_ids)
        _init(self)
        ids = self._robot._ALL_INDICES if env_ids is None else env_ids
        self._task_was_reset[ids] = True
        self._task_contact[ids] = False
        self._task_hold[ids] = 0
        self._task_completed[ids] = False

    EnvClass._pre_physics_step = _pre_physics_step
    EnvClass._get_dones = _get_dones
    EnvClass._reset_idx = _reset_idx

    def task_rewards(self):
        _init(self)
        pos_w = torch.as_tensor(self._robot.data.root_pos_w)
        pos_l = pos_w - self._terrain.env_origins
        vel = torch.as_tensor(self._robot.data.root_lin_vel_b)
        roll, pitch, _ = euler_xyz_from_quat(torch.as_tensor(self._robot.data.root_quat_w))
        tilt = torch.arccos(torch.clamp(torch.cos(pitch) * torch.cos(roll), -1.0, 1.0))
        speed = torch.linalg.norm(vel, dim=1)
        if scenario == "S7":
            gates, k_post = IC.course_seq_t(self)
            n = gates.shape[0]
            R_post = IC.course_R_t(pos_l, k_post, gates, self._task_tail)
            self._task_pred_mismatch_t = self._task_pred_mismatch_t + (self._task_completed != (k_post >= n)).sum()
        else:
            n = 1
            completed = self._task_completed
            k_post = completed.long()
            d = torch.linalg.norm(_goal_w(self, scenario) - pos_w, dim=1)
            R_post = torch.where(completed, torch.zeros_like(d), d)
        clr = IC.course_clearance_t(self, pos_l) if avoid else None
        t = self.episode_length_buf
        T = int(self.max_episode_length) - 1
        terms = task_terms_t(self._task_R_pre, R_post, self._task_k_pre, k_post, n, t, T, tilt, speed, clr,
                             self._task_contact, self._task_env_ended, p_eff, contact_wins=contact_wins)
        if scenario == "S8":     # cross-check: the port's 30-step hold against the env's OWN catch counter (advanced in the native rewards)
            if not (hasattr(self, "_catch_counter") and hasattr(self.cfg, "required_catch_steps")):
                raise RuntimeError("task: S8 env has no _catch_counter / cfg.required_catch_steps (the native counter to cross-check)")
            self._task_hold_mismatch_t = self._task_hold_mismatch_t + (
                (self._task_hold >= HOLD_STEPS) != (self._catch_counter >= int(self.cfg.required_catch_steps))).sum()
        r = IC.course_sum_t(terms)
        first_abs = torch.where(self._task_was_reset, terms["shaping"].abs(), torch.zeros_like(r))
        self._task_first_shaping_t = torch.maximum(self._task_first_shaping_t, first_abs.max())
        self._task_k_post_prev = k_post.clone()
        self._task_was_reset = torch.zeros_like(self._task_was_reset)
        self._task_last_terms = terms
        # this step's records, for the evaluator: DirectRLEnv.step resets the done envs before it returns
        self._task_last_contact = self._task_contact.clone()
        self._task_last_completed = self._task_completed.clone()
        self._task_last_dist = torch.linalg.norm(_goal_w(self, scenario) - pos_w, dim=1)
        self._task_last_k = k_post.clone()
        return r

    return task_rewards, p


def task_diagnostics(raw_env):
    """The runtime checks, for meta.json / the eval payload. Never raises."""
    try:
        return dict(task_k_mismatch=int(raw_env._task_k_mismatch_t.item()),
                    task_s7_pred_mismatch=int(raw_env._task_pred_mismatch_t.item()),
                    task_s8_hold_mismatch=int(raw_env._task_hold_mismatch_t.item()),
                    task_first_step_max_abs_shaping=float(raw_env._task_first_shaping_t.item()))
    except Exception as e:  # noqa: BLE001
        return dict(task_k_mismatch=f"unavailable: {type(e).__name__}: {e}")
