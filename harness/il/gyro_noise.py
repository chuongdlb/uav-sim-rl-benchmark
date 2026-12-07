"""Gyro noise on the body-rate observation block of IsaacLab S3 and S5 (PREREG.md sections 4-5 and Amendment 2).

The envs read the angular velocity of the simulator and put it into the observation:
  S3 (s3_figure8): w = root_ang_vel_w (world frame); the block at indices 13:16 is w / clamp(||w||, 1e-6, 2.0), the UNIT DIRECTION of w;
  S5 (s5_obstacle_nav): w = root_ang_vel_b (body frame); the block at indices 9:12 is w itself in rad/s (the whole observation is clamped to +-10).
This module replaces the block by the env's own expression applied to w_meas = w + white noise + a per-episode bias, the noise drawn by
IsaacLab's own isaaclab.utils.noise (NoiseModelWithAdditiveBias). Reward, termination and physics keep the true state. Used by the trainer and
the evaluator (hub copies made by make_hub.py); never imported by the plant.

Modes: "bmi160" applies the registered noise; "identity" installs the hook with sigma = bias = 0 (the noise-off identity test: the observation
must equal the unpatched env's); "shadow" leaves the observation untouched and only records what the noise would have done (the magnitude
probe). Every mode records the statistics of PREREG section 8 and the channel check.
"""
import math

N_ALLAN = 8.0e-5                 # rad/s/sqrt(Hz), Allan scale (PREREG section 5)
BIAS_DPS = 3.0                   # deg/s, BMI160 data sheet Table 3 zero-rate offset (typical, +-)
LAYOUTS = {   # task -> (angular-velocity accessor of the env, observation slice, block function name)
    "Isaac-Uav-S3-Figure8-v0": dict(name="s3", accessor="root_ang_vel_w", slice=(13, 16), block="unit"),
    "Isaac-Uav-S5-ObstacleNav-v0": dict(name="s5", accessor="root_ang_vel_b", slice=(9, 12), block="raw"),
}
NORM_MIN, NORM_MAX = 1e-6, 2.0   # the S3 env's own clamp of the unit-direction block
OBS_CLIP = 10.0                  # both envs clamp the whole observation to +-10
MODES = ("bmi160", "identity", "shadow")
W_EDGES = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)           # ||w|| histogram edges, rad/s (last bin: >= 5)
E_EDGES = (0.0, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.25, 0.5, 1.0, 1.5)                  # observation-space error edges (last bin: >= 1.5; max error is 2)
CHANNEL_TOL = 1e-6


def sigma_for(f_obs_hz, n_allan=None):
    return (N_ALLAN if n_allan is None else n_allan) * math.sqrt(float(f_obs_hz))


def bias_max_rad(bias_dps=None):
    return math.radians(BIAS_DPS if bias_dps is None else bias_dps)


def layout_for(task):
    if task not in LAYOUTS:
        raise ValueError(f"no observation layout registered for task {task!r} (registered: {sorted(LAYOUTS)})")
    return LAYOUTS[task]


def spec(mode, f_obs_hz, task="Isaac-Uav-S3-Figure8-v0"):
    """The registered noise as a plain dict (written to meta.json and to every payload)."""
    if mode not in MODES:
        raise ValueError(f"unknown gyro noise mode {mode!r}")
    lay = layout_for(task)
    sg = 0.0 if mode == "identity" else sigma_for(f_obs_hz)
    bm = 0.0 if mode == "identity" else bias_max_rad()
    return dict(mode=mode, N_allan_rad_s_sqrtHz=N_ALLAN, f_obs_hz=float(f_obs_hz), sigma_rad_s=sg, bias_half_range_dps=BIAS_DPS if mode != "identity" else 0.0,
                bias_half_range_rad_s=bm, bias_operation="abs", sample_bias_per_component=True, channel_slice=list(lay["slice"]), task=task, layout=lay["name"], accessor=lay["accessor"], block=lay["block"],
                applied_to_observation=(mode != "shadow"), frame=("world" if lay["name"] == "s3" else "body") + f" ({lay['accessor']}, the env's own channel)",
                noise_source="isaaclab.utils.noise.NoiseModelWithAdditiveBias (generic observation-noise utility, not an IMU sensor model)")


def unit_block(w, torch):
    """S3: the env's own normalisation of the angular velocity."""
    return w / torch.clamp(torch.linalg.norm(w, dim=1, keepdim=True), min=NORM_MIN, max=NORM_MAX)


def block_of(w, layout, torch):
    """The observation block the env builds from the angular velocity w (before the env's final clamp of the whole observation)."""
    return unit_block(w, torch) if layout["block"] == "unit" else w


def build_noise_model(noise_mod, sigma, bias_max, num_envs, device):
    """NoiseModelWithAdditiveBias from the given isaaclab.utils.noise module (the real one on host_A, a faithful copy in the Mac tests)."""
    g = noise_mod.GaussianNoiseCfg(mean=0.0, std=float(sigma), operation="add")
    u = noise_mod.UniformNoiseCfg(n_min=-float(bias_max), n_max=float(bias_max), operation="abs")
    cfg = noise_mod.NoiseModelWithAdditiveBiasCfg(noise_cfg=g, bias_noise_cfg=u, sample_bias_per_component=True)
    model = cfg.class_type(cfg, num_envs=num_envs, device=device)
    model(__import__("torch").zeros((num_envs, 3), device=device))      # first call expands the bias to 3 components and draws it
    model.reset()                                                       # every environment starts with a fresh draw
    return model


class GyroNoise:
    def __init__(self, raw_env, mode, noise_mod, torch, task="Isaac-Uav-S3-Figure8-v0"):
        if mode not in MODES:
            raise ValueError(f"unknown gyro noise mode {mode!r}")
        self.t = torch
        self.raw = raw_env
        self.mode = mode
        self.layout = layout_for(task)
        self.f_obs = 1.0 / float(raw_env.step_dt)
        self.spec = spec(mode, self.f_obs, task)
        dev = raw_env.device
        sigma, bmax = (self.spec["sigma_rad_s"], self.spec["bias_half_range_rad_s"])
        if mode == "shadow":
            sigma, bmax = sigma_for(self.f_obs), bias_max_rad()          # the probe measures what the registered noise would do
        self.model = build_noise_model(noise_mod, sigma, bmax, raw_env.num_envs, dev)
        z = lambda n: torch.zeros(n, dtype=torch.float64, device=dev)    # noqa: E731
        self.n_obs = z(1)
        self.n_nonfinite = z(1)                                          # rows whose angular velocity or measured block is not finite (excluded from the statistics)
        self.n_resets = z(1)
        self.w_hist = z(len(W_EDGES))
        self.e_hist = z(len(E_EDGES))
        self.w_sum = z(1)
        self.e_sum = z(1)
        self.e_max = z(1)
        self.chan_max = z(1)
        self._w_edges = torch.tensor(W_EDGES, dtype=torch.float32, device=dev)
        self._e_edges = torch.tensor(E_EDGES, dtype=torch.float32, device=dev)
        self._orig_obs = raw_env._get_observations
        self._orig_reset = raw_env._reset_idx
        raw_env._get_observations = self._observations
        raw_env._reset_idx = self._reset_idx

    # -- hooks ------------------------------------------------------------------------------------------------------------
    def _reset_idx(self, env_ids):
        self._orig_reset(env_ids)
        t = self.t
        if env_ids is None or (hasattr(env_ids, "__len__") and len(env_ids) == self.raw.num_envs):
            self.model.reset()
            self.n_resets += self.raw.num_envs
        else:
            ids = env_ids if t.is_tensor(env_ids) else t.as_tensor(list(env_ids), device=self.raw.device)
            self.model.reset(ids)
            self.n_resets += len(ids)

    def _observations(self):
        t = self.t
        out = self._orig_obs()
        obs = out["policy"]
        a, b = self.layout["slice"]
        with t.no_grad():
            w = t.as_tensor(getattr(self.raw._robot.data, self.layout["accessor"]))
            clean = t.clamp(block_of(w, self.layout, t), -OBS_CLIP, OBS_CLIP)           # what the env's own final clamp leaves in the block
            noisy = t.clamp(block_of(self.model(w), self.layout, t), -OBS_CLIP, OBS_CLIP)
            ok = t.isfinite(w).all(dim=1) & t.isfinite(noisy).all(dim=1) & t.isfinite(obs[:, a:b]).all(dim=1)     # a non-finite row is counted, not folded into the statistics
            n_ok = ok.sum()
            self.n_obs += w.shape[0]
            self.n_nonfinite += w.shape[0] - n_ok
            if bool(n_ok):
                wo, co, no, bo = w[ok], clean[ok], noisy[ok], obs[ok][:, a:b]
                self.chan_max = t.maximum(self.chan_max, (bo - co).abs().max().double().reshape(1))
                err = (no - co).norm(dim=1)
                wn = t.linalg.norm(wo, dim=1)
                self.w_sum += wn.double().sum()
                self.e_sum += err.double().sum()
                self.e_max = t.maximum(self.e_max, err.max().double().reshape(1))
                self.w_hist += t.bincount(t.bucketize(wn, self._w_edges, right=True) - 1, minlength=len(W_EDGES)).double()
                self.e_hist += t.bincount(t.bucketize(err, self._e_edges, right=True) - 1, minlength=len(E_EDGES)).double()
            if self.mode == "shadow":
                return out
            new = obs.clone()
            new[:, a:b] = noisy
            return {"policy": t.nan_to_num(t.clamp(new, -10, 10))}

    # -- record -----------------------------------------------------------------------------------------------------------
    def stats(self):
        n_all = float(self.n_obs.item())
        n = n_all - float(self.n_nonfinite.item())                      # the statistics are over the finite rows
        wh = [float(x) for x in self.w_hist.tolist()]
        eh = [float(x) for x in self.e_hist.tolist()]

        def below(edge):
            return sum(c for e, c in zip(W_EDGES, wh) if e < edge) / n if n else None
        return dict(n_obs=n_all, n_nonfinite=float(self.n_nonfinite.item()), n_resets=float(self.n_resets.item()), w_edges=list(W_EDGES), w_hist=wh, e_edges=list(E_EDGES), e_hist=eh,
                    w_mean=(float(self.w_sum.item()) / n) if n else None, err_mean=(float(self.e_sum.item()) / n) if n else None,
                    err_max=float(self.e_max.item()), channel_check_max_abs=float(self.chan_max.item()),
                    share_w_below_0p05=below(0.05), share_w_below_0p2=below(0.2), share_w_below_0p5=below(0.5))


def install(raw_env, mode, noise_mod=None, torch=None, task="Isaac-Uav-S3-Figure8-v0"):
    """Install the hooks on a DirectRLEnv instance; returns the GyroNoise (its .spec and .stats() go to the record)."""
    if torch is None:
        import torch as _t
        torch = _t
    if noise_mod is None:
        import isaaclab.utils.noise as noise_mod            # noqa: PLC0415  (the real one; needs no Kit)
    return GyroNoise(raw_env, mode, noise_mod, torch, task)


def selfcheck(noise_mod, torch, device="cpu", n_envs=4096, n_resets=200):
    """The checks of PREREG section 7.2 on a noise module: white sigma within 3%, bias inside +-b_max after many resets (no accumulation),
    zero-noise identity. Returns a dict; raises AssertionError on a failure."""
    f = 30.0
    sg, bm = sigma_for(f), bias_max_rad()
    m = build_noise_model(noise_mod, sg, bm, n_envs, device)
    x = torch.zeros((n_envs, 3), device=device)
    for _ in range(n_resets):
        m.reset()
    bias = m._bias.clone()
    assert bias.shape == (n_envs, 3), f"bias shape {tuple(bias.shape)}"
    assert float(bias.abs().max()) <= bm + 1e-9, f"bias outside +-b_max after {n_resets} resets: {float(bias.abs().max())} > {bm}"
    assert float(bias.abs().max()) >= 0.95 * bm, "bias does not fill the registered range"
    y = m(x) - bias
    sd = float(y.std())
    assert abs(sd - sg) / sg < 0.03, f"white sigma {sd} vs {sg}"
    m0 = build_noise_model(noise_mod, 0.0, 0.0, 8, device)
    z = torch.randn((8, 3), device=device)
    assert torch.equal(m0(z), z), "sigma = bias = 0 does not leave the data unchanged"
    return dict(sigma=sg, bias_max=bm, std_measured=sd, bias_abs_max=float(bias.abs().max()), n_envs=n_envs, n_resets=n_resets)
