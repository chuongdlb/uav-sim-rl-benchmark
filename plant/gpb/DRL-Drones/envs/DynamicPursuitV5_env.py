"""Canonical-geometry Dynamic Pursuit variants for the v5-extension campaign (S8).

Convergence edits per experiments/scenarios.md "v5-extension canonical convergence
decisions" (majority / minimal-edit; gpb is the S8 outlier):

  1. Drone spawns at the ARENA CENTRE (4,4,1). gpb's native [-1,9]^2 target wall is
     already a +/-5 m box centred on (4,4), and its [3,7]^2 target spawn is the
     canonical +/-3 m box around that same centre -- the actual native outlier is the
     drone starting at the corner (0,0,1) while cf/fm start at their arena centre.
     Moving the spawn is task-isometric to recentring every constant (physics is
     translation-invariant). Absolute-position observation values shift, which is
     acceptable because native observations are by design NOT harmonized in this
     campaign (obs_canon:false; part of the simulator-specific residual bundle).
  2. Planar target motion (vz = 0), matching cf/fm.
  3. OBSTACLE_RADIUS 0.2 -> 0.3, matching cf/fm/IsaacLab.
  4. Target spawn box recentred + widened to wall-centre +/-3 m. Native gpb spawns
     the target in [3,7]^2 = (5,5)+/-2 -- off the wall centre AND narrower than the
     cf/fm canonical box (their spawn is arena-centre +/-3). Caught by the S8
     pre-flight smoke (drone-to-box-centre offset 1.47 m ~= ||(4,4)-(5,5)||).
     Target z spawn keeps the native [1.0,1.5] range (no cross-sim majority for z;
     cf [0.5,2.5], fm [1,3], il [1.25,1.75] -- documented residual).
  5. Obstacle CENTRES re-drawn per episode (added 2026-07-12). Native gpb anchors
     all 10 moving obstacles to the fixed OBSTACLE_CENTERS_INIT array forever --
     only the motion params (speed/amplitude/axis/phase/orbit radius/angle) are
     re-drawn each episode. fm and IsaacLab re-draw the centres too, so the fixed
     layout was an unharmonized S8 confound (a policy can memorize where the
     obstacle lanes are). Centres are now sampled around ARENA_CENTRE_xy with
     fm's offset ranges (flightmare_gym/scenarios/dynamic_pursuit.py
     _reset_obstacles): oscillator bases U(-4,4)^2, orbit centres U(-3,3)^2.
     z stays 0, preserving the native convention -- gpb obstacles are
     ground-anchored full-height cylinders (_updateObstacles forces z=0 and
     obstacle distances are computed in XY against the cylinder), so fm's
     z ~ U(1,3) does not transfer (documented residual). Motion-param ranges
     stay native (already per-episode randomized).

The native DynamicPursuit*_env.py files are deliberately untouched: they back the
already-reported native RQ1/RQ2 matrix."""
import numpy as np
import pybullet as p

from envs.DynamicPursuitPPO_env import DynamicPursuitAviary
from envs.DynamicPursuitTD3_env import DynamicPursuitTD3Aviary


class _CanonicalPursuitMixin:
    OBSTACLE_RADIUS = 0.3                       # canonical (cf/fm/IsaacLab)
    ARENA_CENTRE = np.array([4.0, 4.0, 1.0])    # centre of the native [-1,9]^2 target wall

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # BaseAviary re-places the drone at INIT_XYZS in reset()._housekeeping,
        # so overriding after construction moves every episode's spawn.
        self.INIT_XYZS = np.array([self.ARENA_CENTRE.copy()])

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        # Canonical target respawn: wall-centre +/-3 m box, planar initial velocity.
        # (Native spawn is [3,7]^2 with a 3-D velocity; see module docstring #1/#2/#4.)
        # One generator per instance, re-seeded only when a seed is actually passed.
        # default_rng(seed) here re-drew from OS entropy on every bare reset() -- and
        # ablation_eval calls reset() bare for all 100 episodes, so only episode 1 was
        # ever reproducible. Persisting it makes the whole sequence replay from one seed.
        if seed is not None or getattr(self, "_field_rng", None) is None:
            self._field_rng = np.random.default_rng(seed)
        rng = self._field_rng
        self.target_position = np.array([
            self.ARENA_CENTRE[0] + rng.uniform(-3.0, 3.0),
            self.ARENA_CENTRE[1] + rng.uniform(-3.0, 3.0),
            rng.uniform(1.0, 1.5),               # native z spawn range
        ], dtype=np.float64)
        self.prev_target_position = self.target_position.copy()
        self.target_speed = rng.uniform(0.3, 0.8)
        angle0 = rng.uniform(0, 2 * np.pi)
        self.target_velocity = self.target_speed * np.array([
            np.cos(angle0), np.sin(angle0), 0.0])
        self.target_direction_timer = rng.uniform(3.0, 8.0)
        self.prev_distance_to_target = float(np.linalg.norm(
            self.INIT_XYZS[0] - self.target_position))  # native reset hardcodes (0,0,1)
        # Canonical obstacle-centre respawn (docstring #5): native super().reset()
        # has just anchored the centres to the fixed OBSTACLE_CENTERS_INIT and
        # drawn the motion params; re-draw only the centres, fm offset ranges
        # around the arena centre, z kept at 0 (native ground-cylinder convention).
        centres = np.zeros_like(self.obstacle_centers)
        centres[:5, :2] = self.ARENA_CENTRE[:2] + rng.uniform(-4.0, 4.0, (5, 2))   # oscillators
        centres[5:, :2] = self.ARENA_CENTRE[:2] + rng.uniform(-3.0, 3.0, (5, 2))   # orbiters
        self.obstacle_centers = centres
        self._clear_spawn_obstacles()             # s8-spawnfix: no obstacle may sit on the drone's spawn at the first control step
        self.obstacle_positions = self.obstacle_centers.copy()
        self.obstacle_prev_positions = self.obstacle_centers.copy()
        return self._computeObs(), info          # obs must reflect the canonical target

    # ---- s8-spawnfix (the PI 2026-11-27) --------------------------------------------------------------------------------------------------------------------------
    # The re-drawn obstacle field (docstring item 5) is ground-anchored full-height cylinders measured in XY, and the drone spawns at the arena centre. An obstacle whose
    # position after the first control-step update lies within OBSTACLE_RADIUS + OBSTACLE_COLLISION_DISTANCE of the spawn ends the episode at step 1 (-150, obstacle_collision:
    # DynamicPursuitPPO_env L577-581, L623-628): about one reset in five. The other four stacks' S8 reset code has no spawn-clearance rule (fm _reset_obstacles, cf
    # _resample_obstacles_for_indices, IsaacLab s8 env, pas: read 2026-11-27), so the clearance is gpb's own collision geometry plus the spawn jitter and a margin:
    #     SPAWN_CLEARANCE = OBSTACLE_RADIUS 0.3 + OBSTACLE_COLLISION_DISTANCE 0.25 + SPAWN_JITTER_M 0.1 * sqrt(2) + SPAWN_MARGIN_M 0.1 = 0.7914 m.
    # Only an obstacle inside the clearance is re-drawn, from the SAME ranges (oscillators U(-4, 4)^2, orbiters U(-3, 3)^2 around the arena centre), from a child generator spawned
    # from self._field_rng (Generator.spawn advances no draw of the parent stream), so every reset that was already clear keeps its layout, and every later reset of a seeded
    # sequence draws exactly what it drew before. Reward, termination, motion and every other draw are untouched.
    SPAWN_JITTER_M = 0.1
    SPAWN_MARGIN_M = 0.1

    @property
    def SPAWN_CLEARANCE(self):
        return self.OBSTACLE_RADIUS + self.OBSTACLE_COLLISION_DISTANCE + self.SPAWN_JITTER_M * np.sqrt(2.0) + self.SPAWN_MARGIN_M

    def _xy_after_first_update(self, i):
        """XY position obstacle i has after the first `_updateObstacles` (the base class's own formulas, without its side effects)."""
        c = self.obstacle_centers[i]
        if self.obstacle_motion_type[i] == 'oscillate':
            ph = self.obstacle_phases[i] + self.obstacle_speeds[i] * self.CTRL_TIMESTEP / max(self.obstacle_amplitudes[i], 0.01)
            xy = np.array(c[:2], dtype=np.float64)
            xy[self.obstacle_axes[i]] += self.obstacle_amplitudes[i] * np.sin(ph * 2 * np.pi)
            return xy
        ang = self.obstacle_angles[i] + self.obstacle_speeds[i] * self.CTRL_TIMESTEP / max(self.obstacle_orbit_radii[i], 0.01)
        return np.array([c[0] + self.obstacle_orbit_radii[i] * np.cos(ang), c[1] + self.obstacle_orbit_radii[i] * np.sin(ang)], dtype=np.float64)

    def _clear_spawn_obstacles(self):
        spawn = np.asarray(self.INIT_XYZS[0][:2], dtype=np.float64)
        redraws = 0
        for i in range(self.NUM_MOVING_OBSTACLES):
            tries = 0
            while float(np.linalg.norm(self._xy_after_first_update(i) - spawn)) < self.SPAWN_CLEARANCE:
                child = self._field_rng.spawn(1)[0]
                half = 4.0 if i < 5 else 3.0
                self.obstacle_centers[i, :2] = self.ARENA_CENTRE[:2] + child.uniform(-half, half, 2)
                redraws += 1
                tries += 1
                if tries > 1000:
                    raise RuntimeError("s8-spawnfix: no clear obstacle centre found in 1000 draws")
        self.last_reset_spawn_redraws = redraws
        self.spawn_redraws_total = getattr(self, "spawn_redraws_total", 0) + redraws

    def _updateTarget(self):
        """Native body with the z velocity component removed (planar canonical)."""
        self.prev_target_position = self.target_position.copy()
        self.target_direction_timer -= self.CTRL_TIMESTEP
        if self.target_direction_timer <= 0:
            # Same generator as the reset draw above, not the global np.random, so the
            # target's mid-episode course changes replay with the rest of the episode.
            rng = getattr(self, "_field_rng", None)
            if rng is None:
                rng = self._field_rng = np.random.default_rng()
            angle = rng.uniform(0, 2 * np.pi)
            self.target_velocity = self.target_speed * np.array([
                np.cos(angle), np.sin(angle), 0.0
            ])
            self.target_direction_timer = rng.uniform(3.0, 8.0)

        new_pos = self.target_position + self.target_velocity * self.CTRL_TIMESTEP
        new_pos = np.clip(new_pos, [-1.0, -1.0, 0.5], [9.0, 9.0, 2.5])
        for dim, (lo, hi) in enumerate(zip([-1.0, -1.0, 0.5], [9.0, 9.0, 2.5])):
            if new_pos[dim] <= lo or new_pos[dim] >= hi:
                self.target_velocity[dim] *= -1.0
        self.target_position = np.clip(new_pos, [-1.0, -1.0, 0.5], [9.0, 9.0, 2.5])

        if getattr(self, "_gui_enabled", False) and getattr(self, "target_visual_id", -1) >= 0:
            p.resetBasePositionAndOrientation(
                self.target_visual_id,
                self.target_position.tolist(),
                [0, 0, 0, 1],
                physicsClientId=self.CLIENT
            )


class DynamicPursuitV5Aviary(_CanonicalPursuitMixin, DynamicPursuitAviary):
    """S8 canonical-geometry variant of the PPO observation env."""


class DynamicPursuitV5TD3Aviary(_CanonicalPursuitMixin, DynamicPursuitTD3Aviary):
    """S8 canonical-geometry variant of the TD3 observation env."""
