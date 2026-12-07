"""The two ends and the eight flags of the S1/S2 collapse grid (IL_S6_DEPTH_PLAN.md section 31). Standard library ONLY, so the generated trainer (train_grid_ppo.py, imported before Kit
boots), the launcher, the readout tool and the tests all read the SAME numbers.

Two recipes, each reproducing one end of the grid EXACTLY (test_grid_recipe.py runs the original code blocks against these numbers):
  r256  the recipe of resultsV3/arms/il_ppo_256x16 = the parent trainer b2b57be0's PPO branch with `--num_envs 256` and its other defaults: 256 environments x 16 steps (rollout 4096),
        batch = the largest power-of-two divisor of the rollout up to 4096 (one mini-batch), 10 epochs, lr 3e-4, gamma 0.99, lambda 0.95, clip 0.2, entropy 0.01, value 0.5,
        gradient clip 0.5, [256, 256, 128] heads, Tanh, orthogonal initialisation OFF, no reward normalisation.
  p1    the P1 config of native_config.py as train_state_ppo.py builds it: 2048 environments x 24 steps (rollout 49,152), 4 mini-batches (12,288), 5 epochs, lr 3e-4, gamma 0.99,
        lambda 0.95, clip 0.2, entropy 0, value 1.0, gradient clip 1.0, [256, 256, 128] pi and vf heads, ELU, initial std 1.0, SB3's default (orthogonal) initialisation, and
        VecNormalize(norm_obs False, norm_reward True, clip_reward 10, gamma 0.99) on the reward.
The eight flags, the only ways a grid cell leaves its recipe: num_envs, n_steps, reward_norm (on|off), ent_coef, vf_coef, max_grad_norm, activation (tanh|elu), ortho (on|off).
Plan 32 (the reverse grid) adds two more, the update structure: n_epochs (epochs per iteration) and minibatches (mini-batches per iteration; the batch is then rollout / minibatches and must
divide it). They are appended at the END of FLAGS, so every command line of the first eight flags is unchanged, and a cell that passes neither keeps its recipe's structure bit for bit.
Derived, never free (unless one of the two update-structure flags is passed): for p1 the batch is rollout / 4 (the 4 mini-batches and the 5 epochs of P1 are kept whatever n_steps and num_envs are, so a cell has 20 gradient steps per
iteration); for r256 the batch is the parent's rule (one mini-batch at rollout <= 4096 and 10 epochs: 10 gradient steps per iteration). Everything else (learning rate, gamma, lambda,
clip, target_kl, heads, initial std, checkpoint cadence, the environment, the reward install, the jitter) is the recipe's and cannot be changed from the command line.
"""
import copy

RECIPES = ("r256", "p1")
ACTIVATIONS = ("tanh", "elu")
HEADS = [256, 256, 128]
BATCH_CAP = 4096          # the parent trainer's cap on the power-of-two batch

R256 = {
    "recipe": "r256", "num_envs": 256, "n_steps": 16, "n_epochs": 10, "learning_rate": 3e-4, "gamma": 0.99, "gae_lambda": 0.95, "clip_range": 0.2,
    "ent_coef": 0.01, "vf_coef": 0.5, "max_grad_norm": 0.5, "target_kl": None, "activation": "tanh", "ortho_init": False, "log_std_init": None,
    "net_arch": list(HEADS), "reward_norm": None, "minibatches": None,
}
P1 = {
    "recipe": "p1", "num_envs": 2048, "n_steps": 24, "n_epochs": 5, "learning_rate": 3e-4, "gamma": 0.99, "gae_lambda": 0.95, "clip_range": 0.2,
    "ent_coef": 0.0, "vf_coef": 1.0, "max_grad_norm": 1.0, "target_kl": None, "activation": "elu", "ortho_init": None, "log_std_init": 0.0,
    "net_arch": {"pi": list(HEADS), "vf": list(HEADS)},
    "reward_norm": {"norm_obs": False, "norm_reward": True, "clip_reward": 10.0, "gamma": 0.99}, "minibatches": 4,
}
BASE = {"r256": R256, "p1": P1}
FLAGS = ("num_envs", "n_steps", "reward_norm", "ent_coef", "vf_coef", "max_grad_norm", "activation", "ortho", "n_epochs", "minibatches")


def _batch_r256(rollout):
    b = BATCH_CAP
    while rollout % b != 0:
        b //= 2
    return max(b, 1)


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def resolve(recipe, num_envs=None, n_steps=None, reward_norm=None, ent_coef=None, vf_coef=None, max_grad_norm=None, activation=None, ortho=None, n_epochs=None, minibatches=None):
    """The fully resolved settings of one cell: the recipe's numbers with the (at most ten) flags applied. Raises ValueError for anything outside the grid's vocabulary.
    `overrides` lists the flags that were passed (None means "not passed"), whether or not they equal the recipe's value."""
    if recipe not in RECIPES:
        raise ValueError(f"recipe must be one of {RECIPES}, got {recipe!r}")
    r = copy.deepcopy(BASE[recipe])
    ov = {}
    if num_envs is not None:
        if not _is_int(num_envs) or num_envs < 1:
            raise ValueError(f"num_envs must be a positive integer, got {num_envs!r}")
        r["num_envs"] = num_envs
        ov["num_envs"] = num_envs
    if n_steps is not None:
        if not _is_int(n_steps) or n_steps < 1:
            raise ValueError(f"n_steps must be a positive integer, got {n_steps!r}")
        r["n_steps"] = n_steps
        ov["n_steps"] = n_steps
    if reward_norm is not None:
        if reward_norm not in ("on", "off"):
            raise ValueError(f"reward_norm must be 'on' or 'off', got {reward_norm!r}")
        r["reward_norm"] = copy.deepcopy(P1["reward_norm"]) if reward_norm == "on" else None
        ov["reward_norm"] = reward_norm
    for name, val in (("ent_coef", ent_coef), ("vf_coef", vf_coef), ("max_grad_norm", max_grad_norm)):
        if val is not None:
            if not _is_num(val) or val < 0 or val != val or val in (float("inf"),):
                raise ValueError(f"{name} must be a finite number >= 0, got {val!r}")
            r[name] = float(val)
            ov[name] = float(val)
    if activation is not None:
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}, got {activation!r}")
        r["activation"] = activation
        ov["activation"] = activation
    if ortho is not None:
        if ortho not in ("on", "off"):
            raise ValueError(f"ortho must be 'on' or 'off', got {ortho!r}")
        r["ortho_init"] = (ortho == "on")
        ov["ortho"] = ortho
    if n_epochs is not None:
        if not _is_int(n_epochs) or n_epochs < 1:
            raise ValueError(f"n_epochs must be a positive integer, got {n_epochs!r}")
        r["n_epochs"] = n_epochs
        ov["n_epochs"] = n_epochs
    if minibatches is not None:
        if not _is_int(minibatches) or minibatches < 1:
            raise ValueError(f"minibatches must be a positive integer, got {minibatches!r}")
        ov["minibatches"] = minibatches
    rollout = r["num_envs"] * r["n_steps"]
    if minibatches is not None:
        if rollout % minibatches != 0:
            raise ValueError(f"rollout {rollout} is not divisible by {minibatches} mini-batches")
        r["minibatches"] = minibatches
        batch = rollout // minibatches
    elif recipe == "p1":
        if rollout % r["minibatches"] != 0:
            raise ValueError(f"rollout {rollout} is not divisible by {r['minibatches']} mini-batches")
        batch = rollout // r["minibatches"]
    else:
        batch = _batch_r256(rollout)
        r["minibatches"] = rollout // batch if rollout % batch == 0 else None
    r.update(rollout=rollout, batch_size=batch, grad_steps_per_iteration=r["n_epochs"] * (rollout // batch), overrides=ov)
    return r


def ppo_kwargs(r):
    """The PPO(...) keyword arguments of a resolved cell (without policy, env, policy_kwargs, seed, device); target_kl is always passed (None is SB3's default)."""
    return dict(learning_rate=r["learning_rate"], n_steps=r["n_steps"], batch_size=r["batch_size"], n_epochs=r["n_epochs"], gamma=r["gamma"], gae_lambda=r["gae_lambda"],
                clip_range=r["clip_range"], ent_coef=r["ent_coef"], vf_coef=r["vf_coef"], max_grad_norm=r["max_grad_norm"], target_kl=r["target_kl"])


def policy_spec(r):
    """The policy_kwargs of a resolved cell with the activation as a NAME ('tanh' | 'elu'; the trainer maps it to torch.nn.Tanh / torch.nn.ELU). ortho_init and log_std_init
    are present only where the original recipe passes them (r256 passes ortho_init, p1 passes log_std_init; an explicit `ortho` flag adds ortho_init to either)."""
    spec = {"net_arch": copy.deepcopy(r["net_arch"]), "activation": r["activation"]}
    if r["ortho_init"] is not None:
        spec["ortho_init"] = r["ortho_init"]
    if r["log_std_init"] is not None:
        spec["log_std_init"] = r["log_std_init"]
    return spec


def iterations(budget, r):
    """Whole PPO iterations that reach `budget` transitions (rounded up), each collecting rollout transitions."""
    return -(-budget // r["rollout"])
