"""The IsaacLab launch record must actually launch.

training/il/chains/il_v5_canonical_launch.sh is the only written record of how the
IsaacLab column was trained -- none of the values are the trainer's defaults. It named
two task IDs that are not registered anywhere (Isaac-Uav-S6-ObstacleGates-v0,
Isaac-Uav-S7-Maze-v0), so those two scenarios died on gymnasium.error.NameNotFound, and
it omitted the moment_scale override, which silently trains a different airframe (the env
ships 0.01, every canonical run used 0.001).

Checked by text, so it runs on macOS with no simulator installed.
"""
import re
import subprocess
import sys
from pathlib import Path

import pytest


def _repo_root():
    for p in Path(__file__).resolve().parents:
        if (p / ".git").exists():
            return p
    raise RuntimeError("no .git marker above this test")


ROOT = _repo_root()
CHAIN = ROOT / "training" / "il" / "chains" / "il_v5_canonical_launch.sh"
ENVS = ROOT / "uav_envs"
SCENARIOS = [f"S{i}" for i in range(1, 9)]


@pytest.fixture(scope="module")
def emitted():
    out = subprocess.run(["bash", str(CHAIN), "--print-all"],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    lines = [l for l in out.stdout.splitlines() if l.strip()]
    assert lines, "the launch record emitted nothing"
    return lines


@pytest.fixture(scope="module")
def registered():
    ids = set()
    for f in ENVS.rglob("*.py"):
        ids.update(re.findall(r'id\s*=\s*"(Isaac-Uav-[^"]+)"', f.read_text()))
    assert ids, "no gym.register ids found under uav_envs/"
    return ids


def test_every_emitted_task_is_registered(emitted, registered):
    used = {m.group(1) for l in emitted for m in [re.search(r"--task (\S+)", l)] if m}
    assert used, "no --task in the emitted commands"
    missing = sorted(used - registered)
    assert not missing, f"emitted task id(s) not registered under uav_envs/: {missing}"


def test_all_eight_scenarios_are_covered(emitted, registered):
    used = {m.group(1) for l in emitted for m in [re.search(r"--task (\S+)", l)] if m}
    for sc in SCENARIOS:
        assert any(f"-{sc}-" in t for t in used), f"{sc} missing from the launch record"


def test_every_command_pins_the_airframe(emitted):
    """moment_scale defaults to 0.01; the canonical column ran 0.001."""
    for line in emitted:
        assert '"moment_scale":0.001' in line, f"airframe override missing: {line[:90]}"


def test_s6_cuts_the_obstacle_field(emitted):
    s6 = [l for l in emitted if "-S6-" in l]
    assert s6
    for line in s6:
        assert '"num_obstacles":15' in line, f"S6 obstacle count missing: {line[:90]}"


def test_only_s6_overrides_the_obstacle_count(emitted):
    for line in emitted:
        if "-S6-" not in line:
            assert "num_obstacles" not in line


def test_reward_modes_match_the_column(emitted):
    for line in emitted:
        want = "absclip" if ("-S3-" in line or "-S8-" in line) else "dnorm"
        assert f"--reward_mode {want}" in line, f"wrong reward mode: {line[:90]}"


def test_budget_and_rollout_shape(emitted):
    for line in emitted:
        assert "--timesteps 5000000" in line
        if "--algo ppo" in line:
            assert "--num_envs 128" in line and "--n_steps 64" in line
        else:
            assert "--num_envs 64" in line and "--batch_size 256" in line


def test_an_unknown_scenario_is_refused():
    out = subprocess.run(["bash", str(CHAIN), "S9", "ppo", "1"],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode != 0
