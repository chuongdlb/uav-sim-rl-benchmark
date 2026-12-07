import os, subprocess, sys, textwrap
import numpy as np
import pytest
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim2sim as S
import s2s_transfer as T


def test_il_moment_batch_is_the_exact_inverse_of_the_rotor_map_and_stays_in_the_box():
    rng = np.random.default_rng(1)
    a = rng.uniform(-1, 1, (64, 4))
    m = T.il_moment_from_rotor_batch(a)
    assert np.all(np.abs(m) <= 1 + 1e-12)
    for i in range(64):
        assert np.allclose(m[i], S.il_moment_from_rotor(a[i]), atol=1e-12)
        assert np.allclose(S.il_rotor_from_moment(*m[i]), a[i], atol=1e-12)


def test_channel_order_gpb_to_il_matches_the_measured_signatures():
    g = np.array([[-1, -1, -1], [-1, 1, 1], [1, 1, -1], [1, -1, 1]], float)            # data/step0/mixer_gpb.json, normalised
    il = np.array([[S.IL_Y[k], -S.IL_X[k], S.IL_S[k]] for k in range(4)], float)
    q = S.find_channel_map(g, il)
    assert q == (3, 2, 1, 0)
    a = np.eye(4)[None, 0]
    assert np.array_equal(T.to_il_order(a, q), [[0, 0, 0, 1]])
    # a gpb command on channel i, mixed into IsaacLab, produces the same body-torque sign pattern as on gpb
    for i in range(4):
        a = np.zeros((1, 4)); a[0, i] = 1.0
        m = T.il_moment_from_rotor_batch(T.to_il_order(a, q))[0]
        assert np.sign(m[1:]) @ np.sign(g[i]) == 3


STUB = textwrap.dedent('''
    import pickle, struct, sys
    def recv():
        h = sys.stdin.buffer.read(8)
        if len(h) < 8: return None
        (n,) = struct.unpack("<Q", h); return pickle.loads(sys.stdin.buffer.read(n))
    def send(o):
        b = pickle.dumps(o, protocol=4); sys.stdout.buffer.write(struct.pack("<Q", len(b)) + b); sys.stdout.buffer.flush()
    init = recv(); send({"ready": True, "obs_dim": 5})
    while True:
        m = recv()
        if m is None or m["cmd"] == "bye": break
        import numpy as np
        send({"action": np.tile(np.array([[0.1, 0.2, 0.3, 0.4]], np.float32), (len(m["pos"]), 1))})
''')


def test_the_server_protocol_round_trips_with_a_stub(tmp_path):
    p = tmp_path / "stub.py"; p.write_text(STUB)
    srv = T.Server([sys.executable, str(p)], dict(n=3))
    srv.send(dict(cmd="act", pos=np.zeros((3, 3))))
    r = srv.recv()
    assert r["action"].shape == (3, 4) and np.allclose(r["action"][0], [0.1, 0.2, 0.3, 0.4])
    srv.close()


def test_hub_patch_is_confined_to_the_transfer_flag():
    import subprocess, hashlib
    # the stage-1 hub is FROZEN evidence (its sha is in data/HUB_SHA256SUMS): the files in hub/ must still match their own manifest (the shared modules have grown since, so no regeneration check)
    for l in open(os.path.join(HERE, "hub", "HUB_SHA256SUMS")).read().split("\n"):
        if l:
            h, n = l.split()
            assert hashlib.sha256(open(os.path.join(HERE, "hub", n), "rb").read()).hexdigest() == h, n
    d = subprocess.run([sys.executable, os.path.join(HERE, "make_hub.py"), "--diff"], capture_output=True, text=True).stdout
    added = [l[1:] for l in d.splitlines() if l.startswith("+") and not l.startswith("+++")]
    code = [l for l in added if l.strip() and not l.strip().startswith("#")]
    # every added statement is an argparse declaration, inside `if args.transfer_ckpt:` (indented under it), or the guarded record
    assert any("--transfer_ckpt" in l for l in code)
    top = [l for l in code if not l.startswith((" ", "\t"))]
    ok_top = ("parser.add_argument", "if args.transfer_ckpt:", "TRANSFER_POLICIES = []")
    assert all(l.startswith(ok_top) for l in top), [l for l in top if not l.startswith(ok_top)]


def test_readout_reports_classes_counts_and_the_signflip_floor(tmp_path):
    import json, csv, s2s_readout as R
    ps = tmp_path / "per_seed.csv"
    with open(ps, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["sim", "scenario", "algo", "seed", "value"])
        for k, v in zip(range(1, 6), (100, 100, 100, 100, 100)): w.writerow(["gpb", "S1", "ppo", k, v])
        for k, v in zip(range(1, 6), (0, 100, 0, 100, 100)): w.writerow(["gpb", "S4", "ppo", k, v])
    ev = tmp_path / "eval"; ev.mkdir()
    for k in range(1, 6):
        json.dump({"reach_success_rate": 0.0}, open(ev / f"gpb_S1_ppo_s{k}__ilmatrix.json", "w"))
        json.dump({"completion_rate": 100.0 if k > 2 else 0.0}, open(ev / f"gpb_S4_ppo_s{k}__ilmatrix.json", "w"))
    t = R.report(str(ev), str(ps), "gpb", "X", ["S1", "S4"])
    assert "class: DETECTED_LOWER" in t and "no loss at all on this source cell" in t and "sign-flip p 0.0625" in t


def test_stage3_wrench_to_rotor_map_is_the_exact_inverse_and_counts_clamps():
    import s2s_gpb_target3 as T3
    rng = np.random.default_rng(3)
    for _ in range(100):
        a = rng.uniform(-1.3, 1.3, 4)
        assert np.allclose(T3.rotor_from_wrench(a), S.il_rotor_from_moment(*np.clip(a, -1, 1)), atol=1e-12)
    m = T3.TransferModel3.__new__(T3.TransferModel3)
    m.steps = m.clamped = 0; m.max_abs = 0.0
    assert np.all(m.map_action([0.0, 0.0, 0.0, 0.0]) == 0.0) and m.clamped == 0
    out = m.map_action([0.9, 0.5, 0.5, 0.5])                     # |c|+|r|+|p|+|y| > 1: one rotor leaves the box
    assert np.max(np.abs(out)) == 1.0 and m.clamped == 1 and m.steps == 2 and m.stats()["clamp_fraction"] == 0.5
