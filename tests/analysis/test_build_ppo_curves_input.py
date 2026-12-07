"""build_ppo_curves_input: the 160 CPU-stack curves are taken only when every file's sha256 matches SHA256SUMS and MANIFEST.tsv, its
run is the matrix's run, and its steps and shape are the EvalCallback's; the IsaacLab TSV is all 40 runs x 20 steps or a refusal; a
missing TSV is recorded as absent. Fake source trees only (no real results path)."""
import hashlib
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_ppo_curves_input as B  # noqa: E402


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def fake_cpu(tmp, tweak=None):
    """160 evaluations.npz with return = step / 1000 + seed (so every mean is known), MANIFEST.tsv and SHA256SUMS; tweak(name, d)
    may change a file's arrays before it is written. Returns (dir, matrix run dirs)."""
    d = tmp / "cpu"
    d.mkdir()
    man, sums, mdirs = ["run\thost_A_path\tsha256\ttimesteps\tlocal_source\tsha_check"], [], {}
    for sim in B.CPU_SIMS:
        for sc in B.SCENS:
            for s in B.SEEDS:
                name = B.run_name(sim, sc, s)
                arr = {"timesteps": B.CPU_STEPS.copy(),
                       "results": np.repeat((B.CPU_STEPS / 1000.0 + int(s))[:, None], 10, axis=1),
                       "ep_lengths": np.full((len(B.CPU_STEPS), 10), 600)}
                if tweak:
                    tweak(name, arr)
                (d / name).mkdir()
                p = d / name / "evaluations.npz"
                np.savez(p, **arr)
                h = _sha(p)
                rd = f"/home/x/tree/{name}"
                man.append(f"{name}\t{rd}/evaluations.npz\t{h}\tx\tx\tOK")
                sums.append(f"{h}  {name}/evaluations.npz")
                mdirs[name] = rd
    (d / "MANIFEST.tsv").write_text("\n".join(man) + "\n")
    (d / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    return str(d), mdirs


def fake_il(tmp, drop=None, bad_scen=False):
    p = tmp / "il_ladder_curve.tsv"
    lines = ["run\tscenario\tseed\tstep\tmean_return\tsd_return\tn_episodes\theadline_key\theadline\tep_len\tckpt_sha256"]
    for sc in B.SCENS:
        for s in B.SEEDS:
            for k, step in enumerate(B.IL_STEPS):
                if drop == (sc, s, k):
                    continue
                scen = "S9" if (bad_scen and sc == "S2" and s == "3") else sc
                lines.append(f"il_{sc}_ppo_s{s}\t{scen}\t{s}\t{step}\t{float(k * 10 + int(s))!r}\t1.0\t10\treach\t0.0\t100.0\tab")
    p.write_text("\n".join(lines) + "\n")
    return str(p)


def test_cpu_only_build_records_il_absent(tmp_path):
    cpu, md = fake_cpu(tmp_path)
    out = B.build(cpu, str(tmp_path / "none.tsv"), md)
    meta = json.loads(str(out["meta"]))
    assert meta["il"] == "absent" and meta["il_tsv_sha256"] is None and len(meta["cpu_sha256"]) == 160
    assert not any(k.startswith("il_") for k in out)
    np.testing.assert_allclose(out["cf_S3_s2_r"], B.CPU_STEPS / 1000.0 + 2)
    assert out["cf_S3_s2_t"][0] == 15_000 and out["cf_S3_s2_t"][-1] == 4_995_000


def test_il_tsv_folds_all_40_runs(tmp_path):
    cpu, md = fake_cpu(tmp_path)
    out = B.build(cpu, fake_il(tmp_path), md)
    assert json.loads(str(out["meta"]))["il"] == "present"
    assert len([k for k in out if k.startswith("il_") and k.endswith("_r")]) == 40
    assert out["il_S5_s4_t"][-1] == 4_999_680 and out["il_S5_s4_r"][2] == 24.0


@pytest.mark.parametrize("kw", [dict(drop=("S7", "2", 19)), dict(bad_scen=True)])
def test_partial_or_mislabelled_il_is_refused(tmp_path, kw):
    cpu, md = fake_cpu(tmp_path)
    with pytest.raises(ValueError):
        B.build(cpu, fake_il(tmp_path, **kw), md)


def test_sha_mismatch_is_refused(tmp_path):
    cpu, md = fake_cpu(tmp_path)
    p = os.path.join(cpu, "fm_S4_ppo_s5", "evaluations.npz")
    d = dict(np.load(p))
    d["results"] = d["results"] + 1.0
    np.savez(p, **d)                               # bytes change, SHA256SUMS and MANIFEST.tsv do not
    with pytest.raises(ValueError, match="fm_S4_ppo_s5"):
        B.build(cpu, str(tmp_path / "none.tsv"), md)


def test_curve_of_another_run_than_the_matrix_is_refused(tmp_path):
    cpu, md = fake_cpu(tmp_path)
    md["pas_S6_ppo_s1"] = "/home/x/other_tree/pas_S6_ppo_s1"
    with pytest.raises(ValueError, match="not the matrix run"):
        B.build(cpu, str(tmp_path / "none.tsv"), md)


def test_short_or_nonfinite_curve_is_refused(tmp_path):
    def short(name, a):
        if name == "gpb_S8_ppo_s3":
            a["timesteps"], a["results"] = a["timesteps"][:-1], a["results"][:-1]

    cpu, md = fake_cpu(tmp_path, short)
    with pytest.raises(ValueError, match="gpb_S8_ppo_s3"):
        B.build(cpu, str(tmp_path / "none.tsv"), md)


def test_diff_names_a_changed_array_and_meta(tmp_path):
    cpu, md = fake_cpu(tmp_path)
    new = B.build(cpu, str(tmp_path / "none.tsv"), md)
    f = tmp_path / "x.npz"
    np.savez_compressed(f, **new)
    assert B.diff(np.load(f), new) == []
    changed = dict(new)
    changed["cf_S1_s1_r"] = new["cf_S1_s1_r"] + 1e-9
    changed["meta"] = np.array(str(new["meta"]).replace("absent", "present"))
    assert sorted(B.diff(np.load(f), changed)) == ["cf_S1_s1_r", "meta"]
