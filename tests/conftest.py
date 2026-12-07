"""Test path shim for the release layout. The tests were written against the training tree (modules side by side, canonical file names); here the modules sit in
harness/, analysis/ and plant/ and some carry the sha8 of the recorded version in their name. This file puts the directories on sys.path and, in a temporary
directory, links the canonical names (ablation_train.py -> harness/cpu/trainers/ablation_train.<sha8>.py, ...) so the imports resolve. It changes no file in the tree."""
import os, sys, tempfile, atexit, shutil, glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_tmp = tempfile.mkdtemp(prefix="release_shim_")
atexit.register(shutil.rmtree, _tmp, ignore_errors=True)

def _link(canonical, pattern):
    hits = sorted(glob.glob(os.path.join(ROOT, pattern)))
    if hits and not os.path.exists(os.path.join(_tmp, canonical)):
        os.symlink(hits[0], os.path.join(_tmp, canonical))

_link("ablation_train.py", "harness/cpu/trainers/ablation_train.0f9575bd.py")
_link("train_v6_isaac_sb3.py", "harness/il/train_v6_isaac_sb3.248f0f5c.py")
_link("eval_v6_isaac_sb3.py", "harness/il/evaluators/eval_v6_isaac_sb3.0d6a7976.py")
_link("il_course_arm.py", "harness/il/il_course_arm.*.py")
_link("il_task_arm.py", "harness/il/il_task_arm.*.py")
for p in (_tmp, "harness/cpu", "harness/il", "harness/pas", "analysis", "analysis/plots", "sim2sim", "plant/pas", "plant/cf", "plant/fm", "plant/il",
          "plant/gpb/DRL-Drones", "tests/harness", "tests/analysis"):
    q = p if os.path.isabs(p) else os.path.join(ROOT, p)
    if os.path.isdir(q) and q not in sys.path:
        sys.path.insert(0, q)

# test files that read result tables or payloads (not part of this repository) are not collected when their inputs are absent
_needs = os.path.join(ROOT, "tests", "needs_inputs.txt")
collect_ignore = []
if os.path.exists(_needs):
    for line in open(_needs).read().split("\n"):
        if line.strip() and not os.path.exists(os.path.join(ROOT, "analysis", "inputs", "tables", "rubric.json")):
            collect_ignore.append(os.path.join(ROOT, line.strip()))
