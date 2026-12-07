"""Derive a projectairsim_envs scenario from the DEPLOYED v6 CrazyFlow file, and check one against its source.

The pas scenarios are the deployed cf classes with exactly four mechanical changes (the auditor, step (a) of the
per-scenario admission): a provenance header naming the deployed md5, the base import, the base class of
every scalar class, and the CrazyFlow VecEnv tail removed. This file IS that rule, so a pas scenario is
"right" when `check` prints OK, instead of when a reader has looked at a diff.

    python3 training/pas/port_from_cf.py check <pas_file> <deployed_cf_file>     # exit 0 = byte-identical to the rule
    python3 training/pas/port_from_cf.py write <deployed_cf_file> <pas_file>     # write what the rule gives

The source is the file on host_A (~/uav_v6/crazyflow_envs), never the in-repo crazyflow_envs/, which is stale
for S4, S6 and S7 (per-axis tilt there, combined tilt deployed). analysis/inputs/pas/cf_sources/ holds the
exact deployed bytes each pas file was made from, so the check also runs where host_A cannot be reached.
"""
import ast
import difflib
import hashlib
import os
import re
import sys

HEADER = ("[ProjectAirSim] Generated from the deployed v6 crazyflow_envs/{name} (md5 {md5},\n"
          "host_A ~/uav_v6/crazyflow_envs) with only the base class swapped to PasBaseEnv and the CrazyFlow\n"
          "VecEnv section dropped. Scenario geometry, observation, termination and truncation are\n"
          "CrazyFlow's; the reward actually trained on is the hub's HarmonizedReward.\n\n")
IMPORT_OLD, IMPORT_NEW = "from .base_env import CrazyFlowBaseEnv\n", "from .base_env import PasBaseEnv\n"
CLASS_OLD = re.compile(r"^(class \w+)\(CrazyFlowBaseEnv\):", re.M)
VEC_MARK = re.compile(r"\n\n\n# -{70,}\n# Vectorized VecEnv\n# -{70,}\n")
# What the cut-off tail may contain at module level: the vec_env import and the VecEnv class line(s).
TAIL_TOP_OK = re.compile(r"^(from \.vec_env import CrazyFlowVecEnv\b.*|class \w+\(CrazyFlowVecEnv\):)$")


class PortError(ValueError):
    pass


def _cf_references(source):
    """Names in CODE (not comments or docstring prose) that still point at the CrazyFlow base or vec_env."""
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        raise PortError(f"the port does not parse: {e}")
    bad = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id in ("CrazyFlowBaseEnv", "CrazyFlowVecEnv"):
            bad.append(f"line {n.lineno}: {n.id}")
        elif isinstance(n, ast.Attribute) and n.attr in ("CrazyFlowBaseEnv", "CrazyFlowVecEnv"):
            bad.append(f"line {n.lineno}: .{n.attr}")
        elif isinstance(n, ast.ImportFrom) and ((n.module or "").endswith("vec_env") or
                                                any(a.name in ("CrazyFlowBaseEnv", "CrazyFlowVecEnv") for a in n.names)):
            bad.append(f"line {n.lineno}: import from {n.module}")
    return bad


def md5_of(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def port(cf_text, name):
    """The pas file text for deployed cf file `cf_text` named `name` (e.g. 'obstacle_nav.py')."""
    if not cf_text.startswith('"""\n'):
        raise PortError("deployed file does not open with a module docstring")
    out = '"""\n' + HEADER.format(name=name, md5=md5_of(cf_text)) + cf_text[4:]
    if out.count(IMPORT_OLD) != 1:
        raise PortError(f"expected exactly one {IMPORT_OLD.strip()!r}, found {out.count(IMPORT_OLD)}")
    out = out.replace(IMPORT_OLD, IMPORT_NEW)
    out, n = CLASS_OLD.subn(r"\1(PasBaseEnv):", out)
    if n < 1:
        raise PortError("no scalar class derives from CrazyFlowBaseEnv")
    marks = list(VEC_MARK.finditer(out))
    if len(marks) != 1:
        raise PortError(f"expected one '# Vectorized VecEnv' section, found {len(marks)}")
    cut = marks[0].start() + 1                    # keep the newline that ends the last scalar line
    stray = [l for l in out[cut:].split("\n")
             if l and not l[0].isspace() and not l.startswith("#") and not TAIL_TOP_OK.match(l)]
    if stray:
        raise PortError("the VecEnv tail holds module-level code that is not the vec_env import or a VecEnv class "
                        f"(a helper the scalar class may need?): {stray[:3]}")
    out = out[:cut]
    left = _cf_references(out)
    if left:
        raise PortError(f"CrazyFlow base/vec references survive in the port: {left[:3]}")
    return out


def check(pas_path, cf_path):
    cf = open(cf_path, encoding="utf-8", newline="").read()
    got = open(pas_path, encoding="utf-8", newline="").read()
    name = os.path.basename(cf_path)
    want = port(cf, name)
    if got == want:
        return True, f"OK {os.path.basename(pas_path)} == port({name}), deployed md5 {md5_of(cf)}"
    diff = "".join(list(difflib.unified_diff(want.splitlines(True), got.splitlines(True),
                                              "port(" + name + ")", pas_path, n=1))[:60])
    return False, f"DIFFERS from the rule (deployed md5 {md5_of(cf)}):\n{diff}"


def main(argv):
    if len(argv) == 4 and argv[1] == "check":
        ok, msg = check(argv[2], argv[3])
        print(msg)
        return 0 if ok else 1
    if len(argv) == 4 and argv[1] == "write":
        cf = open(argv[2], encoding="utf-8", newline="").read()
        text = port(cf, os.path.basename(argv[2]))       # a refused port must not leave an empty file behind
        with open(argv[3], "w", encoding="utf-8", newline="") as f:
            f.write(text)
        print(f"wrote {argv[3]} from {argv[2]} (deployed md5 {md5_of(cf)})")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
