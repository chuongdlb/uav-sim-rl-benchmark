"""Population-SD cells for the frozen-baseline regression tests (revision r40).

Every seed SD the paper prints is the sample SD (divisor n-1) since r40 (emit_v6_tables.sd). The frozen baselines under
tables/pre_pas_baseline, tables/pre_pas_td3_baseline and tables/pre_pas_e1_baseline were written before that change with the
population SD (divisor n). A test that asks "does anything but the new column differ from the baseline?" builds its cells here, with
emit_v6_tables.sd set back to the population SD for the duration of the build, so the comparison still isolates what it isolated
before. A test that pins a printed value uses E.cells directly and so pins the sample SD.
"""
import contextlib
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emit_v6_tables as E  # noqa: E402


def _pop(xs):
    return statistics.pstdev(xs) if len(xs) > 1 else 0.0


@contextlib.contextmanager
def population_sd():
    old = E.sd
    E.sd = _pop
    try:
        yield
    finally:
        E.sd = old


def population_cells(D):
    with population_sd():
        return E.cells(D)
