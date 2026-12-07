# labelflip: code of the episode-end label arm

Registration: `prereg/labelflip/PREREG.md`.

| file | what it is |
|---|---|
| `fm/ablation_train.py` | the Flightmare trainer of the arm: the matrix trainer `harness/cpu/trainers/ablation_train.5270168c.py` plus the switch `--kill_as_truncation` (a termination of the env is emitted to the learner as a truncation; reward unchanged) and the `label_switch` record in `meta.json` |
| `pas/ablation_train.py` | the ProjectAirSim trainer of the arm: the matrix trainer `harness/cpu/trainers/ablation_train.407ddf05.py` plus the switch `--kill_as_termination` (a truncation before the env's own horizon is emitted as a termination; reward unchanged) and the same record |
| `DIFF_fm.txt`, `DIFF_pas.txt` | the complete difference of each trainer to its matrix trainer in this tree (`diff` output); this is all that changes |
| `test_switches.py` | tests of the two switches without a simulator: the matrix lines the staged trainer removes are only the planned ones (flag off = the matrix trainer), the truth tables, the behaviour of each switch on a scripted env, same reward with the switch on and off, the argument guard and the `label_switch` record: `python -m pytest labelflip/test_switches.py` |
| `judge.py`, `test_judge.py` | the registered decision rule applied to the scored payloads (exact two-sided permutation test over the 252 splits, detection at p < 0.05 and a difference of at least 10 points in the stated direction), with its tests: `python -m pytest labelflip/test_judge.py` |

Both switches are off by default; with the switch off the trainer is the matrix trainer in behaviour. The two trainers carry the same comment-only scrubbing as the matrix trainers; `SHA_TABLE.csv` maps their released sha256 to the sha256 the run records name (`SCRUBBED`). The scoring evaluator is `harness/cpu/ablation_eval.py`. The scripts that launched and scored the runs are not included.
