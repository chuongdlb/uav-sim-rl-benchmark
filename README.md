# uav-sim-rl-benchmark

Source code behind the manuscript "An Empirical Study of Reinforcement Learning for UAV Control Across Five Simulators", submitted to *Discover Artificial Intelligence*. The study trains PPO and TD3 on eight UAV control and navigation tasks (S1 waypoint to S8 dynamic pursuit) on five simulator stacks: gym-pybullet-drones, Flightmare, CrazyFlow, IsaacLab and ProjectAirSim. This repository holds the code that produced the rows and tables of the paper. It makes no promise about future releases, versions or dates.

## What is here

| path | content |
|---|---|
| `plant/` | the environment ("plant") modules of the five stacks as they ran, the gym-pybullet URDFs and the Flightmare yaml configs. `plant/STAMPED_MODULES.csv` lists every module sha256 that the evaluation records stamp, and says whether the file is in this tree. |
| `harness/` | trainers and evaluators: `cpu/` (gym-pybullet, Flightmare, CrazyFlow; trainers are named by the sha256 an experiment record gives), `il/` (IsaacLab SB3 trainers and the evaluator of the S5/S7/S8-era IsaacLab arms), `pas/` (ProjectAirSim launcher and scorer scripts) |
| `sim2sim/` | the sim-to-sim transfer code: observation adapters, channel-map probes, the evaluation hubs (one copy per distinct file) |
| `analysis/` | the scripts that build the paper's tables and figure inputs (`emit_*`, `build_*`, `rubric_v6.py`) and the figures (`plots/`) |
| `patches/` | patches we applied to third-party simulators or plant files |
| `tests/` | the tests of the analysis and harness code, as written |
| `prereg/` | the registrations (pre-registered protocols and their amendments) |
| `labelflip/` | the code of the episode-end label arm (`prereg/labelflip/`): the two trainers with the label switches, their diffs to the matrix trainers, the decision script and the tests of both |
| `SHA_TABLE.csv` | for every plant, evaluator, trainer and harness file: the sha256 of the file in this tree and the sha256 the experiment records name, with the relation (`same` or `SCRUBBED`) |

## Files, hashes and scrubbing

The evaluation records stamp the sha256 of each plant module they loaded. A file marked `same` in `SHA_TABLE.csv` is byte-identical to the stamped file. Twenty-three plant files, and some evaluators and trainers, carry host paths, host names, person names, internal names, author lines or the names of tools in comments and docstrings; these were replaced by placeholders (`host_A`, `host_B`, ..., `/<home-A>`, `the PI`, `maintainer`), so their bytes differ from the stamped ones. `SHA_TABLE.csv` maps each released sha256 to the sha256 recorded in the evaluation records (`SCRUBBED`). In the code only comments, docstrings and path or host strings were changed; the registrations in `prereg/` are edited copies (quoted approvals and who gave them, references to internal files, and the paths in registered command lines were removed or shortened; the originals are kept by the authors; hashes quoted inside the registrations and comments are those of the original files); every Python file still compiles and every shell file still parses. Because of the placeholders, default paths and some host-name strings in the scripts are not runnable as they stand, and the analysis scripts cannot read the original evaluation records as they stand; the mapping from placeholder to original is kept by the authors.

## What is not here

- Some reported rows were scored by earlier versions of the evaluator; those versions are available on request.
- Trained checkpoints, evaluation payloads (the per-run JSON records), training logs and run records are not part of this repository. They are available on request from the corresponding author.
- The result tables that the emitters read (the per-seed CSVs of the paper's result store): without them the scripts in `analysis/` do not run. Per-seed values are in the paper's Online Resource.
- Plant modules that the records stamp but that are not in this tree are marked in `plant/STAMPED_MODULES.csv` (status column).
- Third-party software and its versions are not pinned here: gym-pybullet-drones (the plant stamp does not hash that package), the Flightmare C++ library and its build (the compiled `flightgym` module is not included), CrazyFlow, Isaac Sim 6.0.1 with Isaac Lab 3.0.0-beta2 (core package 6.1.14), ProjectAirSim. No frozen environment of the training runs is included.
- The exact launch command lines of the runs, and the patches to the Flightmare C++ source, the gym-pybullet package and the Isaac Lab shims, are not in this commit.
- Code that these scripts import and that is not shipped: the fold and aggregation modules (`fold_v3`, `build_results_v4`) and `check_prose_v6_ilmu`, which read the result store or the paper source. The modules that the shipped analysis scripts import and that are ours are included.
- The tests are shipped as written. Tests whose modules are not part of this tree were left out; the rest have not been run in this layout, and the import paths of the scripts follow the original tree, not this one.

## Where the scripts expect their inputs

The scripts in `analysis/` and the tests read the result tables and payloads from these places under the repository root (the inputs are not part of this repository; a reader who has them puts them there):

- `analysis/inputs/audits/`
- `analysis/inputs/b256_fold/`
- `analysis/inputs/c1/`
- `analysis/inputs/campaign/`
- `analysis/inputs/check_prose_v6.py/`
- `analysis/inputs/contract_dd1004/`
- `analysis/inputs/course-reward-arm.md/`
- `analysis/inputs/data/`
- `analysis/inputs/e1/`
- `analysis/inputs/e1_pas/`
- `analysis/inputs/emit_il_recipe_lib_table.py./`
- `analysis/inputs/emit_v6_tables.SCEN_NAME./`
- `analysis/inputs/h3an/`
- `analysis/inputs/il_interface/`
- `analysis/inputs/il_r2/`
- `analysis/inputs/n7/`
- `analysis/inputs/nulls/`
- `analysis/inputs/pas/`
- `analysis/inputs/physics/`
- `analysis/inputs/probes/`
- `analysis/inputs/refctrl/`
- `analysis/inputs/rubric_evidence/`
- `analysis/inputs/s5_arrival.csv/`
- `analysis/inputs/se/`
- `analysis/inputs/sim2sim/`
- `analysis/inputs/supp_moved_r14.tex/`
- `analysis/inputs/tables/`
- `analysis/inputs/task_reward_s578/`
- `analysis/inputs/td3diag/`

`analysis/tables/` holds the per-seed tables and summaries the emitters and plots read, `analysis/inputs/campaign/` the evaluation payload directories, and the other directories the records of one study each (the name is the study's name in the paper's record). Run the tests from the repository root with `python -m pytest tests`; `tests/conftest.py` only puts the module directories on the import path.

## License and citation

MIT, see `LICENSE`. Third-party files in this tree are listed in `NOTICES.md`; the upstream license texts are in `licenses/`. `CITATION.cff` gives the citation of the software.
