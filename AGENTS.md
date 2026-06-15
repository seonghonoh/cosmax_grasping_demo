# Repository Guidelines

## Project Structure & Module Organization

This workspace contains related COSMAX robotics projects. `cosmax_grasp_gen/` generates grasp poses. `cosmax_multigrasp/` loads generated grasp poses and runs floating-hand grasping simulation. `cosmax_panda_tesollo/` runs Panda + Tesollo simulation and exports trajectories for real-robot testing.

Across projects, `scripts/` holds runnable experiments and pipeline entrypoints, `envs/` contains IsaacLab robot/environment configuration, `assets/` stores robot/object descriptions, `configs/` stores synthesis settings, `docs/` records verified results and debugging notes, `third_party/` is for cloned external repositories, and `outputs/` is for generated logs, poses, images, and videos. Do not delete, move, or rename files without review.

## Build, Test, and Development Commands

Use the environment required by the script you run. IsaacLab simulation work uses:

```bash
conda activate isaaclab
PYTHONPATH=. python scripts/b0_lift.py --help
```

Grasp synthesis utilities use the separate `grasp_synth` environment:

```bash
conda activate grasp_synth
python grasp_gen/diagnostic/make_sphere_tip_urdf.py
```

For Panda transfer checks, run commands from `cosmax_panda_tesollo/`, for example:

```bash
conda activate isaaclab
PYTHONPATH=. python scripts/step4_lift.py --gui
```

## Coding Style & Naming Conventions

Write Python with 4-space indentation, clear `snake_case` names, and small script-local helpers when a behavior is specific to one experiment. Keep command-line entrypoints under `scripts/`; keep reusable IsaacLab configuration under `envs/`. Preserve DG-5F-M naming conventions such as `rj_dg_{1..5}_{1..4}` for joints and `rl_dg_*` for links. Do not edit `third_party/` directly; prefer wrappers, runtime patches, or local subclasses.

## Testing Guidelines

Validation is simulation- and diagnostic-driven rather than a conventional unit-test suite. For physics changes, include the exact reproduction command, key log path, and whether the run was GUI or headless. Use PhysX contact sensors or logged contact forces for grasp verification; do not rely only on inferred fingertip offsets. Keep generated evidence in `outputs/` unless a small log or image is intentionally whitelisted.

## Commit & Pull Request Guidelines

Match the existing history: concise imperative or milestone-style messages such as `docs: update lift notes`, `chore: reorganize outputs`, or `Stage 2.4: form-closure lift succeeds`. Pull requests should name the affected project, summarize behavioral changes, list reproduction commands, and attach relevant screenshots, videos, or log paths for simulation outcomes.

## Security & Configuration Tips

Large binaries, generated datasets, videos, logs, checkpoints, and cloned dependencies should stay out of git unless explicitly whitelisted. Document any required `third_party/` clone, binary asset restore step, or local environment assumption in the project README or `docs/` before relying on it.
