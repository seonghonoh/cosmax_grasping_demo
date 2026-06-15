# External Dependencies and Local Assets

This staging repository intentionally omits large or machine-local dependencies.

## IsaacSim and IsaacLab

Install IsaacSim and IsaacLab locally before running simulation scripts. The current workflow assumes a conda environment named `isaaclab` with IsaacLab imports available.

The original workspace used Panda URDF and mesh files from the local IsaacSim installation:

- `cosmax_panda_tesollo/assets/panda/panda_arm.urdf`
- `cosmax_panda_tesollo/assets/panda/meshes`

These were absolute symlinks into a local IsaacSim `franka_description` installation and were not preserved as symlinks. Before running `scripts/rebuild_arm_usd.py`, restore real local files into the staging repo:

```bash
cd cosmax_panda_tesollo
bash scripts/restore_panda_assets_local.sh /path/to/panda/assets
```

The source directory must contain `panda_arm.urdf` and `meshes/`. You may also set `PANDA_ASSET_DIR=/path/to/panda/assets` and run the helper without an argument. The restored files are intentionally ignored by git.

Local development example only, using the original workspace as the asset source:

```bash
cd /home/shnoh/projects/cosmax-sim2real-grasping/cosmax_panda_tesollo
bash scripts/restore_panda_assets_local.sh /home/shnoh/projects/cosmax_panda_tesollo/assets/panda
```

## Third-Party Repositories

The following local clones were excluded and should be restored separately if needed:

- `cosmax_grasp_gen/third_party/SeqMultiGrasp`
- `cosmax_grasp_gen/third_party/GraspQP`
- `cosmax_grasp_gen/third_party/delto_m_ros2`
- `cosmax_multigrasp/third_party/IsaacLab`
- `cosmax_multigrasp/third_party/SeqMultiGrasp`
- `cosmax_multigrasp/third_party/delto_m_ros2`
- `cosmax_panda_tesollo/third_party/curobo`

Document exact clone URLs, commits, and install commands before making this repository public.

## Skipped Symlinks

These local symlinks were detected and skipped during staging:

- `cosmax_panda_tesollo/assets/tesollo/visual` -> `cosmax_grasp_gen/assets/hands/dg5fm/visual`
- `cosmax_panda_tesollo/assets/tesollo/collision` -> `cosmax_grasp_gen/assets/hands/dg5fm/collision`
- `cosmax_panda_tesollo/assets/tesollo/dg5f_right_mesh.urdf` -> `cosmax_grasp_gen/assets/hands/dg5fm/urdf/dg5f_right_mesh.urdf`
- `cosmax_panda_tesollo/assets/panda/panda_arm.urdf` -> local IsaacSim Panda URDF
- `cosmax_panda_tesollo/assets/panda/meshes` -> local IsaacSim Panda meshes

The Tesollo targets are included in `cosmax_grasp_gen/assets/hands/dg5fm/`; restore local copies or update scripts to reference that project path.

## Generated USD Assets

Generated USD outputs under `outputs/` were excluded. Rebuild them with:

```bash
cd cosmax_panda_tesollo
conda activate isaaclab
PYTHONPATH=. python scripts/build_panda_cosmax_hand_usd.py
PYTHONPATH=. python scripts/rebuild_arm_usd.py
```

If any generated USD contains manual improvements that cannot be reproduced by these scripts, move that USD into a source asset path and document the reason.
