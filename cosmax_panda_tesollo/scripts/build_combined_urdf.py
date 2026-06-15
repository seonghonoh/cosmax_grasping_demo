#!/usr/bin/env python3
"""
Build a combined Panda + DG-5F-M URDF.

Inputs (read-only, via symlinks under assets/):
  - assets/panda/panda_arm.urdf        (IsaacSim's franka_description, arm only,
                                        no gripper, panda_link8 is the flange)
  - assets/tesollo/dg5f_right_mesh.urdf (DG-5F-M right hand, root link = rl_dg_mount,
                                         20 revolute + 5 fixed tip joints)

Output:
  - urdf/panda_dg5fm.urdf

★ MOUNT ASSUMPTION (explicit, MUST update when real adapter spec known):
  - Bridge joint: panda_link8 -> rl_dg_mount
  - Type: fixed
  - Origin: xyz="0 0 0" rpy="0 0 0"   (identity, no adapter offset / rotation)
  - Reason for assumption: real Panda flange has standard ISO 9409-1-50-4-M6
    pattern; real Tesollo DG-5F-M adapter geometry not provided yet. Starting
    with identity so kinematic chain + visual orientation can be checked first.
    Once the physical adapter mounts are confirmed, change MOUNT_XYZ / MOUNT_RPY
    below to the measured values.

Mesh paths in the source URDFs use ``package://`` references whose root differs
per file (franka_description for Panda, internal visual/collision dirs for
DG-5F-M). To avoid path-resolution ambiguity, rewrite every mesh filename to an
absolute filesystem path before emitting the combined URDF.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJ.parent
PANDA_URDF = PROJ / "assets/panda/panda_arm.urdf"
TESOLLO_ASSET_ROOT = REPO_ROOT / "cosmax_grasp_gen/assets/hands/dg5fm"
TESOLLO_URDF = TESOLLO_ASSET_ROOT / "urdf/dg5f_right_mesh.urdf"
OUT_URDF = PROJ / "urdf/panda_dg5fm.urdf"

# Mesh root dirs after package:// strip
PANDA_MESH_ROOT = PROJ / "assets/panda"          # franka_description/meshes/... -> assets/panda/meshes/...
TESOLLO_VISUAL_ROOT = TESOLLO_ASSET_ROOT         # visual/<f>.dae   -> cosmax_grasp_gen/assets/hands/dg5fm/visual/<f>.dae
TESOLLO_COLLISION_ROOT = TESOLLO_ASSET_ROOT      # collision/<f>.STL -> cosmax_grasp_gen/assets/hands/dg5fm/collision/<f>.STL

# ★ Mount assumption (v3 2026-06-01): reverted MOUNT_RPY to 0 after the π
#   attempt (run12) made catch worse — bridge orient change only affects
#   mount/base/palm chain; finger bodies (link_13_0, rl_dg_*_1) are flat
#   children of /panda_dg5fm root, so their default orient stayed at 180° X.
#   The compensation must be inside the finger chain or at IK target level,
#   not at the bridge.
MOUNT_XYZ = "0 0 0"
MOUNT_RPY = "0 0 0"


def read_urdf(path: Path) -> str:
    return path.read_text()


def strip_xml_header_and_robot(text: str) -> tuple[str, str]:
    """Return (robot_open_tag, body_without_root_close).

    Splits the URDF so we can concatenate the link/joint bodies of two robots
    under one <robot> root.
    """
    text = re.sub(r"<\?xml[^>]*\?>", "", text, count=1).strip()
    m = re.search(r"<robot\b[^>]*>", text)
    if not m:
        raise SystemExit(f"no <robot> open tag in URDF")
    open_tag = m.group(0)
    body = text[m.end():]
    body = re.sub(r"</robot>\s*$", "", body)
    return open_tag, body


def rewrite_panda_meshes(text: str) -> str:
    # package://franka_description/meshes/... -> <PANDA_MESH_ROOT>/meshes/...
    def repl(m: re.Match) -> str:
        rel = m.group(1)  # meshes/visual/link0.dae or meshes/collision/link0.stl
        abs_path = (PANDA_MESH_ROOT / rel).resolve()
        return f'filename="{abs_path}"'
    return re.sub(
        r'filename="package://franka_description/([^"]+)"',
        repl,
        text,
    )


def rewrite_tesollo_meshes(text: str) -> str:
    # package://visual/<f>.dae -> <TESOLLO_VISUAL_ROOT>/visual/<f>.dae
    # package://collision/<f>.STL -> <TESOLLO_COLLISION_ROOT>/collision/<f>.STL
    def repl(m: re.Match) -> str:
        sub = m.group(1)  # 'visual' or 'collision'
        rel = m.group(2)
        if sub == "visual":
            base = TESOLLO_VISUAL_ROOT
        elif sub == "collision":
            base = TESOLLO_COLLISION_ROOT
        else:
            raise SystemExit(f"unknown Tesollo mesh subdir: {sub}")
        abs_path = (base / sub / rel).resolve()
        return f'filename="{abs_path}"'
    return re.sub(
        r'filename="package://(visual|collision)/([^"]+)"',
        repl,
        text,
    )


def main() -> None:
    panda_open, panda_body = strip_xml_header_and_robot(read_urdf(PANDA_URDF))
    tesollo_open, tesollo_body = strip_xml_header_and_robot(read_urdf(TESOLLO_URDF))

    panda_body = rewrite_panda_meshes(panda_body)
    tesollo_body = rewrite_tesollo_meshes(tesollo_body)

    # Sanity: every absolute mesh path referenced must exist on disk.
    missing = []
    for m in re.finditer(r'filename="([^"]+)"', panda_body + tesollo_body):
        p = Path(m.group(1))
        if p.is_absolute() and not p.exists():
            missing.append(str(p))
    if missing:
        print("[build_combined_urdf] missing mesh files:", file=sys.stderr)
        for p in missing[:20]:
            print(f"  {p}", file=sys.stderr)
        sys.exit(2)

    bridge_joint = f"""
  <!-- ★ Mount bridge: Panda flange (panda_link8) -> Tesollo hand root (rl_dg_mount).
       Type=fixed, offset=identity. See header comment for the assumption. -->
  <joint name="panda_to_tesollo_mount" type="fixed">
    <parent link="panda_link8"/>
    <child  link="rl_dg_mount"/>
    <origin xyz="{MOUNT_XYZ}" rpy="{MOUNT_RPY}"/>
  </joint>
"""

    out = (
        '<?xml version="1.0"?>\n'
        '<robot name="panda_dg5fm">\n'
        '  <!-- Panda arm (panda_link0 .. panda_link8) from franka_description -->\n'
        f'{panda_body}\n'
        f'{bridge_joint}\n'
        '  <!-- DG-5F-M right hand (rl_dg_mount .. tips) from cosmax_grasp_gen -->\n'
        f'{tesollo_body}\n'
        '</robot>\n'
    )

    OUT_URDF.parent.mkdir(parents=True, exist_ok=True)
    OUT_URDF.write_text(out)
    print(f"[build_combined_urdf] wrote {OUT_URDF} ({len(out)} bytes)")
    # Counts for sanity
    n_links = len(re.findall(r"<link\b", out))
    n_joints = len(re.findall(r"<joint\b", out))
    n_revolute = len(re.findall(r'type="revolute"', out))
    n_fixed = len(re.findall(r'type="fixed"', out))
    print(f"  links={n_links}, joints={n_joints}, revolute={n_revolute}, fixed={n_fixed}")
    print(f"  expected: Panda 9 links + Tesollo 28 links = 37 links")
    print(f"  expected: Panda 8 joints (7 rev + 1 fixed) + 1 bridge + Tesollo 27 joints (20 rev + 7 fixed) = 36 joints")
    print(f"  expected: revolute = 7 (Panda) + 20 (Tesollo) = 27")


if __name__ == "__main__":
    main()
