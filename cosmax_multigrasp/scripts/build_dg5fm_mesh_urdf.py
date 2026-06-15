"""Build a mesh-collision DG-5F-M URDF for SeqMultiGrasp (γ3-b variant).

Unlike `build_dg5fm_primitive_urdf.py` (which converts each <collision>
mesh to an axis-aligned <box>), this script preserves the original
<collision> meshes — we want the grasp synthesiser to see the real link
geometry, not its AABB.

Other transforms are the same as the primitive variant:
  * Link renames so SeqMultiGrasp's Allegro-named hardcodes resolve:
      rl_dg_palm -> base_link
      rl_dg_1_1  -> link_13.0
  * Visual <mesh filename="package://NAME/..."> path rewrite to point
    through `third_party/...`, matching HandModel's path scheme
    (dirname(dirname(urdf)) + filename[10:]).

Mesh-collision support requires our DG5FMHandModel subclass (since
upstream HandModel only handles Box / Sphere collisions).

Output: assets/dg5f_right_mesh.urdf (committed).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
URDF_IN = PROJECT_ROOT / "third_party/delto_m_ros2/dg_description/urdf/dg5f_right.urdf"
URDF_OUT = PROJECT_ROOT / "assets/dg5f_right_mesh.urdf"


def main() -> None:
    tree = ET.parse(URDF_IN)
    root = tree.getroot()

    # Same Allegro-name renames as the primitive variant.
    LINK_RENAME = {"rl_dg_palm": "base_link", "rl_dg_1_1": "link_13.0"}
    for link in root.findall("link"):
        if link.get("name") in LINK_RENAME:
            link.set("name", LINK_RENAME[link.get("name")])
    for joint in root.findall("joint"):
        for tag in ("parent", "child"):
            el = joint.find(tag)
            if el is not None and el.get("link") in LINK_RENAME:
                el.set("link", LINK_RENAME[el.get("link")])

    # Visual + collision mesh path rewrite so HandModel's resolver works:
    #   filename starts with "package://", and HandModel strips the first 10
    #   chars then joins onto dirname(dirname(urdf_path)). With our project
    #   layout, that grandparent dir is PROJECT_ROOT; we want the path to
    #   start at `third_party/...`.
    pfx_old = "package://dg_description/"
    pfx_new = "package://third_party/delto_m_ros2/dg_description/"
    n_collisions = 0
    n_visuals = 0
    for link in root.findall("link"):
        for tag, counter_name in (("visual", "_v"), ("collision", "_c")):
            el = link.find(tag)
            if el is None:
                continue
            mesh = el.find("geometry/mesh")
            if mesh is None:
                continue
            fn = mesh.get("filename")
            if fn and fn.startswith(pfx_old):
                mesh.set("filename", pfx_new + fn[len(pfx_old):])
                if tag == "collision":
                    n_collisions += 1
                else:
                    n_visuals += 1

    URDF_OUT.parent.mkdir(parents=True, exist_ok=True)
    tree.write(URDF_OUT, xml_declaration=False, encoding="unicode")
    print(f"  Wrote {URDF_OUT.relative_to(PROJECT_ROOT)}")
    print(f"    link renames     : {len(LINK_RENAME)}")
    print(f"    collision rewrites: {n_collisions}")
    print(f"    visual rewrites   : {n_visuals}")


if __name__ == "__main__":
    main()
