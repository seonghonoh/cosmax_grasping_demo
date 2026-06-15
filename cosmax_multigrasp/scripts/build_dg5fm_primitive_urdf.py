"""Build a primitive-collision DG-5F-M URDF for SeqMultiGrasp.

SeqMultiGrasp's HandModel only loads <box> / <sphere> collision geometries
(see third_party/SeqMultiGrasp/grasp_generation/utils/hand_model.py:55).
The upstream DG-5F-M URDF uses <mesh> for every collision, so we make a
local copy where every collision mesh is replaced by its axis-aligned
bounding box. Visual meshes are left untouched.

The transformation is one-shot; the resulting URDF is committed to
`assets/dg5f_right_primitive.urdf` and consumed by setting the env var
`GRASP_SYNTH_HAND_URDF` (see scripts/grasp_synth_runner.py).

Run from project root (any env with trimesh installed):
  conda activate grasp_synth
  python scripts/build_dg5fm_primitive_urdf.py
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import trimesh

PROJECT_ROOT = Path(__file__).resolve().parents[1]
URDF_IN = PROJECT_ROOT / "third_party/delto_m_ros2/dg_description/urdf/dg5f_right.urdf"
URDF_OUT = PROJECT_ROOT / "assets/dg5f_right_primitive.urdf"
PACKAGE_MAP = {
    "dg_description": PROJECT_ROOT / "third_party/delto_m_ros2/dg_description",
}


def resolve_uri(uri: str) -> Path:
    assert uri.startswith("package://"), uri
    pkg, _, sub = uri[len("package://"):].partition("/")
    return PACKAGE_MAP[pkg] / sub


def parse_xyz(s: str) -> list[float]:
    return [float(v) for v in s.split()]


def fmt(v: float) -> str:
    return f"{v:.6f}"


def main() -> None:
    tree = ET.parse(URDF_IN)
    root = tree.getroot()

    print(f"  {'link':<14} {'box size (x  y  z) m':<32} {'origin xyz offset m':<32} mesh")
    print("  " + "-" * 100)

    # Link renames so SeqMultiGrasp's hand_model.py:158-161 hardcoded
    # `base_link` / `link_13.0` entries (Allegro convention) resolve to
    # DG-5F-M's wrist-root + thumb-root. Without this the adjacency_mask
    # build in HandModel.__init__ raises KeyError.
    #   rl_dg_mount -> base_link    (the wrist root)
    #   rl_dg_1_1   -> link_13.0    (thumb base, mirroring Allegro thumb0)
    # `rl_dg_palm` -> `base_link` so SeqMultiGrasp's palm-anchored hardcodes
    # (adjacency exception + contact-weight) land on our actual palm link,
    # not the wrist mount. `rl_dg_1_1` -> `link_13.0` keeps the thumb-base
    # adjacency exception.
    LINK_RENAME = {"rl_dg_palm": "base_link", "rl_dg_1_1": "link_13.0"}
    for link in root.findall("link"):
        if link.get("name") in LINK_RENAME:
            link.set("name", LINK_RENAME[link.get("name")])
    for joint in root.findall("joint"):
        for tag in ("parent", "child"):
            el = joint.find(tag)
            if el is not None and el.get("link") in LINK_RENAME:
                el.set("link", LINK_RENAME[el.get("link")])

    # Visual <mesh filename="package://NAME/..."> path rewrite.
    # SeqMultiGrasp's HandModel resolves visual paths via
    #   dirname(dirname(urdf_path)) + visual.geometry.filename[10:]
    # (i.e. strips the "package://" prefix and appends to the URDF's
    # grandparent dir). For our layout this means the rewritten path needs
    # to start at the project root (assets/'s parent). We make this happen
    # by prefixing the upstream package path with our third_party path.
    visual_prefix_old = "package://dg_description/"
    visual_prefix_new = "package://third_party/delto_m_ros2/dg_description/"
    for link in root.findall("link"):
        vis = link.find("visual")
        if vis is not None:
            vis_mesh = vis.find("geometry/mesh")
            if vis_mesh is not None:
                fn = vis_mesh.get("filename")
                if fn and fn.startswith(visual_prefix_old):
                    vis_mesh.set("filename", visual_prefix_new + fn[len(visual_prefix_old):])

    n_converted = 0
    for link in root.findall("link"):
        link_name = link.get("name")
        coll = link.find("collision")
        if coll is None:
            continue
        geom = coll.find("geometry")
        if geom is None:
            continue
        mesh_tag = geom.find("mesh")
        if mesh_tag is None:
            continue

        mesh_path = resolve_uri(mesh_tag.get("filename"))
        m = trimesh.load(mesh_path, force="mesh")
        bounds = m.bounding_box.bounds  # shape (2, 3): min / max
        extents = bounds[1] - bounds[0]
        center = (bounds[0] + bounds[1]) / 2  # mesh-frame AABB center

        # The collision's <origin> (if any) already places the *mesh frame*
        # inside the link frame. Our box represents the AABB, which is
        # centred at `center` inside the mesh frame, so the new box origin
        # is the original collision origin plus that center offset.
        orig = coll.find("origin")
        if orig is None:
            orig_xyz = [0.0, 0.0, 0.0]
            orig = ET.SubElement(coll, "origin")
            orig.set("rpy", "0 0 0")
        else:
            orig_xyz = parse_xyz(orig.get("xyz", "0 0 0"))
        new_xyz = [orig_xyz[i] + float(center[i]) for i in range(3)]
        orig.set("xyz", " ".join(fmt(v) for v in new_xyz))

        geom.remove(mesh_tag)
        box = ET.SubElement(geom, "box")
        box.set("size", " ".join(fmt(float(e)) for e in extents))

        mesh_name = Path(mesh_tag.get("filename")).name
        print(f"  {link_name:<14} {extents[0]:>8.4f} {extents[1]:>8.4f} {extents[2]:>8.4f}     "
              f"{center[0]:+8.4f} {center[1]:+8.4f} {center[2]:+8.4f}     {mesh_name}")
        n_converted += 1

    URDF_OUT.parent.mkdir(parents=True, exist_ok=True)
    # No XML declaration: pytorch_kinematics → lxml refuses unicode strings
    # with an `<?xml encoding=...?>` header. URDF parsers accept bare XML.
    tree.write(URDF_OUT, xml_declaration=False, encoding="unicode")
    print()
    print(f"  Wrote {URDF_OUT.relative_to(PROJECT_ROOT)}  ({n_converted} link collisions converted)")


if __name__ == "__main__":
    main()
