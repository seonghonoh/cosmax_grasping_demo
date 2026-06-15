"""DG-5F-M HandModel subclass that supports <mesh> collision geometries.

SeqMultiGrasp's upstream `HandModel.__init__` only accepts Box / Sphere
collision geometries (third_party/SeqMultiGrasp/grasp_generation/utils/
hand_model.py:45-56). That forced us to approximate DG-5F-M's link
geometry by AABB-fitted boxes, which simultaneously over-approximates
(creates phantom contact at the AABB corners → under-contact in real
mesh sim) and under-approximates penetration (the optimiser thinks a
box AABB is non-penetrating while the real mesh overlaps the cube).

This subclass extends the collision-loading branch to also accept
`urdf_parser_py.urdf.Mesh`, loading the actual mesh referenced by the
URDF (the same files used by IsaacLab's collision shapes). Every other
attribute (face_verts, contact_candidates, surface_points, adjacency
mask, etc.) is computed identically — so all downstream loss terms
(`cal_distance`, `self_penetration`, contact-target loss) automatically
use the real geometry.

Usage:
    from scripts.dg5fm_hand_model import DG5FMHandModel
    hand = DG5FMHandModel(urdf_path, contact_candidates, n_surface_points)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Importable from the SeqMultiGrasp side: we live in scripts/ but need the
# upstream HandModel as a base. The wrapper that uses us will have already
# inserted third_party/SeqMultiGrasp/grasp_generation onto sys.path.
_GG = (Path(__file__).resolve().parents[1]
       / "third_party" / "SeqMultiGrasp" / "grasp_generation")
if str(_GG) not in sys.path:
    sys.path.insert(0, str(_GG))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import trimesh as tm  # noqa: E402
import transforms3d  # noqa: E402
from urdf_parser_py.urdf import Robot, Box, Sphere, Mesh, Link  # noqa: E402
import pytorch3d.ops  # noqa: E402
import pytorch3d.structures  # noqa: E402
import pytorch_kinematics as pk  # noqa: E402
from kaolin.metrics.trianglemesh import (  # noqa: E402
    CUSTOM_index_vertices_by_faces as index_vertices_by_faces,
)
from utils.hand_model import HandModel  # noqa: E402


def _resolve_mesh_path(urdf_path: str, filename: str) -> str:
    """Same path scheme as `HandModel`'s visual-mesh loader:
       dirname(dirname(urdf)) + filename[10:] (strip "package://").
    Matches what `build_dg5fm_mesh_urdf.py` writes into the URDF."""
    return os.path.join(
        os.path.dirname(os.path.dirname(urdf_path)),
        filename[10:],  # strip "package://"
    )


class DG5FMHandModel(HandModel):
    """`HandModel` extended to accept <mesh> collision geometries."""

    def __init__(self,
                 urdf_path: str,
                 contact_candidates: dict,
                 n_surface_points: int,
                 device='cpu'):
        # HandModel.__init__ uses `os.chdir(dirname(dirname(__file__)))` at
        # module import time; we don't repeat it here because the upstream
        # module has already done it.
        self.device = device
        self.chain = pk.build_chain_from_urdf(
            open(urdf_path).read()).to(dtype=torch.float, device=device)
        self.robot: Robot = Robot.from_xml_file(urdf_path)
        self.n_dofs = len(self.chain.get_joint_parameter_names())

        self.mesh: dict = {}
        areas = {}
        for link in self.robot.links:
            if link.visual is None or link.collision is None:
                continue
            self.mesh[link.name] = {}
            collision = link.collision

            # --- collision geometry ----------------------------------------
            if type(collision.geometry) == Sphere:
                link_mesh = tm.primitives.Sphere(
                    radius=collision.geometry.radius)
                self.mesh[link.name]['radius'] = collision.geometry.radius
            elif type(collision.geometry) == Box:
                # Upstream behaviour: scale meshes/box.obj by extents/2.
                link_mesh = tm.load_mesh(os.path.join(os.path.dirname(
                    urdf_path), 'meshes', 'box.obj'), process=False)
                link_mesh.vertices *= np.array(collision.geometry.size) / 2
            elif type(collision.geometry) == Mesh:
                # NEW: load the actual collision mesh referenced by the URDF.
                fn = collision.geometry.filename
                if fn.startswith("package://"):
                    fn = _resolve_mesh_path(urdf_path, fn)
                link_mesh = tm.load_mesh(fn, force="mesh", process=False)
            else:
                raise NotImplementedError(
                    f"Unsupported collision geometry on {link.name}: "
                    f"{collision.geometry}")

            vertices = torch.tensor(
                link_mesh.vertices, dtype=torch.float, device=device)
            faces = torch.tensor(
                link_mesh.faces, dtype=torch.long, device=device)
            if hasattr(collision.geometry, 'scale') and collision.geometry.scale is None:
                collision.geometry.scale = [1, 1, 1]
            scale = torch.tensor(
                getattr(collision.geometry, 'scale', [1, 1, 1]),
                dtype=torch.float, device=device)
            translation = torch.tensor(
                getattr(collision.origin, 'xyz', [0, 0, 0]),
                dtype=torch.float, device=device)
            rotation = torch.tensor(
                transforms3d.euler.euler2mat(
                    *getattr(collision.origin, 'rpy', [0, 0, 0])),
                dtype=torch.float, device=device)
            vertices = vertices * scale
            vertices = vertices @ rotation.T + translation
            self.mesh[link.name].update({
                'vertices': vertices,
                'faces': faces,
            })
            if 'radius' not in self.mesh[link.name]:
                self.mesh[link.name]['face_verts'] = index_vertices_by_faces(
                    vertices, faces)
            areas[link.name] = tm.Trimesh(
                vertices.cpu().numpy(), faces.cpu().numpy()).area.item()

            # --- visual mesh (unchanged) -----------------------------------
            visual = link.visual
            v_filename = os.path.join(
                os.path.dirname(os.path.dirname(urdf_path)),
                visual.geometry.filename[10:])
            link_mesh = tm.load_mesh(v_filename)
            v_vertices = torch.tensor(
                link_mesh.vertices, dtype=torch.float, device=device)
            v_faces = torch.tensor(
                link_mesh.faces, dtype=torch.long, device=device)
            if hasattr(visual.geometry, 'scale') and visual.geometry.scale is None:
                visual.geometry.scale = [1, 1, 1]
            v_scale = torch.tensor(
                getattr(visual.geometry, 'scale', [1, 1, 1]),
                dtype=torch.float, device=device)
            v_translation = torch.tensor(
                getattr(visual.origin, 'xyz', [0, 0, 0]),
                dtype=torch.float, device=device)
            v_rotation = torch.tensor(
                transforms3d.euler.euler2mat(
                    *getattr(visual.origin, 'rpy', [0, 0, 0])),
                dtype=torch.float, device=device)
            v_vertices = v_vertices * v_scale
            v_vertices = v_vertices @ v_rotation.T + v_translation
            self.mesh[link.name].update({
                'visual_vertices': v_vertices,
                'visual_faces': v_faces,
            })
            self.mesh[link.name].update({
                'contact_candidates': contact_candidates[link.name],
            })

        self.joints_lower = torch.tensor(
            [j.limit.lower for j in self.robot.joints if j.joint_type == 'revolute'],
            dtype=torch.float, device=device)
        self.joints_upper = torch.tensor(
            [j.limit.upper for j in self.robot.joints if j.joint_type == 'revolute'],
            dtype=torch.float, device=device)

        # surface point sampling (identical to upstream)
        total_area = sum(areas.values())
        num_samples = {ln: int(areas[ln] / total_area * n_surface_points)
                       for ln in self.mesh}
        num_samples[next(iter(num_samples))] += (
            n_surface_points - sum(num_samples.values()))
        for ln in self.mesh:
            if num_samples[ln] == 0:
                self.mesh[ln]['surface_points'] = torch.tensor(
                    [], dtype=torch.float, device=device).reshape(0, 3)
                continue
            mesh = pytorch3d.structures.Meshes(
                self.mesh[ln]['vertices'].unsqueeze(0),
                self.mesh[ln]['faces'].unsqueeze(0))
            dense_pc = pytorch3d.ops.sample_points_from_meshes(
                mesh, num_samples=100 * num_samples[ln])
            sp = pytorch3d.ops.sample_farthest_points(
                dense_pc, K=num_samples[ln])[0][0]
            sp.to(dtype=float, device=device)
            self.mesh[ln]['surface_points'] = sp

        self.link_name_to_link_index = {ln: i for i, ln in enumerate(self.mesh)}
        self.surface_points_link_indices = torch.cat([
            self.link_name_to_link_index[ln] * torch.ones(
                self.mesh[ln]['surface_points'].shape[0],
                dtype=torch.long, device=device)
            for ln in self.mesh])

        self.contact_candidates = [
            self.mesh[ln]['contact_candidates'] for ln in self.mesh]
        self.global_index_to_link_index = sum(
            [[i] * len(cc) for i, cc in enumerate(self.contact_candidates)], [])
        self.contact_candidates = torch.cat(self.contact_candidates, dim=0)
        self.global_index_to_link_index = torch.tensor(
            self.global_index_to_link_index, dtype=torch.long, device=device)
        self.n_contact_candidates = self.contact_candidates.shape[0]

        # collision mask (uses Allegro-renamed link names, same as upstream)
        self.adjacency_mask = torch.zeros(
            [len(self.mesh), len(self.mesh)], dtype=torch.bool, device=device)
        for joint in self.robot.joints:
            parent_id = self.link_name_to_link_index[joint.parent]
            child_id = self.link_name_to_link_index[joint.child]
            self.adjacency_mask[parent_id, child_id] = True
            self.adjacency_mask[child_id, parent_id] = True
        self.adjacency_mask[self.link_name_to_link_index['base_link'],
                            self.link_name_to_link_index['link_13.0']] = True
        self.adjacency_mask[self.link_name_to_link_index['link_13.0'],
                            self.link_name_to_link_index['base_link']] = True

        # Auto-extend adjacency mask with link pairs whose meshes already
        # overlap in the rest pose. Tesollo's collision STLs include
        # neighbouring components (palm STL extends past finger bases,
        # phalanx STLs overlap with parent / child phalanges, ...). IsaacLab
        # ignores this because articulation self-collision defaults to
        # False, but SeqMultiGrasp's per-link SDF-based self_penetration
        # flags every modeling-time overlap as a violation, exploding
        # E_spen 80x (median 42.9 vs box AABB's 0.55). We replicate the
        # IsaacLab "ignore baked-in overlaps" policy by extending the
        # adjacency mask one-shot at init: pairs already overlapping in
        # rest pose are exempted; pairs that overlap ONLY after closure
        # (the real self-penetration we want to penalise) still register.
        self._extend_mask_with_rest_pose_overlaps()

        self.hand_pose = None
        self.contact_point_indices = None
        self.global_translation = None
        self.global_rotation = None
        self.current_status = None
        self.contact_points = None

    def _extend_mask_with_rest_pose_overlaps(self) -> None:
        """Detect link-pair mesh intersections in the rest (zero-joint)
        pose and add them to `self.adjacency_mask`.

        For each non-adjacent pair (A, B), transform A's surface points
        into B's link frame and run `compute_sdf`. A negative signed
        distance means the point is inside B's mesh — i.e., the two
        meshes are baked-in overlapping. Such pairs are exempted from
        the self-penetration loss.

        One-shot at construction (rest pose only) — pose-dependent
        overlaps that arise from joint flexion remain penalised."""
        from kaolin.metrics.trianglemesh import compute_sdf

        # Rest pose forward kinematics.
        zero_q = torch.zeros(1, self.n_dofs, dtype=torch.float, device=self.device)
        status = self.chain.forward_kinematics(zero_q)
        T_world = {ln: status[ln].get_matrix()[0] for ln in self.mesh}

        # World-frame surface points per link (rest pose).
        sp_world = {}
        for ln in self.mesh:
            sp = self.mesh[ln]['surface_points']
            if sp.shape[0] == 0:
                sp_world[ln] = sp
                continue
            T = T_world[ln]
            sp_world[ln] = sp @ T[:3, :3].T + T[:3, 3]

        n_added = 0
        for a in self.mesh:
            a_idx = self.link_name_to_link_index[a]
            if sp_world[a].shape[0] == 0:
                continue
            for b in self.mesh:
                if a == b:
                    continue
                b_idx = self.link_name_to_link_index[b]
                if self.adjacency_mask[a_idx, b_idx]:
                    continue
                if 'face_verts' not in self.mesh[b]:  # sphere link
                    continue
                # Transform A's world points into B's local frame.
                T_B = T_world[b]
                a_in_b_local = (sp_world[a] - T_B[:3, 3]) @ T_B[:3, :3]
                _, signs, _, _ = compute_sdf(
                    a_in_b_local, self.mesh[b]['face_verts'])
                # `signs < 0` ⇒ inside B's mesh ⇒ baked-in overlap.
                if (signs < 0).any():
                    self.adjacency_mask[a_idx, b_idx] = True
                    self.adjacency_mask[b_idx, a_idx] = True
                    n_added += 1
        # n_added counts each pair twice (a->b and b->a) since the inner
        # loop visits both orderings; halve for the report.
        print(f"[DG5FMHandModel] extended adjacency mask with "
              f"{n_added // 2} rest-pose-overlapping link pairs")
