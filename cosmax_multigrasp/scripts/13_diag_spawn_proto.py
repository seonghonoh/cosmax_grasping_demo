"""After spawning hand via IsaacLab, check if prototypes are present in stage."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaaclab.app import AppLauncher
import argparse
parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sim import SimulationContext, SimulationCfg
from envs.dg5fm import DG5F_RIGHT_CFG
from pxr import Usd

sim = SimulationContext(SimulationCfg(dt=1/120.))
sim_utils.GroundPlaneCfg().func("/World/groundPlane", sim_utils.GroundPlaneCfg())
sim_utils.DistantLightCfg(intensity=3000.).func("/World/Light", sim_utils.DistantLightCfg(intensity=3000.))
hand = Articulation(DG5F_RIGHT_CFG.replace(prim_path="/World/dg5f_right"))
sim.reset()
stage = sim.stage

protos = stage.GetPrototypes()
n_total_mesh = sum(1 for p in stage.TraverseAll() if p.GetTypeName() == "Mesh")
n_protos = len(protos)
n_proto_mesh = sum(sum(1 for q in Usd.PrimRange(proto) if q.GetTypeName()=='Mesh') for proto in protos)
n_instance = sum(1 for p in stage.Traverse() if p.IsInstance())
n_instanceable = sum(1 for p in stage.Traverse() if p.IsInstanceable())

print()
print("=" * 80)
print("After IsaacLab spawn — instancing state")
print("=" * 80)
print(f"  /World/dg5f_right prim exists: {stage.GetPrimAtPath('/World/dg5f_right').IsValid()}")
print(f"  Prototypes on stage: {n_protos}")
print(f"  Mesh prims inside prototypes: {n_proto_mesh}")
print(f"  Mesh prims via TraverseAll (scene tree): {n_total_mesh}")
print(f"  Prims marked instanceable: {n_instanceable}")
print(f"  Prims that are Instance: {n_instance}")

# List instances under hand
instances_under_hand = []
hand_prim = stage.GetPrimAtPath('/World/dg5f_right')
if hand_prim.IsValid():
    for p in Usd.PrimRange(hand_prim):
        if p.IsInstance():
            instances_under_hand.append(str(p.GetPath()))
print(f"  Instance prims under /World/dg5f_right: {len(instances_under_hand)}")
for path in instances_under_hand[:5]:
    print(f"    {path}")

# Check if /World/dg5f_right/rl_dg_2_2/visuals has children
v = stage.GetPrimAtPath('/World/dg5f_right/rl_dg_2_2/visuals')
if v.IsValid():
    children = list(v.GetAllChildren())
    print(f"  rl_dg_2_2/visuals children: {len(children)}")
    for c in children[:3]:
        is_inst = c.IsInstance()
        is_instable = c.IsInstanceable()
        proto = c.GetPrototype() if is_instance else None
        proto_path = proto.GetPath() if proto else None
        print(f"    {c.GetPath()} type={c.GetTypeName()} instance={is_inst} instable={is_instable} proto={proto_path}")

simulation_app.close()
