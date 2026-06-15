"""Inspect references + payloads on upstream USD."""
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

from pxr import Usd, Sdf

def dump_arcs(prim, indent=2):
    pi = Usd.PrimCompositionQuery(prim)
    arcs = pi.GetCompositionArcs()
    print(f"{' '*indent}composition arcs ({len(arcs)}):")
    for arc in arcs:
        try:
            tgt = arc.GetTargetLayer().identifier if arc.GetTargetLayer() else "?"
            tn = arc.GetArcType().displayName
            print(f"{' '*indent}  type={tn:<15} target={tgt}")
        except Exception as e:
            print(f"{' '*indent}  err: {e}")

usd_path = "/home/shnoh/projects/cosmax_multigrasp/third_party/delto_m_ros2/dg_isaacsim/dg5f_right/dg5f_right.usd"
stage = Usd.Stage.Open(usd_path)
prim = stage.GetPrimAtPath("/dg5f_right")
print(f"Prim: {prim.GetPath()}")
print(f"  references list: {prim.GetMetadata('references')}")
print(f"  payload list   : {prim.GetMetadata('payload')}")
dump_arcs(prim)

# Try with payload loaded
print()
print("--- Forcing payload load ---")
prim.Load()
stage2 = Usd.Stage.Open(usd_path)
stage2.Load()  # load all payloads
n_mesh = sum(1 for p in stage2.Traverse() if p.GetTypeName() == "Mesh")
n_total = sum(1 for p in stage2.Traverse())
print(f"After Stage.Load(): {n_total} prims, {n_mesh} Mesh")

# Check Sdf layer to see what's in root
layer = stage.GetRootLayer()
print(f"\nRoot layer sublayers: {list(layer.subLayerPaths)}")
print(f"Root layer identifier: {layer.identifier}")
# Walk PrimSpec recursively
def dump_spec(spec, depth=0):
    refs = spec.referenceList.GetAddedOrExplicitItems() if hasattr(spec, 'referenceList') else []
    pls = spec.payloadList.GetAddedOrExplicitItems() if hasattr(spec, 'payloadList') else []
    if refs or pls:
        print(f"{'  '*depth}{spec.path}: refs={list(refs)}  payloads={list(pls)}")
    for child in spec.nameChildren:
        dump_spec(child, depth+1)
root_spec = layer.GetPrimAtPath("/dg5f_right")
print()
print("PrimSpec tree (only with refs/payloads):")
dump_spec(root_spec)

simulation_app.close()
