"""Open a USD file in the IsaacSim GUI and keep the window alive."""
import sys
from pathlib import Path

from isaacsim import SimulationApp

usd_path = Path(sys.argv[1]).resolve()
assert usd_path.is_file(), f"USD not found: {usd_path}"

app = SimulationApp({
    "headless": False,
    "open_usd": str(usd_path),
    "create_new_stage": False,
})

while app.is_running():
    app.update()

app.close()
