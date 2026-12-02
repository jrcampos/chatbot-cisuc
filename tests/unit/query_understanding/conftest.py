import sys
from pathlib import Path

# the package lives inside the Orchestrator service (copied with it into the image)
ORCHESTRATOR_DIR = Path(__file__).resolve().parents[3] / "application" / "Orchestrator"
if str(ORCHESTRATOR_DIR) not in sys.path:
    sys.path.insert(0, str(ORCHESTRATOR_DIR))
