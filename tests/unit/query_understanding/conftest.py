import sys
from pathlib import Path

# the package lives inside the Orchestrator service (copied with it into the image)
ORCHESTRATOR_DIR = Path(__file__).resolve().parents[3] / "application" / "Orchestrator"
if str(ORCHESTRATOR_DIR) not in sys.path:
    sys.path.insert(0, str(ORCHESTRATOR_DIR))

import pytest  # noqa: E402
from query_understanding.switches import SWITCHES  # noqa: E402


@pytest.fixture(autouse=True)
def _switches_off(monkeypatch):
    """config/chatbot.env turns some switches on: a shell that sourced it must not change what the tests check."""
    for name in SWITCHES:
        monkeypatch.delenv(name, raising=False)
