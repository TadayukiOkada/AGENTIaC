"""Conservative recognition of terminal events from the pinned gateway."""
import importlib.util
from pathlib import Path

# The worker is deployed as a standalone script. Share its parser at the control
# host so the gateway and worker apply the same conservative event rules.
_WORKER = Path(__file__).resolve().parents[1] / 'scripts/ondemand-proxy.py'
_SPEC = importlib.util.spec_from_file_location('_agentiac_front_protocol', _WORKER)
_FRONT = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_FRONT)


class TerminalEvents(_FRONT.StreamTerminal):
    def __init__(self, path):
        super().__init__(path.encode('ascii'))
