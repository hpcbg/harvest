"""Makes HARVEST's own modules importable: ``import harvest_ros.repo`` first.

What a topic means, how a message is numbered and which entity it becomes is
decided once, in ``harvest_integrations/dds`` (standard library only), for these
nodes, for the broker's mapping and for the receiving side.  The repository is
mounted at /harvest in Docker (``HARVEST_REPO_ROOT``); in a checkout it is found
from this file, through colcon's ``--symlink-install``.
"""
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("HARVEST_REPO_ROOT") or Path(__file__).resolve().parents[4])
if not (ROOT / "harvest_integrations" / "dds" / "manifest.py").is_file():
    raise ImportError(f"HARVEST's repository is not at {ROOT}: set HARVEST_REPO_ROOT to it")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
