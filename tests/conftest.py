from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
for rel in ["scripts/backtests", "scripts/data", "scripts/mining"]:
    path = str(PROJECT_ROOT / rel)
    if path not in sys.path:
        sys.path.insert(0, path)
