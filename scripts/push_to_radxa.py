#!/usr/bin/env python3
"""Mac -> Radxa Zero 3W / Pi 5 push helper wrapper (invokes `prism_vj.mac_push`)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prism_vj.mac_push import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
