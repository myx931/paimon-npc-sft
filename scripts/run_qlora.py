#!/usr/bin/env python3
"""安全预检或显式启动 ms-swift QLoRA。"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from paimon_sft.training_plan import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
