#!/usr/bin/env python3
"""从仓库源码运行原始数据检查器。"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from paimon_sft.inspection import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
