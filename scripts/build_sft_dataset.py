#!/usr/bin/env python3
"""从仓库源码运行派蒙 SFT 数据构建器。"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from paimon_sft.dataset_builder import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
