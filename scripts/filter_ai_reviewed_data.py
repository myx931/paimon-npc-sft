#!/usr/bin/env python3
"""根据 AI 审查结果生成 reviewed 数据集。"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from paimon_sft.review_filter import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
