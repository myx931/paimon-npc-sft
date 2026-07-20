#!/usr/bin/env python3
"""运行完整语料格式审计并生成复核样本。"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from paimon_sft.data_audit import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
