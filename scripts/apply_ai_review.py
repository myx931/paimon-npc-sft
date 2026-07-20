#!/usr/bin/env python3
"""写入本轮 AI 语义审查结果。"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from paimon_sft.ai_review import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
