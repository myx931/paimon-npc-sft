#!/usr/bin/env python3
"""校验 before/after 输出并准备盲评表。"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from paimon_sft.eval_results import prepare_main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(prepare_main())
