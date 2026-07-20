#!/usr/bin/env python3
"""审计桥接语料 token 成本和派蒙风格。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paimon_sft.bridge_quality import main


if __name__ == "__main__":
    raise SystemExit(main())
