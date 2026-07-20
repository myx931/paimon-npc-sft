#!/usr/bin/env python3
"""应用桥接语义审查决定并生成 reviewed 三划分。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paimon_sft.bridge_review_filter import main


if __name__ == "__main__":
    raise SystemExit(main())
