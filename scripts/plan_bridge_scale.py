#!/usr/bin/env python3
"""生成 Round 3 桥接语料扩量任务清单。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paimon_sft.bridge_scale import main


if __name__ == "__main__":
    raise SystemExit(main())
