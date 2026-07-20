#!/usr/bin/env python3
"""合并桥接生成批次并隔离精确重复项。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paimon_sft.generation_merge import main


if __name__ == "__main__":
    raise SystemExit(main())
