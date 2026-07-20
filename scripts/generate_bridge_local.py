#!/usr/bin/env python3
"""使用本地 Qwen 生成 Round 3 桥接语料。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paimon_sft.local_generation import main


if __name__ == "__main__":
    raise SystemExit(main())
