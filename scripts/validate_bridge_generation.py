#!/usr/bin/env python3
"""校验 AI 生成的 Round 3 桥接语料批次。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paimon_sft.bridge_generation import main


if __name__ == "__main__":
    raise SystemExit(main())
