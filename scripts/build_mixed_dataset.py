#!/usr/bin/env python3
"""构建桥接语料与游戏原句的可训练混合数据集。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paimon_sft.mixed_dataset import main


if __name__ == "__main__":
    raise SystemExit(main())
