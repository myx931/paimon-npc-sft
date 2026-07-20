#!/usr/bin/env python3
"""Round 3 桥接数据 pilot 构建入口。"""

from pathlib import Path
import sys

# 允许在未执行 editable install 的干净仓库中直接运行入口。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paimon_sft.bridge_data import main


if __name__ == "__main__":
    raise SystemExit(main())
