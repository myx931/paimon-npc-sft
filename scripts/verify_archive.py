#!/usr/bin/env python3
"""验证各轮归档清单中的路径和哈希。"""

from pathlib import Path
import sys

# 归档检查应能在未安装项目包时从仓库根目录直接执行。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paimon_sft.archive_manifest import main


if __name__ == "__main__":
    raise SystemExit(main())
