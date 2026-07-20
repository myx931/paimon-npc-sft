#!/usr/bin/env python3
"""校验 Round 3 开发探针隔离。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paimon_sft.development_probe import main


if __name__ == "__main__":
    raise SystemExit(main())
