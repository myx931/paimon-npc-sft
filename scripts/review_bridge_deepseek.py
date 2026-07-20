#!/usr/bin/env python3
"""调用 DeepSeek 审查桥接候选；需显式确认付费 API。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paimon_sft.deepseek_review import main


if __name__ == "__main__":
    raise SystemExit(main())
