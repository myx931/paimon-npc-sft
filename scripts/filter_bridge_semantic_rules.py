#!/usr/bin/env python3
"""用确定性语义规则过滤 AI 审查漏判项。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paimon_sft.bridge_semantic_rules import main


if __name__ == "__main__":
    raise SystemExit(main())
