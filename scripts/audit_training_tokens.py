#!/usr/bin/env python3
"""用本地 Qwen tokenizer 审计最终混合训练数据。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paimon_sft.training_token_audit import main


if __name__ == "__main__":
    raise SystemExit(main())
