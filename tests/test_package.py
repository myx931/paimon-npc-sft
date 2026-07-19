"""最小包导入测试。"""

import paimon_sft


def test_package_is_importable() -> None:
    """包应可通过 src 布局正常导入。"""

    assert paimon_sft.package_name() == "paimon_sft"
    assert paimon_sft.__version__ == "0.1.0"
