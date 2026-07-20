"""校验迭代归档清单引用的产物路径和 SHA-256。"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paimon_sft.inspection import JsonObject


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(manifest_path: Path, *, project_root: Path = Path(".")) -> JsonObject:
    """逐项核对归档；路径必须相对项目根目录且不得越界。"""

    value = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{manifest_path} 必须是 JSON object")
    artifacts = value.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError(f"{manifest_path} 缺少 artifacts")
    results: list[JsonObject] = []
    passed = True
    for index, artifact in enumerate(artifacts, start=1):
        if not isinstance(artifact, Mapping):
            raise ValueError(f"{manifest_path} artifact {index} 必须是对象")
        raw_path = artifact.get("path")
        expected_hash = artifact.get("sha256")
        if not isinstance(raw_path, str) or not isinstance(expected_hash, str):
            raise ValueError(f"{manifest_path} artifact {index} 字段无效")
        relative_path = Path(raw_path)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"归档路径必须位于项目内: {raw_path}")
        path = project_root / relative_path
        exists = path.is_file()
        actual_hash = _sha256(path) if exists else None
        matched = bool(exists and actual_hash == expected_hash)
        passed = passed and matched
        results.append(
            {
                "path": raw_path,
                "exists": exists,
                "expected_sha256": expected_hash,
                "actual_sha256": actual_hash,
                "matched": matched,
            }
        )
    return {
        "manifest": manifest_path.as_posix(),
        "round_id": value.get("round_id"),
        "status": value.get("status"),
        "passed": passed,
        "artifact_count": len(results),
        "artifacts": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        action="append",
        default=[],
        help="可重复传入；默认检查所有已归档轮次",
    )
    parser.add_argument("--output", type=Path, default=Path("reports/archive/verification.json"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    manifests = args.manifest or [
        Path("reports/archive/round_1/manifest.json"),
        Path("reports/archive/round_2/manifest.json"),
        Path("reports/archive/round_3/manifest.json"),
    ]
    results = [verify_manifest(path) for path in manifests]
    report: JsonObject = {
        "schema_version": "1.0",
        "passed": all(bool(result["passed"]) for result in results),
        "manifest_count": len(results),
        "results": results,
        "business_outputs_written": not args.dry_run,
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(rendered)
    if not report["passed"]:
        raise ValueError("归档产物缺失或哈希不匹配")
    if args.dry_run:
        return 0
    if args.output.exists() and not args.force:
        raise FileExistsError(f"输出已存在，使用 --force 明确覆盖: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(f"{rendered}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
