"""迭代归档清单校验测试。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from paimon_sft.archive_manifest import verify_manifest


def test_verify_manifest_accepts_matching_artifact(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.txt"
    artifact.write_text("round artifact", encoding="utf-8")
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "round_id": "fixture-round",
                "status": "closed",
                "artifacts": [{"path": "artifact.txt", "sha256": digest}],
            }
        ),
        encoding="utf-8",
    )

    report = verify_manifest(manifest, project_root=tmp_path)

    assert report["passed"] is True
    assert report["artifact_count"] == 1


def test_verify_manifest_reports_hash_mismatch(tmp_path: Path) -> None:
    (tmp_path / "artifact.txt").write_text("changed", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "round_id": "fixture-round",
                "status": "closed",
                "artifacts": [{"path": "artifact.txt", "sha256": "0" * 64}],
            }
        ),
        encoding="utf-8",
    )

    report = verify_manifest(manifest, project_root=tmp_path)

    assert report["passed"] is False


def test_verify_manifest_rejects_parent_path(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "artifacts": [{"path": "../outside", "sha256": "0" * 64}],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="项目内"):
        verify_manifest(manifest, project_root=tmp_path)


def test_verify_archive_script_imports_without_editable_install() -> None:
    project_root = Path(__file__).resolve().parents[1]

    result = subprocess.run(
        [sys.executable, "scripts/verify_archive.py", "--help"],
        cwd=project_root,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "--dry-run" in result.stdout
