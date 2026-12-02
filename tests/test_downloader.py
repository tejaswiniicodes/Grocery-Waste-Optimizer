from __future__ import annotations

import csv
import hashlib
import sys
import zipfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import download_data


def test_sha256_matches_standard_library(tmp_path: Path) -> None:
    path = tmp_path / "payload.csv"
    path.write_bytes(b"sku,qty\nA,3\n")
    assert download_data.sha256_file(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_validates_csv_and_rejects_html_error_page(tmp_path: Path) -> None:
    good = tmp_path / "table.csv"
    good.write_text("sku,qty\nA,3\n", encoding="utf-8")
    download_data.validate_download(good)

    bad = tmp_path / "error.csv"
    bad.write_text("<!doctype html><title>Not found</title>", encoding="utf-8")
    with pytest.raises(download_data.DownloadError, match="HTML"):
        download_data.validate_download(bad)


def test_validates_parquet_magic_bytes(tmp_path: Path) -> None:
    bad = tmp_path / "not-really.parquet"
    bad.write_bytes(b"not parquet data")
    with pytest.raises(download_data.DownloadError, match="Parquet"):
        download_data.validate_download(bad)


def test_safe_extract_keeps_files_inside_target(tmp_path: Path) -> None:
    archive_path = tmp_path / "safe.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("nested/table.csv", "a,b\n1,2\n")
    extracted = download_data.safe_extract(archive_path, tmp_path / "unpacked")
    assert len(extracted) == 1
    assert extracted[0].read_text(encoding="utf-8").startswith("a,b")


def test_safe_extract_rejects_path_traversal(tmp_path: Path) -> None:
    archive_path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("../escape.txt", "no")
    with pytest.raises(download_data.DownloadError, match="Unsafe archive path"):
        download_data.safe_extract(archive_path, tmp_path / "unpacked")
    assert not (tmp_path / "escape.txt").exists()


def test_manifest_contains_all_seven_configured_datasets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = tmp_path / "dataset_manifest.csv"
    report = tmp_path / "acquisition_report.json"
    monkeypatch.setattr(download_data, "MANIFEST", manifest)
    monkeypatch.setattr(download_data, "ACQUISITION_REPORT", report)
    download_data._write_outputs({})
    with manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 7
    assert {row["download_status"] for row in rows} == {"not_attempted"}
    assert report.exists()

