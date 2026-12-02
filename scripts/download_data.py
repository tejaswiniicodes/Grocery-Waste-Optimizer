"""Download and safely unpack the seven Project 24 datasets.

Run from any directory with the project environment active:
    python scripts/download_data.py --dataset freshretailnet
    python scripts/download_data.py --all

Raw source files are never transformed in place. A Kaggle preview fallback is
kept explicitly marked as unverified and never called an official download.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
import yaml
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DEFAULT = ROOT / "configs" / "datasets.yaml"
MANIFEST = ROOT / "reports" / "dataset_manifest.csv"
ACQUISITION_REPORT = ROOT / "reports" / "acquisition_report.json"
LOG_PATH = ROOT / "logs" / "download_data.log"
MANIFEST_FIELDS = [
    "dataset_id", "dataset_name", "source_url", "download_url", "local_file_path",
    "file_format", "file_size_bytes", "row_count", "column_count", "license",
    "source_version", "download_timestamp", "sha256", "data_origin",
    "download_status", "notes",
]


class DownloadError(RuntimeError):
    """A source could not provide a verifiable file."""


class BlockedError(DownloadError):
    """A source requires access, approval, or an unavailable manual action."""


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        loaded = yaml.safe_load(stream) or {}
    datasets = loaded.get("datasets")
    if not isinstance(datasets, dict) or len(datasets) != 7:
        raise ValueError("datasets.yaml must define all seven dataset configurations")
    return datasets


def _session() -> requests.Session:
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        status=5,
        backoff_factor=1.0,
        status_forcelist=(408, 425, 429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "HEAD"}),
        respect_retry_after_header=True,
    )
    session = requests.Session()
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "Project24-GroceryWasteOptimizer/0.1 (academic data acquisition)"})
    return session


def _looks_like_html(prefix: bytes, content_type: str = "") -> bool:
    start = prefix.lstrip().lower()
    return (
        "text/html" in content_type.lower()
        or start.startswith(b"<!doctype html")
        or start.startswith(b"<html")
        or start.startswith(b"<?xml") and b"html" in start[:300]
    )


def validate_download(path: Path) -> None:
    """Reject empty files and HTML/error pages; verify common file signatures."""
    if not path.is_file() or path.stat().st_size == 0:
        raise DownloadError(f"Downloaded file is missing or empty: {path.name}")
    with path.open("rb") as stream:
        prefix = stream.read(4096)
        stream.seek(max(0, path.stat().st_size - 8))
        suffix = stream.read(8)
    if _looks_like_html(prefix):
        raise DownloadError(f"Server returned HTML instead of {path.suffix or 'a data file'}: {path.name}")

    ext = path.suffix.lower()
    if ext == ".parquet" and (not prefix.startswith(b"PAR1") or not suffix.endswith(b"PAR1")):
        raise DownloadError(f"Invalid Parquet magic bytes: {path.name}")
    if ext == ".zip" and not zipfile.is_zipfile(path):
        raise DownloadError(f"Invalid ZIP archive: {path.name}")
    if ext == ".json":
        try:
            with path.open("r", encoding="utf-8-sig") as stream:
                json.load(stream)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DownloadError(f"Invalid JSON file: {path.name}: {exc}") from exc
    if ext in {".csv", ".tsv"}:
        try:
            text = prefix.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DownloadError(f"CSV/TSV is not UTF-8 compatible: {path.name}") from exc
        if not text.strip() or text.lstrip().startswith(("<", "{\"error\"")):
            raise DownloadError(f"CSV/TSV does not contain a recognizable text table: {path.name}")
        if not any(char in text.splitlines()[0] for char in ",;\t|"):
            raise DownloadError(f"CSV/TSV header has no visible delimiter: {path.name}")
    if ext == ".xls" and not (prefix.startswith(bytes.fromhex("D0CF11E0")) or prefix.startswith(b"PK\x03\x04")):
        raise DownloadError(f"Invalid Excel binary signature: {path.name}")
    if ext == ".xlsx" and not zipfile.is_zipfile(path):
        raise DownloadError(f"Invalid XLSX archive: {path.name}")


def _http_download(url: str, destination: Path, session: requests.Session) -> tuple[Path, str]:
    """Stream a URL with retry/resume support and preserve its chosen filename."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        try:
            validate_download(destination)
            return destination, url
        except DownloadError:
            # A prior partial or invalid file is never treated as a successful download.
            destination.unlink()

    partial = destination.with_name(destination.name + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    response = session.get(url, headers=headers, stream=True, timeout=(20, 120), allow_redirects=True)
    if response.status_code in (401, 403, 451):
        raise BlockedError(f"HTTP {response.status_code}; source requires access or permission: {url}")
    if response.status_code not in (200, 206):
        raise DownloadError(f"HTTP {response.status_code} from {url}")
    append = offset > 0 and response.status_code == 206
    if offset and response.status_code == 200:
        offset = 0
    total = response.headers.get("Content-Length")
    total_bytes = (int(total) + offset) if total and total.isdigit() else None
    first_chunk = b""
    mode = "ab" if append else "wb"
    with partial.open(mode) as stream, tqdm(
        total=total_bytes, initial=offset, unit="B", unit_scale=True,
        desc=destination.name, leave=False,
    ) as progress:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if not chunk:
                continue
            if not first_chunk:
                first_chunk = chunk[:4096]
                if _looks_like_html(first_chunk, response.headers.get("Content-Type", "")):
                    raise DownloadError(f"Server returned an HTML page for {url}")
            stream.write(chunk)
            progress.update(len(chunk))
    response.close()
    partial.replace(destination)
    try:
        validate_download(destination)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return destination, response.url


def safe_extract(zip_path: Path, destination: Path) -> list[Path]:
    """Extract a ZIP while rejecting path traversal and symlink entries."""
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if target != root and root not in target.parents:
                raise DownloadError(f"Unsafe archive path rejected: {member.filename}")
            mode = member.external_attr >> 16
            if (mode & 0o170000) == 0o120000:
                raise DownloadError(f"Archive symlink rejected: {member.filename}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("wb") as sink:
                shutil.copyfileobj(source, sink)
            extracted.append(target)
    return extracted


def _file_record(dataset_id: str, cfg: dict[str, Any], path: Path, url: str,
                 status: str = "success", origin: str | None = None,
                 source_version: str | None = None) -> dict[str, Any]:
    return {
        "dataset_id": dataset_id,
        "dataset_name": cfg["name"],
        "source_url": cfg["source_url"],
        "download_url": url,
        "local_file_path": path.relative_to(ROOT).as_posix(),
        "file_format": path.suffix.lstrip(".").lower() or "unknown",
        "file_size_bytes": path.stat().st_size,
        "row_count": "",
        "column_count": "",
        "license": cfg.get("license", "Not stated"),
        "source_version": source_version or cfg.get("source_version", "Not reported"),
        "download_timestamp": now_utc(),
        "sha256": sha256_file(path),
        "data_origin": origin or cfg.get("data_origin", "unknown"),
        "download_status": status,
        "notes": cfg.get("notes", ""),
    }


def _write_outputs(results: dict[str, Any]) -> None:
    REPORTS = ROOT / "reports"
    REPORTS.mkdir(parents=True, exist_ok=True)
    configs = _load_config(CONFIG_DEFAULT)
    complete_results = dict(results)
    for dataset_id, cfg in configs.items():
        complete_results.setdefault(dataset_id, {
            "dataset_name": cfg["name"], "status": "not_attempted",
            "started_at_utc": None, "finished_at_utc": None,
            "source_url": cfg["source_url"], "source_version": cfg.get("source_version", "Not reported"),
            "notes": "Not attempted in this invocation.", "files": [],
        })
    with ACQUISITION_REPORT.open("w", encoding="utf-8", newline="") as stream:
        json.dump({"generated_at_utc": now_utc(), "datasets": complete_results}, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    all_rows = []
    for dataset_id, item in complete_results.items():
        if item.get("files"):
            all_rows.extend(item["files"])
            continue
        cfg = configs[dataset_id]
        all_rows.append({
            "dataset_id": dataset_id, "dataset_name": cfg["name"], "source_url": cfg["source_url"],
            "download_url": "", "local_file_path": "", "file_format": "", "file_size_bytes": "",
            "row_count": "", "column_count": "", "license": cfg.get("license", "Not stated"),
            "source_version": item.get("source_version", cfg.get("source_version", "Not reported")),
            "download_timestamp": item.get("finished_at_utc", ""), "sha256": "",
            "data_origin": cfg.get("data_origin", "unknown"), "download_status": item.get("status", "not_attempted"),
            "notes": item.get("notes", cfg.get("notes", "")),
        })
    with MANIFEST.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)


def _copy_tree_files(source: Path, destination: Path) -> list[Path]:
    files: list[Path] = []
    for source_file in sorted(source.rglob("*")):
        if not source_file.is_file():
            continue
        relative = source_file.relative_to(source)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.stat().st_size != source_file.stat().st_size:
            shutil.copy2(source_file, target)
        files.append(target)
    return files


def download_freshretailnet(cfg: dict[str, Any], session: requests.Session) -> tuple[list[tuple[Path, str]], str]:
    del session
    from huggingface_hub import HfApi, hf_hub_download

    destination = ROOT / cfg["destination"]
    destination.mkdir(parents=True, exist_ok=True)
    repo_id = "Dingdong-Inc/FreshRetailNet-50K"
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
    info = HfApi().dataset_info(repo_id, revision="main", token=token)
    revision = getattr(info, "sha", None) or "main (commit unavailable)"
    downloaded: list[tuple[Path, str]] = []
    for filename in ("data/train.parquet", "data/eval.parquet"):
        local = Path(hf_hub_download(
            repo_id=repo_id, repo_type="dataset", filename=filename,
            revision="main", local_dir=destination, token=token,
        ))
        validate_download(local)
        downloaded.append((local, f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/{filename}"))
    return downloaded, revision


def download_grocery_inventory(cfg: dict[str, Any], session: requests.Session) -> tuple[list[tuple[Path, str, str]], str]:
    del session
    destination = ROOT / cfg["destination"]
    destination.mkdir(parents=True, exist_ok=True)
    try:
        import kagglehub

        cached = Path(kagglehub.dataset_download("salahuddinahmedshuvo/grocery-inventory-and-sales-dataset"))
        copied = _copy_tree_files(cached, destination)
        if not copied:
            raise DownloadError("KaggleHub returned a dataset cache directory with no files")
        result = [(path, cfg["source_url"], "real_world_unverified_provenance") for path in copied]
        return result, "KaggleHub cache metadata unavailable"
    except Exception as primary_error:
        # The user supplied this preview as an alternative. It remains explicitly unverified.
        preview = cfg.get("alternative_url")
        if not preview:
            if "401" in str(primary_error) or "403" in str(primary_error) or "credentials" in str(primary_error).lower():
                raise BlockedError(f"Kaggle authentication/access required: {primary_error}") from primary_error
            raise
        parsed = urlparse(preview)
        # parsed.path retains /blob/; replace it before composing the raw URL.
        raw_url = "https://raw.githubusercontent.com/" + parsed.path.strip("/").replace("/blob/", "/")
        filename = Path(parsed.path).name
        try:
            path, final_url = _http_download(raw_url, destination / filename, _session())
            return [(path, final_url, "unverified_provenance_preview")], f"KaggleHub blocked/failed; preview used: {primary_error}"
        except Exception as fallback_error:
            raise BlockedError(f"Kaggle source failed ({primary_error}); supplied preview also failed ({fallback_error})") from fallback_error


def download_http_files(dataset_id: str, cfg: dict[str, Any], session: requests.Session) -> list[tuple[Path, str]]:
    destination = ROOT / cfg["destination"]
    destination.mkdir(parents=True, exist_ok=True)
    records: list[tuple[Path, str]] = []
    for url in cfg.get("download_urls", []):
        name = Path(urlparse(url).path).name
        if not name or name in {"file_downloaded", "zip"}:
            name = f"{dataset_id}_v1.zip"
        path, final_url = _http_download(url, destination / name, session)
        if path.suffix.lower() != ".zip" and zipfile.is_zipfile(path):
            server_name = Path(urlparse(final_url).path).name
            archive_path = destination / (server_name if server_name.lower().endswith(".zip") else f"{dataset_id}_v1.zip")
            if path != archive_path:
                if archive_path.exists():
                    archive_path.unlink()
                path.replace(archive_path)
            path = archive_path
        # Keep the configured public endpoint in the manifest. Some hosts redirect
        # to short-lived, signed storage URLs that should not be recorded.
        records.append((path, url))
        if path.suffix.lower() == ".zip":
            records.extend((p, url) for p in safe_extract(path, destination / "extracted"))
    return records


def download_kaufland(cfg: dict[str, Any], session: requests.Session) -> list[tuple[Path, str]]:
    return download_http_files("kaufland", cfg, session)


def download_foodkeeper(cfg: dict[str, Any], session: requests.Session) -> tuple[list[tuple[Path, str]], str]:
    destination = ROOT / cfg["destination"]
    destination.mkdir(parents=True, exist_ok=True)
    urls = list(cfg.get("download_urls", []))
    existing = []
    for path in sorted(destination.iterdir()):
        if path.is_file() and path.suffix.lower() in {".json", ".csv", ".xlsx", ".xls"}:
            try:
                validate_download(path)
            except DownloadError:
                continue
            url = next((item for item in urls if Path(urlparse(item).path).name.lower() == path.name.lower()), cfg["source_url"])
            existing.append((path, url))
    downloaded: list[tuple[Path, str]] = list(existing)
    existing_urls = {url for _, url in existing}
    failures: list[str] = []
    for url in urls:
        if url in existing_urls:
            continue
        name = Path(urlparse(url).path).name
        try:
            path, _ = _http_download(url, destination / name, session)
            downloaded.append((path, url))
        except (BlockedError, DownloadError, requests.RequestException) as exc:
            failures.append(f"{Path(urlparse(url).path).name}: {exc}")
    if downloaded:
        file_note = "Valid local official resources: " + ", ".join(path.name for path, _ in downloaded)
        if failures:
            file_note += ". Other resource attempt(s): " + "; ".join(failures)
        return downloaded, file_note
    if failures and all("HTTP 403" in failure or "HTTP 401" in failure for failure in failures):
        raise BlockedError("All configured official FoodKeeper resources were blocked: " + "; ".join(failures))
    raise DownloadError("No valid FoodKeeper resource downloaded: " + "; ".join(failures))


def download_cold_chain(cfg: dict[str, Any], session: requests.Session) -> list[tuple[Path, str]]:
    files = download_http_files("cold_chain", cfg, session)
    if not files:
        raise DownloadError("Mendeley returned no files")
    return files


def download_fao(cfg: dict[str, Any], session: requests.Session) -> tuple[list[tuple[Path, str]], str]:
    """Probe FAO's official app for a machine-readable export without saving HTML."""
    destination = ROOT / cfg["destination"]
    destination.mkdir(parents=True, exist_ok=True)
    existing_csvs = sorted(
        path for path in destination.glob("*.csv")
        if path.is_file() and path.stat().st_size > 0
    )
    if existing_csvs:
        for path in existing_csvs:
            validate_download(path)
        return [(path, cfg["interactive_app_url"]) for path in existing_csvs], cfg.get(
            "source_version", "FAO interactive database export"
        )

    app_url = cfg["interactive_app_url"]
    response = session.get(app_url, timeout=(20, 60), allow_redirects=True)
    response.raise_for_status()
    if _looks_like_html(response.content[:4096], response.headers.get("Content-Type", "")):
        # A Shiny page is an interactive interface, not a data file. Never save it as data.
        raise BlockedError(
            "FAO's official source opens an interactive Shiny database. No stable direct export URL "
            "was exposed by the HTTP response; use the app's Data > Filtered Data export and record its filters."
        )
    content_disposition = response.headers.get("Content-Disposition", "")
    name = content_disposition.split("filename=")[-1].strip('"') if "filename=" in content_disposition else "fao_food_loss_waste.csv"
    path = destination / Path(name).name
    path.write_bytes(response.content)
    validate_download(path)
    return [(path, response.url)], "FAO app returned a direct machine-readable response"


def download_m5(cfg: dict[str, Any]) -> tuple[list[tuple[Path, str]], str]:
    destination = ROOT / cfg["destination"]
    destination.mkdir(parents=True, exist_ok=True)
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        api.competition_download_files("m5-forecasting-accuracy", path=str(destination), quiet=False)
    except Exception as exc:
        text = str(exc)
        lower = text.lower()
        if any(x in lower for x in ("401", "403", "unauthorized", "credentials", "accept the rules", "competition rules")):
            raise BlockedError(
                "M5 download requires Kaggle authentication and/or acceptance of the competition rules "
                "in the user's Kaggle account: kaggle.com/competitions/m5-forecasting-accuracy/rules. "
                "No credentials were read or printed."
            ) from exc
        raise BlockedError(f"Kaggle API could not download M5 in this environment: {text}") from exc

    archives = sorted(destination.glob("*.zip"))
    if not archives:
        raise DownloadError("Kaggle API completed without a ZIP archive in the destination")
    result: list[tuple[Path, str]] = []
    for archive in archives:
        validate_download(archive)
        result.append((archive, cfg["source_url"]))
        for extracted in safe_extract(archive, destination / "extracted"):
            result.append((extracted, cfg["source_url"]))
    expected = {"sales_train_validation.csv", "sales_train_evaluation.csv", "sell_prices.csv", "calendar.csv"}
    available = {p.name for p, _ in result}
    missing = sorted(expected - available)
    if missing:
        raise DownloadError(f"M5 archive is missing expected files: {', '.join(missing)}")
    return result, "Kaggle competition download"


def acquire_one(dataset_id: str, cfg: dict[str, Any], session: requests.Session) -> dict[str, Any]:
    started = now_utc()
    files: list[dict[str, Any]] = []
    note = cfg.get("notes", "")
    status = "failed"
    try:
        method = cfg["method"]
        version = cfg.get("source_version", "Not reported")
        if method == "huggingface_hub":
            pairs, version = download_freshretailnet(cfg, session)
            tagged = [(p, url, None) for p, url in pairs]
        elif method == "kagglehub":
            tagged, version = download_grocery_inventory(cfg, session)
        elif method in {"official_http", "official_case_resource_http", "mendeley_public_api"}:
            if dataset_id == "foodkeeper":
                pairs, note = download_foodkeeper(cfg, session)
            else:
                pairs = (download_kaufland(cfg, session) if dataset_id == "kaufland"
                     else download_cold_chain(cfg, session))
            tagged = [(p, url, None) for p, url in pairs]
        elif method == "fao_interactive_export":
            pairs, note = download_fao(cfg, session)
            tagged = [(p, url, None) for p, url in pairs]
        elif method == "kaggle_competition_cli":
            pairs, version = download_m5(cfg)
            tagged = [(p, url, None) for p, url in pairs]
        else:
            raise DownloadError(f"Unsupported download method in config: {method}")

        for path, url, origin in tagged:
            validate_download(path)
            files.append(_file_record(dataset_id, cfg, path, url, origin=origin, source_version=version))
        if dataset_id == "grocery_inventory" and "preview" in " ".join(f["data_origin"] for f in files):
            status = "partial"
            note = f"Official Kaggle download unavailable; downloaded supplied preview with unverified provenance. {version}"
        elif dataset_id == "foodkeeper" and len(files) < len(cfg.get("download_urls", [])):
            status = "partial"
            note = f"Only {len(files)} of {len(cfg.get('download_urls', []))} configured official resources downloaded. {note}"
        else:
            status = "success" if files else "failed"
    except BlockedError as exc:
        status, note = "blocked", str(exc)
    except Exception as exc:  # per-dataset failure must not stop the other six sources
        status, note = "failed", f"{type(exc).__name__}: {exc}"
        logging.exception("Acquisition failed for %s", dataset_id)
    return {
        "dataset_name": cfg["name"],
        "status": status,
        "started_at_utc": started,
        "finished_at_utc": now_utc(),
        "source_url": cfg["source_url"],
        "source_version": version if "version" in locals() else cfg.get("source_version", "Not reported"),
        "notes": note,
        "files": files,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all", action="store_true", help="attempt all seven datasets")
    selection.add_argument("--dataset", choices=[
        "freshretailnet", "grocery_inventory", "foodkeeper", "cold_chain",
        "kaufland", "fao_food_waste", "m5_forecasting",
    ])
    parser.add_argument("--config", type=Path, default=CONFIG_DEFAULT)
    args = parser.parse_args(argv)

    ROOT.joinpath("logs").mkdir(exist_ok=True)
    logging.basicConfig(
        filename=LOG_PATH, level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s", encoding="utf-8",
    )
    configs = _load_config(args.config)
    selected = list(configs) if args.all else [args.dataset]
    session = _session()
    results: dict[str, Any] = {}
    if ACQUISITION_REPORT.exists():
        try:
            with ACQUISITION_REPORT.open("r", encoding="utf-8") as stream:
                results.update(json.load(stream).get("datasets", {}))
        except (OSError, json.JSONDecodeError):
            logging.warning("Prior acquisition report could not be read; a fresh report will be written")
    for dataset_id in selected:
        print(f"\n[{dataset_id}] {configs[dataset_id]['name']}")
        result = acquire_one(dataset_id, configs[dataset_id], session)
        results[dataset_id] = result
        print(f"Status: {result['status']} | files recorded: {len(result['files'])}")
        if result["status"] in {"blocked", "failed", "partial"}:
            print(f"Notes: {result['notes']}")
        _write_outputs(results)

    print(f"\nAcquisition report: {ACQUISITION_REPORT.relative_to(ROOT)}")
    print(f"Dataset manifest: {MANIFEST.relative_to(ROOT)}")
    return 0 if all(item["status"] in {"success", "partial"} for item in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
