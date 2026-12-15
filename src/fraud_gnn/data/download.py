"""Download the Elliptic CSV files from the PyG public dataset host.

The files are the three tables published for Weber et al. (2019). PyTorch
Geometric's ``EllipticBitcoinDataset`` fetches the same zip files from
``https://data.pyg.org/datasets/elliptic``. The Kaggle dataset page is the
publisher's description and states the CC BY-NC-ND 4.0 licence. Raw files are
written only under ``data/raw`` and are gitignored.
"""

from __future__ import annotations

import hashlib
import shutil
import ssl
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import certifi

from fraud_gnn.config import load_config
from fraud_gnn.data.schema import (
    DATASET_LICENCE,
    DATASET_PAGE_URL,
    DOWNLOAD_BASE_URL,
    PAPER_URL,
    RAW_FILES,
)
from fraud_gnn.utils.io import write_json

_CHUNK = 1024 * 1024


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    request = urllib.request.Request(url, headers={"User-Agent": "GraphGuard/0.1"})
    context = ssl.create_default_context(cafile=certifi.where())
    try:
        with urllib.request.urlopen(request, timeout=120, context=context) as response, temporary.open("wb") as handle:
            while chunk := response.read(_CHUNK):
                handle.write(chunk)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    temporary.replace(destination)


def _extract_named_csv(zip_path: Path, expected_name: str, destination: Path) -> None:
    with zipfile.ZipFile(zip_path) as archive:
        matches = [
            name
            for name in archive.namelist()
            if Path(name).name == expected_name and not name.endswith("/")
        ]
        if len(matches) != 1:
            raise FileNotFoundError(
                f"{zip_path.name} should contain exactly one {expected_name}. "
                f"Found {matches or 'none'}."
            )
        member = matches[0]
        if Path(member).is_absolute() or ".." in Path(member).parts:
            raise ValueError(f"Refusing to extract unsafe zip member {member!r}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(member) as source, destination.open("wb") as target:
            shutil.copyfileobj(source, target)


def download_elliptic(raw_dir: Path, force: bool = False) -> dict[str, dict[str, object]]:
    """Download and extract the three Elliptic CSVs. Existing files are kept."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, object]] = {}
    for name in RAW_FILES:
        csv_path = raw_dir / name
        if csv_path.is_file() and csv_path.stat().st_size > 0 and not force:
            status = "already_present"
        else:
            zip_path = raw_dir / f"{name}.zip"
            url = f"{DOWNLOAD_BASE_URL}/{name}.zip"
            print(f"downloading {url}", flush=True)
            _download(url, zip_path)
            _extract_named_csv(zip_path, name, csv_path)
            zip_path.unlink(missing_ok=True)
            status = "downloaded"
        files[name] = {
            "path": f"data/raw/{name}",
            "bytes": csv_path.stat().st_size,
            "sha256": _sha256(csv_path),
            "status": status,
        }
        print(f"{status}: {name} ({files[name]['bytes']} bytes)", flush=True)
    return files


def write_provenance(root: Path, files: dict[str, dict[str, object]]) -> Path:
    """Record the URL, date, licence, and hashes. This file is not the raw data."""
    payload = {
        "dataset": "Elliptic Bitcoin Transaction Dataset",
        "citation": (
            "Weber, M., Domeniconi, G., Chen, J., Weidele, D. K. I., Bellei, C., "
            "Robinson, T., and Leiserson, C. E. (2019). Anti-Money Laundering in "
            "Bitcoin: Experimenting with Graph Convolutional Networks for Financial "
            "Forensics. KDD Workshop on Anomaly Detection in Finance."
        ),
        "paper_url": PAPER_URL,
        "publisher_page": DATASET_PAGE_URL,
        "download_url": DOWNLOAD_BASE_URL,
        "download_note": (
            "CSV zip files were fetched from the PyTorch Geometric public dataset "
            "host, which is the URL hardcoded by EllipticBitcoinDataset. The Kaggle "
            "page is the publisher description used for the licence and feature notes."
        ),
        "licence": DATASET_LICENCE,
        "licence_note": (
            "The publisher page states CC BY-NC-ND 4.0. Raw files stay in data/raw "
            "and must not be committed or redistributed."
        ),
        "downloaded_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "files": files,
    }
    path = root / "data" / "provenance.json"
    write_json(path, payload)
    return path


def main() -> int:
    """Download the dataset if needed and write ``data/provenance.json``."""
    config = load_config()
    files = download_elliptic(config.paths["data_raw"])
    provenance = write_provenance(config.root, files)
    print(f"provenance: {provenance}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
