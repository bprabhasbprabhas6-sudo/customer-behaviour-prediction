"""Raw-data acquisition and dataset preparation helpers.

Two datasets are supported:

* ``synthetic`` - generated locally from :mod:`webmining.generate`
* ``uci`` - the public *Online Shoppers Purchasing Intention* dataset

The UCI download is cached under ``data/raw/uci`` so the pipeline can run
offline after the first fetch.
"""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

from .config import UCI_CSV_NAME, UCI_RAW_DIR, UCI_URL

UCI_ALT_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "00468/online_shoppers_intention.csv"
)


def ensure_uci_dataset(csv_path: Path | None = None, timeout: int = 120) -> Path:
    """Download and extract the UCI dataset if it is not already present.

    Returns the path to ``online_shoppers_intention.csv``. Raises
    ``RuntimeError`` with an actionable message when the download fails.
    """
    csv_path = csv_path or (UCI_RAW_DIR / UCI_CSV_NAME)
    if csv_path.exists() and csv_path.stat().st_size > 0:
        return csv_path

    UCI_RAW_DIR.mkdir(parents=True, exist_ok=True)
    archive = UCI_RAW_DIR / "online_shoppers_intention.zip"

    errors: list[str] = []
    for url in (UCI_URL, UCI_ALT_URL):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                archive.write_bytes(response.read())
            break
        except Exception as exc:  # pragma: no cover - network dependent
            errors.append(f"{url}: {exc}")
    else:  # pragma: no cover - network dependent
        raise RuntimeError(
            "Could not download the UCI dataset. Download it manually from "
            f"{UCI_URL} and extract {UCI_CSV_NAME} into {UCI_RAW_DIR}.\n"
            + "\n".join(errors)
        )

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
            if not members:
                raise RuntimeError(f"No CSV found inside {archive}")
            with zf.open(members[0]) as src, csv_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    else:  # Some mirrors serve the CSV directly.
        csv_path.write_bytes(archive.read_bytes())
    archive.unlink(missing_ok=True)

    if not csv_path.exists():
        raise RuntimeError(f"UCI extraction failed, expected {csv_path}")
    return csv_path
