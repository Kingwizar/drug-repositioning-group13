"""Download the Kaggle "Drug Repositioning" dataset into data/raw/.

No Kaggle account is needed. Each file is checked against a known SHA-256, so
everyone in the group works on exactly the same data.

Usage: python scripts/download_data.py
"""

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://www.kaggle.com/api/v1/datasets/download/ariasha/drug-repositioning"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
SHA256 = {
    "diseasesInfo.csv": "3d11d07755053d553bfebee87fb4ccbbd97c4aa5024c57733d97071e8f6669f3",
    "drugsInfo.csv": "96e9ccfb3772d8af8da14060c9ca17d4c81cf9390728ebfef8bb5fb722ee0b65",
    "mapping.csv": "7a028446c898b118db4fe9d068bf39092a6e3079e14e80c8daffed769c108ff8",
}


def is_valid(path: Path) -> bool:
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == SHA256[path.name]


def main() -> None:
    if all(is_valid(RAW_DIR / name) for name in SHA256):
        print(f"Dataset already in {RAW_DIR}")
        return

    print(f"Downloading {URL}")
    with urllib.request.urlopen(URL, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in SHA256:
        path = RAW_DIR / name
        path.write_bytes(archive.read(name))
        if not is_valid(path):
            raise SystemExit(f"{name}: unexpected checksum, the Kaggle dataset may have changed")
        print(f"  {name}: {path.stat().st_size:,} bytes")
    print(f"Dataset ready in {RAW_DIR}")


if __name__ == "__main__":
    main()
