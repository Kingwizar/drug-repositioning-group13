"""Download the data used by the project.

- data/raw/: the Kaggle "Drug Repositioning" dataset. No Kaggle account is needed.
  Each file is checked against a known SHA-256, so everyone works on the same data.
- data/ctd/: the current CTD release, used only to analyse results (what kind of
  link each pair is, and which links were added after the Kaggle dataset was built).
  CTD is updated monthly, so these files have no fixed checksum.

Usage: python scripts/download_data.py
"""

import hashlib
import io
import ssl
import urllib.request
import zipfile
from pathlib import Path

URL = "https://www.kaggle.com/api/v1/datasets/download/ariasha/drug-repositioning"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RAW_DIR = DATA_DIR / "raw"
CTD_DIR = DATA_DIR / "ctd"
CTD_URL = "https://ctdbase.org/reports/"
CTD_FILES = ["CTD_curated_chemicals_diseases.tsv.gz", "CTD_chemicals.tsv.gz"]


def tls_context() -> ssl.SSLContext:
    """Trust certifi's CA bundle when it is installed.

    The python.org build of Python on macOS ships without root certificates, so a plain
    urlopen fails with CERTIFICATE_VERIFY_FAILED there. certifi comes with requests.
    """
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


SHA256 = {
    "diseasesInfo.csv": "3d11d07755053d553bfebee87fb4ccbbd97c4aa5024c57733d97071e8f6669f3",
    "drugsInfo.csv": "96e9ccfb3772d8af8da14060c9ca17d4c81cf9390728ebfef8bb5fb722ee0b65",
    "mapping.csv": "7a028446c898b118db4fe9d068bf39092a6e3079e14e80c8daffed769c108ff8",
}


def is_valid(path: Path) -> bool:
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == SHA256[path.name]


def download_ctd() -> None:
    CTD_DIR.mkdir(parents=True, exist_ok=True)
    for name in CTD_FILES:
        path = CTD_DIR / name
        if path.is_file():
            print(f"{name} already in {CTD_DIR}")
            continue
        print(f"Downloading {CTD_URL}{name}")
        with urllib.request.urlopen(CTD_URL + name, timeout=120, context=tls_context()) as response:
            path.write_bytes(response.read())


def download_kaggle() -> None:
    if all(is_valid(RAW_DIR / name) for name in SHA256):
        print(f"Dataset already in {RAW_DIR}")
        return

    print(f"Downloading {URL}")
    with urllib.request.urlopen(URL, timeout=60, context=tls_context()) as response:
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
    download_kaggle()
    download_ctd()
