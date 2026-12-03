"""Download the two public source files into data/raw and verify their checksums."""
import hashlib
import os
import urllib.request

import config

FILES = [
    (config.TELEGRAM_URL, "telegram_data.txt", config.TELEGRAM_SHA256),
    (config.GIS_URL, "reviews_2gis.csv", config.GIS_SHA256),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs(config.RAW_DIR, exist_ok=True)
    for url, name, expected in FILES:
        path = os.path.join(config.RAW_DIR, name)
        if not os.path.exists(path):
            print(f"downloading {name} ...")
            urllib.request.urlretrieve(url, path)
        ok = sha256(path) == expected
        print(f"{name}: {'OK' if ok else 'CHECKSUM MISMATCH'}")
        if not ok:
            raise SystemExit(f"{name} differs from the version used in this project")


if __name__ == "__main__":
    main()
