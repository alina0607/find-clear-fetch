"""Download the SO-101 arm model (Apache 2.0) from MuJoCo Menagerie at a pinned commit."""

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

COMMIT = "0b8773ab17a2472e819ac366cd9f73d4df352435"
FOLDER = "robotstudio_so101"
REPO = "google-deepmind/mujoco_menagerie"
OUT = Path(__file__).resolve().parents[1] / "third_party"


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def main() -> None:
    tree = json.loads(get(f"https://api.github.com/repos/{REPO}/git/trees/{COMMIT}?recursive=1"))["tree"]
    files = [f for f in tree if f["type"] == "blob" and f["path"].startswith(f"{FOLDER}/")]

    def download(entry: dict) -> None:
        path = OUT / entry["path"]
        if path.exists() and path.stat().st_size == entry["size"]:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(get(f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{entry['path']}"))

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(download, files))
    print(f"{len(files)} files in {OUT / FOLDER}")


if __name__ == "__main__":
    main()
