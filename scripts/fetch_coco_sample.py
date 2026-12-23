"""Fetch only the COCO val2017 photos that show our tabletop objects, plus their labels.

The annotations archive is read through HTTP range requests, so only the validation labels are transferred.
"""

import io
import json
import random
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
TARGETS = ["bottle", "cup", "bowl", "remote", "mouse", "apple", "teddy bear", "scissors", "book"]
PER_CLASS, MIN_AREA = 20, 1500
OUT = Path("data/coco_sample")


class RangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(request, timeout=60) as r:
            data = r.read()
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def main() -> None:
    with zipfile.ZipFile(io.BufferedReader(RangeFile(URL), 1 << 22)) as z:
        coco = json.loads(z.read("annotations/instances_val2017.json"))
    names = {c["id"]: c["name"] for c in coco["categories"]}
    images = {i["id"]: i for i in coco["images"]}
    objects: dict[int, list] = {}
    for a in coco["annotations"]:
        if not a["iscrowd"]:
            objects.setdefault(a["image_id"], []).append(
                {"name": names[a["category_id"]], "box": a["bbox"], "area": a["area"]}
            )

    random.seed(0)
    picked = set()
    for target in TARGETS:
        ids = sorted(
            i
            for i, objs in objects.items()
            if any(o["name"] == target and o["area"] > MIN_AREA for o in objs)
        )
        picked.update(random.sample(ids, min(PER_CLASS, len(ids))))

    (OUT / "images").mkdir(parents=True, exist_ok=True)

    def download(image_id: int) -> None:
        path = OUT / "images" / images[image_id]["file_name"]
        if not path.exists():
            path.write_bytes(urllib.request.urlopen(images[image_id]["coco_url"], timeout=60).read())

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(download, sorted(picked)))
    (OUT / "labels.json").write_text(json.dumps({images[i]["file_name"]: objects[i] for i in sorted(picked)}))
    print(f"{len(picked)} photos in {OUT}")


if __name__ == "__main__":
    main()
