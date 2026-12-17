from pathlib import Path
import shutil
import zlib
import zipfile

from .archive import RemoteZip


def download(root, train, val):
    root.mkdir(parents=True, exist_ok=True)
    with RemoteZip() as remote, zipfile.ZipFile(remote) as z:
        for split, count in (("val", val), ("train", train)):
            target = root / split
            target.mkdir(exist_ok=True)
            label = root / (split + ".json")
            if not label.exists():
                print("Downloading labels", split, flush=True)
                with z.open(f"bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_{split}.json") as src:
                    with label.with_suffix(".tmp").open("wb") as dst:
                        shutil.copyfileobj(src, dst, 1024**2)
                label.with_suffix(".tmp").replace(label)
            names = [n for n in z.namelist() if f"/images/100k/{split}/" in n and n.endswith(".jpg")]
            if len(names) < count:
                raise ValueError(f"Only {len(names)} images available for {split}")
            for i, name in enumerate(names[:count]):
                file = target / Path(name).name
                if not file.exists() or zlib.crc32(file.read_bytes()) != z.getinfo(name).CRC:
                    file.with_suffix(".tmp").write_bytes(z.read(name))
                    file.with_suffix(".tmp").replace(file)
                if i % 200 == 0:
                    print(split, i, flush=True)
