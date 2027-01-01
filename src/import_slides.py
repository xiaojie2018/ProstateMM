"""Import only the 441 paper slides from an authorised institutional HDF5 archive."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
import tempfile

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read_slide(blob, spec):
    if len(blob) != spec["bytes"] or hashlib.sha256(blob).hexdigest() != spec["sha256"]:
        raise ValueError("Incorrect source file")
    with h5py.File(io.BytesIO(blob), "r") as handle:
        x = handle["features"][:]
        xy = handle["coords"][:]
    n = spec["n"]
    if (
        x.shape != (n, 768)
        or xy.shape != (n, 2)
        or x.dtype.kind != "f"
        or xy.dtype.kind not in "iuf"
        or not np.isfinite(x).all()
        or not np.isfinite(xy).all()
    ):
        raise ValueError("Invalid feature or coordinate array")
    return x, xy


def load_part(file, spec, output):
    sha = hashlib.sha256()
    with file.open("rb") as stream:
        while b := stream.read(1 << 20):
            sha.update(b)
        if stream.tell() != spec["bytes"] or sha.hexdigest() != spec["sha256"]:
            raise ValueError("Incorrect archive: " + spec["name"])
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:") as tf:
            for member, info in zip(tf, spec["slides"], strict=True):
                if not member.isfile() or member.size != info["bytes"]:
                    raise ValueError("Unexpected HDF5 entry")
                slide = info["slide"]
                if not re.fullmatch("S[0-9]{4}", slide):
                    raise ValueError("Invalid slide alias")
                with tf.extractfile(member) as reader:
                    x, xy = read_slide(reader.read(), info)
                with (output / (slide + ".npz")).open("xb") as dest:
                    Path(dest.name).chmod(0o600)
                    np.savez(dest, features=x, coords=xy)
    print("Imported", file.name, len(spec["slides"]), "slides", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("inputs", type=Path)
    args = parser.parse_args()
    dest = args.inputs.resolve()
    if dest == ROOT or ROOT in dest.parents or (dest / "tiles").exists():
        raise ValueError("Use a restored directory outside the checkout without a tiles directory")
    patients = json.loads((dest / "patients.json").read_text())
    required = sorted(s for p in patients for s in p["slides"])
    specs = json.loads((ROOT / "data/histology_sources.json").read_text())["archives"]
    observed = sorted(q["slide"] for a in specs for q in a["slides"])
    if len(specs) != 33 or len(set(observed)) != 441 or observed != required:
        raise ValueError("Mismatched source and patient lists")
    for a in specs:
        if not (args.archives / a["name"]).is_file():
            raise FileNotFoundError(a["name"])
    with tempfile.TemporaryDirectory(dir=dest) as work:
        output = Path(work) / "tiles"
        output.mkdir(mode=0o700)
        for a in specs:
            load_part(args.archives / a["name"], a, output)
        if (dest / "tiles").exists():
            raise FileExistsError(dest / "tiles")
        output.rename(dest / "tiles")


if __name__ == "__main__":
    main()
