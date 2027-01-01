"""Verify and restore authorised ProstateMM inputs outside the public checkout."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def verify(stream, record, output=None):
    sha = hashlib.sha256()
    size = 0
    while block := stream.read(1024 * 1024):
        sha.update(block)
        size += len(block)
        if output is not None:
            output.write(block)
    if size != record["bytes"] or sha.hexdigest() != record["sha256"]:
        raise ValueError(
            "Size or digest mismatch for " + record.get("path", record.get("name", "file"))
        )


def unpack(archive, part, key, dest, gpgdir):
    with archive.open("rb") as stream:
        verify(stream, part)
    command = [
        "gpg",
        "--no-options",
        "--homedir",
        str(gpgdir),
        "--batch",
        "--no-autostart",
        "--no-symkey-cache",
        "--pinentry-mode",
        "loopback",
        "--passphrase-file",
        str(key),
        "--decrypt",
        str(archive),
    ]
    expected = {item["path"]: item for item in part["files"]}
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        try:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
                for member in tar:
                    path = PurePosixPath(member.name)
                    if (
                        member.name not in expected
                        or not member.isfile()
                        or path.is_absolute()
                        or ".." in path.parts
                        or chr(92) in member.name
                        or ":" in member.name
                    ):
                        raise ValueError("Unexpected archive entry")
                    spec = expected.pop(member.name)
                    if spec["bytes"] != member.size:
                        raise ValueError("Unexpected member size")
                    if dest is None:
                        with tar.extractfile(member) as data:
                            verify(data, spec)
                        continue
                    target = dest.joinpath(*path.parts)
                    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                    with tar.extractfile(member) as data, target.open("xb") as output:
                        target.chmod(0o600)
                        verify(data, spec, output)
            while proc.stdout.read(1024 * 1024):
                pass
            if proc.wait() != 0 or expected:
                raise ValueError("Decryption failed or input files are missing")
        finally:
            if proc.poll() is None:
                proc.kill()
    print("Verified", archive.name, len(part["files"]), "files")


def restore(parts, key, destination, with_tiles=False, manifest_dir=ROOT / "data"):
    if not shutil.which("gpg"):
        raise RuntimeError("GnuPG 2.2 or newer is required.")
    if destination is not None:
        destination = destination.resolve()
    if destination is not None and (
        destination == ROOT or ROOT in destination.parents or destination.exists()
    ):
        raise ValueError("Choose a new output directory outside this checkout")
    manifests = ["manifest.json"]
    if with_tiles:
        manifests.append("tiles.json")
    plan = [p for name in manifests for p in json.loads((manifest_dir / name).read_text())["parts"]]
    for part in plan:
        if Path(part["name"]).name != part["name"]:
            raise ValueError("Invalid archive name")
        if not (parts / part["name"]).is_file():
            raise FileNotFoundError(part["name"])
    if destination is None:
        with tempfile.TemporaryDirectory() as gpgdir:
            for part in plan:
                unpack((parts / part["name"]).resolve(), part, key.resolve(), None, Path(gpgdir))
        print("Verified", sum(len(p["files"]) for p in plan), "members without extracting to disk")
        return
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(
        dir=destination.parent
    ) as stage, tempfile.TemporaryDirectory() as gpgdir:
        temp = Path(stage) / "paper"
        temp.mkdir(mode=0o700)
        for part in plan:
            unpack((parts / part["name"]).resolve(), part, key.resolve(), temp, Path(gpgdir))
        if destination.exists():
            raise FileExistsError(destination)
        temp.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", type=Path, help="Directory containing downloaded .gpg files")
    parser.add_argument("key", type=Path, help="Authorised key file stored outside the checkout")
    parser.add_argument("destination", type=Path, help="A new private directory")
    if (ROOT / "data/tiles.json").is_file():
        parser.add_argument("--tiles", action="store_true", help="Also restore the per-tile arrays")
    options = parser.parse_args()
    restore(options.parts, options.key, options.destination, getattr(options, "tiles", False))
