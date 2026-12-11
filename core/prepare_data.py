"""Download HASYv2 and a pinned EMNIST Digits mirror into torchvision layout.

The NIST host sometimes returns HTTP 403. This explicit mirror utility retains
download provenance and verifies the mirror's SHA256 checksums. It downloads
only the Digits subset, rather than the full EMNIST archive.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gzip
import hashlib
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path


def _json(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def _hash_file(path, algorithm="sha256"):
    hasher = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _download(url, target, expected=None, algorithm="sha256"):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and expected and _hash_file(target, algorithm) == expected:
        return
    partial = target.with_name(target.name + ".partial")
    with urllib.request.urlopen(url, timeout=90) as response, partial.open("wb") as stream:
        shutil.copyfileobj(response, stream, length=1024 * 1024)
    if expected and _hash_file(partial, algorithm) != expected:
        raise ValueError("Dataset checksum mismatch: {}".format(target))
    partial.replace(target)
    print("Downloaded {} ({:,} bytes)".format(target, target.stat().st_size), flush=True)


def _prepare_hasy(root):
    from .train_cnn import operator_label
    record = _json("https://zenodo.org/api/records/259444")
    entry = next(item for item in record["files"] if item["key"] == "HASYv2.tar.bz2")
    checksum = entry["checksum"].split(":", 1)[1]
    archive = root / entry["key"]
    _download(entry["links"]["self"], archive, checksum, "md5")
    target = root / "hasyv2"
    target.mkdir(parents=True, exist_ok=True)
    # First read labels, then extract only the four operator classes. HASY has
    # over 100,000 other symbols and extracting them is unnecessary here.
    with tarfile.open(archive, "r:bz2") as bundle:
        members = bundle.getmembers()
        descriptors = {"hasy-data-labels.csv", "symbols.csv", "README.md"}
        for member in members:
            if not member.isfile() or Path(member.name).name not in descriptors:
                continue
            with bundle.extractfile(member) as source, (target / Path(member.name).name).open("wb") as output:
                shutil.copyfileobj(source, output)
    symbols = {}
    with (target / "symbols.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            symbols[row["symbol_id"]] = row.get("latex", "")
    wanted = set()
    with (target / "hasy-data-labels.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if operator_label(row.get("latex") or symbols.get(row.get("symbol_id", ""), "")) is not None:
                wanted.add(row["path"].lstrip("./").replace("\\", "/"))
    with tarfile.open(archive, "r:bz2") as bundle:
        # Extract only regular files; reject archive links and path traversal.
        for member in bundle:
            if not member.isfile():
                continue
            if member.name.lstrip("./").replace("\\", "/") not in wanted:
                continue
            destination = (target / member.name).resolve()
            try:
                destination.relative_to(target.resolve())
            except ValueError as exc:
                raise ValueError("Unsafe HASY archive path") from exc
            destination.parent.mkdir(parents=True, exist_ok=True)
            with bundle.extractfile(member) as source, destination.open("wb") as output:
                shutil.copyfileobj(source, output)
    print("Extracted {} HASYv2 operator images to {}".format(len(wanted), target), flush=True)
    return {"source": "https://zenodo.org/records/259444", "md5": checksum,
            "archive": str(archive), "extracted": str(target), "operator_images": len(wanted)}


def _prepare_emnist(root):
    repository = "tanganke/emnist_digits"
    repository_info = _json("https://huggingface.co/api/datasets/" + repository)
    revision = repository_info["sha"]
    entries = _json("https://huggingface.co/api/datasets/{}/tree/{}?recursive=true".format(repository, revision))
    entries = [item for item in entries if item["path"].startswith("raw/emnist-digits-") and item["path"].endswith(".gz")]
    if len(entries) != 4:
        raise ValueError("EMNIST mirror does not contain the expected four IDX files")
    target = root / "EMNIST" / "raw"
    target.mkdir(parents=True, exist_ok=True)

    def retrieve(entry):
        sha256 = entry.get("lfs", {}).get("oid")
        if not sha256 or len(sha256) != 64:
            raise ValueError("Missing SHA256 checksum in EMNIST mirror metadata")
        destination = target / Path(entry["path"]).name
        url = "https://huggingface.co/datasets/{}/resolve/{}/{}?download=true".format(repository, revision, entry["path"])
        _download(url, destination, sha256)
        expanded = destination.with_suffix("")
        with gzip.open(destination, "rb") as source, expanded.open("wb") as output:
            shutil.copyfileobj(source, output)
        return {"url": url, "sha256": sha256, "file": str(destination), "expanded": str(expanded)}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        files = list(executor.map(retrieve, entries))
    return {"source": "https://huggingface.co/datasets/" + repository,
            "upstream": "https://www.nist.gov/itl/products-and-services/emnist-dataset",
            "revision": revision, "files": files,
            "note": "Third-party mirror of raw EMNIST Digits; official train/test IDX layout, loaded by torchvision"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--only", choices=("hasy", "emnist", "both"), default="both")
    args = parser.parse_args(argv)
    args.data_dir.mkdir(parents=True, exist_ok=True)
    provenance = {}
    provenance_path = args.data_dir / "download_provenance.json"
    if provenance_path.exists():
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    jobs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        if args.only in ("hasy", "both"):
            jobs.append(("hasy", executor.submit(_prepare_hasy, args.data_dir)))
        if args.only in ("emnist", "both"):
            jobs.append(("emnist", executor.submit(_prepare_emnist, args.data_dir)))
        for key, future in jobs:
            provenance[key] = future.result()
            provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print("Data provenance: {}".format(provenance_path), flush=True)


if __name__ == "__main__":
    main()
