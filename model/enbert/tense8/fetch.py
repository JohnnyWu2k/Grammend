"""Retrieve pinned WikiText shards."""

import hashlib
import json
import subprocess

from .grammar import cache, folder

url = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/"


def fetch():
    cache.mkdir(parents=True, exist_ok=True)
    for part, checksum in json.loads((folder / "wiki.json").read_text()).items():
        path = cache / (part + ".parquet")
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == checksum:
            continue
        slug = (
            "train-0000" + part + "-of-00002"
            if part.isdigit()
            else part + "-00000-of-00001"
        )
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                url + slug + ".parquet?download=true",
                "-o",
                str(path),
            ],
            check=True,
        )
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(part)


if __name__ == "__main__":
    fetch()
