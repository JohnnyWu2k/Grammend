"""Fetch only the selected PG-19 training books and the external PUD diagnostic."""

import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

folder = Path("../.corpus/books")


def fetch(row):
    url, dest, digest = row
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == digest:
        return
    temp = dest.with_suffix(".part")
    subprocess.run(
        ["curl", "--max-time", "90", "--retry", "3", "-fsSL", url, "-o", str(temp)],
        check=True,
    )
    if hashlib.sha256(temp.read_bytes()).hexdigest() != digest:
        raise ValueError(url)
    temp.replace(dest)


if __name__ == "__main__":
    folder.mkdir(parents=True, exist_ok=True)
    requests = [
        (
            "https://storage.googleapis.com/deepmind-gutenberg/train/"
            + r["id"]
            + ".txt",
            folder / (r["id"] + ".txt"),
            r["sha256"],
        )
        for r in json.loads(Path("fiction/books.json").read_text())
    ]
    requests.append(
        (
            "https://raw.githubusercontent.com/UniversalDependencies/UD_English-PUD/r2.16/en_pud-ud-test.conllu",
            folder / "pud.conllu",
            "8c23ea47522ca67cca7d1783e536aaa11e01a4b28465b9c40b7d222bf64863d2",
        )
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, requests))
