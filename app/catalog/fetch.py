"""Download the cataloged binders that DATA_DIR is missing, and check every file's sha256.

    python -m app.catalog.fetch

Files already in DATA_DIR are checked but never replaced. A download is kept only if its sha256
matches the catalog. Exits 1 if a download fails or a file is different, after trying them all.
Binders whose PDF is no longer public are listed, to be copied in by hand, but do not fail the run.
"""

import argparse
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from app.catalog.models import BinderEntry
from app.catalog.store import file_sha256, load_catalog
from app.rag.config import get_settings

REQUEST_INTERVAL_SECONDS = 1.0
DRIVE_FILE = re.compile(r"https://drive\.google\.com/file/d/([\w-]+)")
GOOGLE_DOC = re.compile(r"https://docs\.google\.com/(document|presentation)/d/([\w-]+)")


def download_url(pdf_url: str) -> str:
    """Turn a Google share link into its direct PDF download. Other URLs pass through."""
    if match := DRIVE_FILE.match(pdf_url):
        file_id = match.group(1)
        return (
            f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
        )
    if match := GOOGLE_DOC.match(pdf_url):
        return f"https://docs.google.com/{match.group(1)}/d/{match.group(2)}/export?format=pdf"
    return pdf_url


def fetch_binder(client: httpx.Client, entry: BinderEntry, target: Path) -> None:
    """Download one binder to `target`, or raise and leave nothing there."""
    partial = target.with_suffix(".part")
    try:
        with client.stream("GET", download_url(str(entry.pdf_url))) as response:
            response.raise_for_status()
            with partial.open("wb") as output:
                for chunk in response.iter_bytes(1024 * 1024):
                    output.write(chunk)
        if file_sha256(partial) != entry.sha256:
            raise ValueError("published file no longer matches the catalog sha256")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def fetch_missing(catalog: dict[str, BinderEntry], data_dir: Path) -> dict[str, str]:
    """Fill `data_dir` and return a reason for each binder that failed to download or differs."""
    data_dir.mkdir(parents=True, exist_ok=True)
    problems: dict[str, str] = {}
    refused_hosts: set[str] = set()
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        for source_id, entry in catalog.items():
            target = data_dir / f"{source_id}.pdf"
            if target.exists():
                if file_sha256(target) != entry.sha256:
                    problems[source_id] = "local file does not match the catalog sha256"
                continue
            if entry.pdf_url is None:
                print(f"{source_id}: no public PDF URL; copy it in by hand", file=sys.stderr)
                continue
            host = urlsplit(str(entry.pdf_url)).netloc
            if host in refused_hosts:
                problems[source_id] = f"skipped because {host} refused an earlier request"
                continue
            print(f"downloading {source_id}", file=sys.stderr)
            try:
                fetch_binder(client, entry, target)
            except (httpx.HTTPError, ValueError) as exc:
                problems[source_id] = str(exc)
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
                    refused_hosts.add(host)
            time.sleep(REQUEST_INTERVAL_SECONDS)
    return problems


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Download and verify the cataloged binders.")
    parser.add_argument("--data-dir", type=Path, default=settings.data_dir)
    parser.add_argument("--catalog", type=Path, default=settings.catalog_path)
    args = parser.parse_args(argv)
    catalog = load_catalog(args.catalog)
    problems = fetch_missing(catalog, args.data_dir)
    for source_id, reason in problems.items():
        print(f"{source_id}: {reason}", file=sys.stderr)
    print(f"{len(catalog)} cataloged, {len(problems)} failed", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
