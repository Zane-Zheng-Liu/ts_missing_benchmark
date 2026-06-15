"""Download PhysioNet/CinC Challenge 2019 training data (open access).

The 2019 challenge does not publish an archive; data is only served as
~40,336 individual ``.psv`` files inside two subdirectories. This script:

1. Fetches the HTML directory listing for ``training_setA`` and
   ``training_setB``.
2. Parses out the .psv filenames.
3. Downloads them in parallel via a thread pool.
4. Skips already-downloaded files (idempotent / resumable).

Source:  https://physionet.org/content/challenge-2019/1.0.0/
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import re
import sys
import threading
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_URL = "https://physionet.org/files/challenge-2019/1.0.0/training"
SETS = ("training_setA", "training_setB")
USER_AGENT = "ts-missing-benchmark-downloader/1.0"
PSV_PATTERN = re.compile(r'href="(p\d+\.psv)"')

_thread_local = threading.local()


def _make_session(pool_size: int) -> requests.Session:
    sess = requests.Session()
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "HEAD"),
    )
    adapter = HTTPAdapter(
        pool_connections=pool_size,
        pool_maxsize=pool_size,
        max_retries=retry,
    )
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    sess.headers["User-Agent"] = USER_AGENT
    return sess


def _get_session(pool_size: int) -> requests.Session:
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = _make_session(pool_size)
        _thread_local.session = sess
    return sess


def _http_get(url: str, timeout: int = 180, pool_size: int = 16) -> bytes:
    sess = _get_session(pool_size)
    resp = sess.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.content


def list_psv_files(set_name: str, pool_size: int) -> list[str]:
    url = f"{BASE_URL}/{set_name}/"
    print(f"[{set_name}] fetching directory listing...", flush=True)
    t0 = time.perf_counter()
    html = _http_get(url, timeout=300, pool_size=pool_size).decode("utf-8", errors="replace")
    elapsed = time.perf_counter() - t0
    names = sorted(set(PSV_PATTERN.findall(html)))
    print(f"[{set_name}] found {len(names):,} files in {elapsed:.1f}s", flush=True)
    return names


def _download_one(url: str, dest: Path, pool_size: int) -> tuple[bool, str | None]:
    if dest.exists() and dest.stat().st_size > 0:
        return True, None
    try:
        data = _http_get(url, timeout=60, pool_size=pool_size)
        dest.write_bytes(data)
        return True, None
    except Exception as exc:
        return False, str(exc)


def download_set(set_name: str, target_dir: Path, max_workers: int) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    filenames = list_psv_files(set_name, pool_size=max_workers)
    total = len(filenames)

    pending = [
        (f"{BASE_URL}/{set_name}/{name}", target_dir / name) for name in filenames
    ]

    done = 0
    newly_downloaded = 0
    failed: list[tuple[str, str]] = []
    skipped_existing = sum(1 for _, dest in pending if dest.exists() and dest.stat().st_size > 0)
    t0 = time.perf_counter()
    last_report = t0

    with cf.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_download_one, url, dest, max_workers): dest
            for url, dest in pending
        }
        for fut in cf.as_completed(futures):
            dest = futures[fut]
            ok, err = fut.result()
            done += 1
            if ok:
                newly_downloaded += 1
            else:
                failed.append((dest.name, err or "unknown"))
            now = time.perf_counter()
            if now - last_report >= 5.0 or done == total:
                rate = done / max(now - t0, 1e-6)
                eta = (total - done) / max(rate, 1e-6)
                print(
                    f"[{set_name}] {done:,}/{total:,} done "
                    f"({rate:.1f} files/s, eta {eta:.0f}s, failed={len(failed)})",
                    flush=True,
                )
                last_report = now

    if failed:
        print(f"[{set_name}] {len(failed)} files failed in parallel pass (showing up to 5):")
        for name, err in failed[:5]:
            print(f"  {name}: {err}")
        print(f"[{set_name}] retrying {len(failed)} failed files sequentially...")
        still_failed: list[tuple[str, str]] = []
        for name, _ in failed:
            ok, err = _download_one(
                f"{BASE_URL}/{set_name}/{name}", target_dir / name, pool_size=4
            )
            if not ok:
                still_failed.append((name, err or "unknown"))
        if still_failed:
            print(
                f"[{set_name}] STILL FAILED: {len(still_failed)} files",
                file=sys.stderr,
            )
            for name, err in still_failed[:10]:
                print(f"  {name}: {err}", file=sys.stderr)
            raise SystemExit(2)
        print(f"[{set_name}] all retries succeeded")

    elapsed = time.perf_counter() - t0
    on_disk = sum((target_dir / name).stat().st_size for name in filenames)
    print(
        f"[{set_name}] complete: {total:,} files, "
        f"{on_disk / 1e6:.1f} MB on disk, elapsed {elapsed/60:.1f} min "
        f"(pre-existing: {skipped_existing:,}, processed: {newly_downloaded:,})"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("dataset/PhysioNet/2019"),
        help="Destination root directory.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=32,
        help="Number of concurrent HTTP connections.",
    )
    parser.add_argument(
        "--sets",
        nargs="+",
        default=list(SETS),
        choices=list(SETS),
    )
    args = parser.parse_args()

    args.root.mkdir(parents=True, exist_ok=True)
    for set_name in args.sets:
        download_set(set_name, args.root / set_name, args.max_workers)

    print("\nAll requested sets downloaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
