"""Fetch only the parts of the AI4Mars zip we need, without downloading all 16 GB.

AI4Mars (Swan, Ono, Atha et al., NASA JPL), CC-BY-4.0: https://doi.org/10.5281/zenodo.15995036
A zip keeps a table of contents at its end, so we read that, then ask the server for just the
bytes of each file we want (HTTP range requests).

    python3 scripts/ai4mars_fetch.py --list            # what is inside, folder by folder
    python3 scripts/ai4mars_fetch.py PATTERN [...]     # download files whose path contains a pattern
"""
import argparse
import io
import sys
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://zenodo.org/api/records/15995036/files/ai4mars-dataset-merged-0.6.zip/content"
OUT = Path(__file__).resolve().parent.parent / "data" / "ai4mars"


def get(start, end, tries=8):
    """Bytes start..end (inclusive), retrying on a flaky connection."""
    for attempt in range(tries):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status != 206:
                    raise IOError(f"server sent {r.status}, not a part")
                return r.read()
        except Exception as e:                       # noqa: BLE001 - any network error: wait, retry
            if attempt == tries - 1:
                raise
            wait = 2 * (attempt + 1)
            if getattr(e, "code", None) == 429:      # Zenodo says "too many requests": back off properly
                wait = max(60, int(e.headers.get("Retry-After") or 0))
            print(f"  retry {attempt + 1} in {wait} s ({e})", file=sys.stderr, flush=True)
            time.sleep(wait)


class Remote(io.RawIOBase):
    """A read-only, seekable file whose bytes come from the server on demand."""

    def __init__(self, size):
        self.size, self.pos = size, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        data = get(self.pos, self.pos + n - 1)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def open_zip():
    for attempt in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(URL, method="HEAD"), timeout=60) as r:
                size = int(r.headers["Content-Length"])
            break
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 7:
                raise
            print("  server busy, waiting 60 s", file=sys.stderr, flush=True)
            time.sleep(60)
    return zipfile.ZipFile(io.BufferedReader(Remote(size), buffer_size=1 << 20))


def unpack(info, raw):
    """Pull one member out of raw bytes that start at its local header, check it, save it."""
    name_len, extra_len = int.from_bytes(raw[26:28], "little"), int.from_bytes(raw[28:30], "little")
    body = raw[30 + name_len + extra_len:][:info.compress_size]
    data = body if info.compress_type == zipfile.ZIP_STORED else zlib.decompress(body, -15)
    if len(data) != info.file_size or zipfile.crc32(data) != info.CRC:
        raise IOError(f"{info.filename}: damaged download")
    target = OUT / info.filename
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(target)
    return len(data)


def blocks(infos, most=32 << 20):
    """Group members that sit next to each other in the zip, so one request fetches many."""
    group, start, end = [], None, None
    for i in sorted(infos, key=lambda i: i.header_offset):
        stop = i.header_offset + 30 + len(i.filename.encode()) + 1024 + i.compress_size
        if group and (i.header_offset - end > (1 << 20) or stop - start > most):
            yield group
            group = []
        if not group:
            start = i.header_offset
        group.append(i)
        end = stop
    if group:
        yield group


def fetch(group):
    first = group[0].header_offset
    last = max(i.header_offset + 30 + len(i.filename.encode()) + 1024 + i.compress_size for i in group)
    raw = get(first, last)
    return sum(unpack(i, raw[i.header_offset - first:]) for i in group), len(group)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("patterns", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    z = open_zip()
    infos = [i for i in z.infolist() if not i.is_dir()]
    if a.list:
        count, size = Counter(), Counter()
        for i in infos:
            folder = "/".join(i.filename.split("/")[:-1])
            count[folder] += 1
            size[folder] += i.file_size
        for folder in sorted(count):
            print(f"{count[folder]:7d} files {size[folder] / 1e9:7.2f} GB  {folder}")
        return
    want = [i for i in infos if any(p in i.filename for p in a.patterns)]
    have = lambda i: (OUT / i.filename).exists() and (OUT / i.filename).stat().st_size == i.file_size
    todo = [i for i in want if not have(i)]
    print(f"{len(want)} files ({len(want) - len(todo)} already here), "
          f"{sum(i.file_size for i in todo) / 1e9:.2f} GB to get -> {OUT}", flush=True)
    done = got = 0
    with ThreadPoolExecutor(a.workers) as pool:
        for n, k in pool.map(fetch, list(blocks(todo))):
            before, done, got = done, done + k, got + n
            if done // 1000 > before // 1000 or done == len(todo):
                print(f"  {done}/{len(todo)} files, {got / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
