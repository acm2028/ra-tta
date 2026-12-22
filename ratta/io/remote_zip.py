"""Read single files out of a large zip that is stored on the web as byte-split
parts (name.zip.001, .002, ...), without downloading the rest.

PulseDB publishes its MIMIC part this way. The parts are plain slices of one zip
file, so the table of contents (at the end) and any member can be fetched with HTTP
range requests. Every member is checked against the CRC stored in the zip.
"""
from __future__ import annotations

import io
import os
import struct
import time
import zipfile
import zlib
from pathlib import Path

import requests


class SplitHTTP(io.RawIOBase):
    """Read-only, seekable view of the parts joined together."""

    def __init__(self, urls: list[str], retries: int = 8, timeout: float = 60):
        self.urls, self.retries, self.timeout = list(urls), retries, timeout
        self._s, self._pid = None, None
        self.sizes = [self._size(u) for u in self.urls]
        self.starts = [sum(self.sizes[:i]) for i in range(len(self.sizes))]
        self.size = sum(self.sizes)
        self.pos = 0
        self.bytes_read = 0

    @property
    def s(self) -> requests.Session:
        """One connection pool per process. A forked worker inherits its parent's open
        connections; if several workers use the same one, they read each other's replies."""
        if self._s is None or self._pid != os.getpid():
            self.reset()
        return self._s

    def reset(self):
        self._s, self._pid = requests.Session(), os.getpid()

    def _get(self, url, a, b):
        """Response streaming bytes a..b inclusive of one part."""
        err = None
        for k in range(self.retries):
            try:
                r = self.s.get(url, headers={"Range": f"bytes={a}-{b}", "Accept-Encoding": "identity"},
                               stream=True, timeout=self.timeout)
                got = r.headers.get("Content-Range", "")
                if r.status_code == 206 and got.startswith(f"bytes {a}-{b}/"):
                    return r
                err = (f"HTTP {r.status_code} (a range request must return 206)" if r.status_code != 206
                       else f"asked for bytes {a}-{b}, got '{got}'")
                wait = r.headers.get("Retry-After", "")
                r.close()
                if wait.isdigit():
                    time.sleep(min(120, int(wait)))
                if r.status_code in (200, 401, 403, 404):
                    break                                        # retrying will not help
            except requests.RequestException as e:
                err = repr(e)
            self.reset()
            time.sleep(min(60, 2 ** k))
        raise IOError(f"cannot read bytes {a}-{b} of {url}: {err}")

    def _size(self, url):
        r = self._get(url, 0, 0)
        total = r.headers["Content-Range"].split("/")[-1]
        r.close()
        return int(total)

    def stream(self, start: int, length: int, chunk: int = 1 << 20):
        """Yield `length` bytes from absolute offset `start`, resuming after a dropped connection."""
        end, fails = start + length, 0
        while start < end:
            i = max(k for k, s in enumerate(self.starts) if s <= start)
            a = start - self.starts[i]
            b = min(self.sizes[i], end - self.starts[i]) - 1
            got = 0
            try:
                with self._get(self.urls[i], a, b) as r:
                    for c in r.iter_content(chunk):
                        got += len(c)
                        self.bytes_read += len(c)
                        yield c
            except requests.RequestException:
                pass
            start += got
            fails = 0 if got else fails + 1
            if fails > self.retries:
                raise IOError(f"no data at offset {start}")

    def __getstate__(self):                                      # each worker process opens its own connection
        return {**self.__dict__, "_s": None, "_pid": None}

    # file-like interface, used by zipfile to read the table of contents
    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, off, whence=0):
        self.pos = {0: 0, 1: self.pos, 2: self.size}[whence] + off
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        d = b"".join(self.stream(self.pos, n))
        buf[:n] = d
        self.pos += n
        return n


class RemoteZip:
    def __init__(self, urls: list[str]):
        self.f = SplitHTTP(urls)
        with zipfile.ZipFile(io.BufferedReader(self.f, 1 << 20)) as z:
            self.members = {i.filename: i for i in z.infolist() if not i.is_dir()}

    def extract(self, name: str, dest: Path, attempts: int = 4) -> Path:
        """Stream one member to `dest`. Retried on a fresh connection; raises if the
        size or CRC still does not match."""
        for k in range(attempts):
            try:
                return self._extract(name, dest)
            except (IOError, zlib.error) as e:
                if k == attempts - 1:
                    raise IOError(f"{name}: failed {attempts} times, last: {e}") from e
                self.f.reset()
                time.sleep(5 * k)

    def _extract(self, name: str, dest: Path) -> Path:
        m = self.members[name]
        head = b"".join(self.f.stream(m.header_offset, 30))
        if head[:4] != b"PK\x03\x04":
            raise IOError(f"{name}: no local header at the expected offset")
        n, e = struct.unpack("<HH", head[26:30])
        if m.compress_type == zipfile.ZIP_DEFLATED:
            d = zlib.decompressobj(-15)
        elif m.compress_type == zipfile.ZIP_STORED:
            d = None
        else:
            raise NotImplementedError(f"{name}: zip compression method {m.compress_type}")
        crc = size = 0
        dest = Path(dest)
        tmp = dest.with_name(dest.name + ".part")
        with open(tmp, "wb") as out:
            for c in self.f.stream(m.header_offset + 30 + n + e, m.compress_size):
                c = d.decompress(c) if d else c
                crc, size = zlib.crc32(c, crc), size + len(c)
                out.write(c)
            if d:
                c = d.flush()
                crc, size = zlib.crc32(c, crc), size + len(c)
                out.write(c)
        if size != m.file_size or crc != m.CRC:
            tmp.unlink()
            raise IOError(f"{name}: size or CRC mismatch")
        tmp.replace(dest)
        return dest
