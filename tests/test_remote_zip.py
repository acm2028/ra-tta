import http.server
import re
import sys
import threading
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ratta.io.remote_zip import RemoteZip, SplitHTTP  # noqa: E402


@pytest.fixture
def split_zip(tmp_path):
    rng = np.random.default_rng(0)
    files = {f"PulseDB_MIMIC/p{i:06d}.mat": (rng.integers(0, 40, 200_000 + 50_000 * i, dtype=np.uint8)).tobytes()
             for i in range(6)}
    with zipfile.ZipFile(tmp_path / "a.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for k, (n, b) in enumerate(files.items()):
            z.writestr(zipfile.ZipInfo(n), b, zipfile.ZIP_STORED if k == 2 else zipfile.ZIP_DEFLATED)
    blob = (tmp_path / "a.zip").read_bytes()
    cut = len(blob) // 5 + 1
    parts = [blob[i:i + cut] for i in range(0, len(blob), cut)]
    state = {"drop": 0, "ranges": True}

    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.startswith("/r/"):                       # share links redirect, as on Box
                self.send_response(302)
                self.send_header("Location", "/f/" + self.path[3:])
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            p = parts[int(self.path[3:])]
            if not state["ranges"]:
                self.send_response(200); self.send_header("Content-Length", str(len(p))); self.end_headers()
                return
            a, b = map(int, re.match(r"bytes=(\d+)-(\d+)", self.headers["Range"]).groups())
            d = p[a:b + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(p)}")
            self.send_header("Content-Length", str(len(d)))
            self.end_headers()
            if state["drop"] and len(d) > 5000:                   # connection lost half way
                state["drop"] -= 1
                self.wfile.write(d[:len(d) // 2]); self.wfile.flush()
                self.close_connection = True
                self.connection.shutdown(2)
                return
            self.wfile.write(d)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield [f"http://127.0.0.1:{srv.server_port}/r/{i}" for i in range(len(parts))], files, state, len(blob)
    srv.shutdown()


def test_extract_members_across_parts(split_zip, tmp_path):
    urls, files, state, total = split_zip
    z = RemoteZip(urls)
    assert z.f.size == total and set(z.members) == set(files)
    state["drop"] = 2                                             # two dropped connections are resumed
    for n, b in files.items():
        assert z.extract(n, tmp_path / "x.mat").read_bytes() == b


def test_corruption_is_detected(split_zip, tmp_path):
    urls, files, _, _ = split_zip
    z = RemoteZip(urls)
    n = next(iter(files))
    z.members[n].CRC ^= 1
    with pytest.raises(IOError):
        z.extract(n, tmp_path / "x.mat")
    assert not list(tmp_path.glob("x.mat*"))


def test_server_without_ranges_is_refused(split_zip):
    urls, _, state, _ = split_zip
    state["ranges"] = False
    with pytest.raises(IOError, match="206"):
        SplitHTTP(urls[:1])
