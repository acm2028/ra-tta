import http.server
import multiprocessing as mp
import re
import sys
import threading
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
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
    state = {"drop": 0, "ranges": True, "delay": 0, "garble": 0}

    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def handle_one_request(self):
            try:
                super().handle_one_request()
            except OSError:
                self.close_connection = True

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
            time.sleep(state["delay"])
            a, b = map(int, re.match(r"bytes=(\d+)-(\d+)", self.headers["Range"]).groups())
            d = p[a:b + 1]
            if state["garble"] and len(d) > 5000:                 # right length, wrong bytes
                state["garble"] -= 1
                d = bytes(len(d))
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
        z.extract(n, tmp_path / "x.mat", attempts=1)
    assert not list(tmp_path.glob("x.mat*"))


def test_server_without_ranges_is_refused(split_zip):
    urls, _, state, _ = split_zip
    state["ranges"] = False
    with pytest.raises(IOError, match="206"):
        SplitHTTP(urls[:1])


def test_wrong_bytes_are_fetched_again(split_zip, tmp_path):
    urls, files, state, _ = split_zip
    z = RemoteZip(urls)
    n = list(files)[3]
    state["garble"] = 1
    assert z.extract(n, tmp_path / "x.mat").read_bytes() == files[n]


_Z = None


def _init(z):
    global _Z
    _Z = z


def _job(a):
    return _Z.extract(a[0], Path(a[1])).read_bytes() == a[2]


def _session(_):
    return id(_Z.f.s)


def test_forked_worker_opens_its_own_connection(split_zip):
    """Forked workers used to inherit the parent's open connection and read each
    other's replies ('no local header at the expected offset')."""
    z = RemoteZip(split_zip[0])
    parent = id(z.f.s)
    with ProcessPoolExecutor(2, mp_context=mp.get_context("fork"), initializer=_init, initargs=(z,)) as ex:
        assert parent not in set(ex.map(_session, range(4)))
    assert id(z.f.s) == parent


@pytest.mark.parametrize("method", ["fork", "spawn"])
def test_parallel_extraction_with_a_slow_server(split_zip, tmp_path, method):
    urls, files, state, _ = split_zip
    state["delay"] = 0.1
    jobs = [(n, str(tmp_path / f"{k}.mat"), files[n]) for k, n in enumerate(list(files) * 4)]
    with ProcessPoolExecutor(8, mp_context=mp.get_context(method), initializer=_init, initargs=(RemoteZip(urls),)) as ex:
        assert all(ex.map(_job, jobs))
