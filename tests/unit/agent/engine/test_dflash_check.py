"""The GPU check's own arithmetic, so a pass on the GPU means something."""

import json
import runpy
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from trishool_miner.agent.engine import dflash_capture as df

CHECK = runpy.run_path(
    str(Path(__file__).resolve().parents[4] / "image" / "check_dflash_capture.py")
)


def test_bf16_is_read_as_floats():
    assert CHECK["floats"](struct.pack("<3H", 0x3F80, 0xC000, 0x0000)) == (1.0, -2.0, 0.0)


def test_one_swapped_layer_is_enough_to_tell_two_requests_apart():
    mine, other = (1.0, 0.0, 1.0, 0.0), (1.0, 0.0, 0.0, 1.0)
    assert CHECK["scores"](mine, [mine, other], 2) == [1.0, 0.0]


class Held:
    """A buffer with one prompt's own vector, two layers of two BF16 values."""

    def copy(self, layers, row):
        self.data = struct.pack("<4H", *layers)

    def complete(self):
        return True

    def take_bytes(self):
        return self.data

    def clear(self):
        self.data = b""


def engine(pool, fault):
    """A stand-in engine that captures each marked prompt; `fault` breaks one rule."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = body["messages"][0]["content"]
            kind = int(prompt.split()[1][0]) if prompt.startswith("Task") else 0
            if fault == "swap" and prompt.startswith("Task"):
                kind = self.server.asked % 4
                self.server.asked += 1
            # Two bits of the kind, one per layer: no two kinds agree on both layers.
            words = [w for bit in (kind & 1, kind >> 1) for w in ((0x3F80, 0), (0, 0x3F80))[bit]]
            marked = body["cache_salt"].startswith("df5:")
            if marked:
                pool.put(body["cache_salt"][4:], 7, words, 0)
            answer = {"usage": {"prompt_tokens": 7}, "content": "x"}
            if fault == "leak" and not marked:
                answer["activation_capture"] = {}
            data = json.dumps(answer, separators=(",", ":")).encode() + b"\n"
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.asked = 0
    return server


@pytest.mark.parametrize("fault", [None, "leak", "swap"])
def test_the_whole_check_passes_a_good_engine_and_fails_a_bad_one(monkeypatch, capsys, fault):
    pool = df.Pool([Held() for _ in range(df.CAPACITY)])
    servers = [engine(pool, fault), df.server(pool, ("127.0.0.1", 0))]
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    urls = [f"http://127.0.0.1:{server.server_address[1]}" for server in servers]
    argv = ["check", "--model", "m", "--layers", "2", "--width", "2", "--rounds", "2"]
    monkeypatch.setattr("sys.argv", [*argv, "--engine", urls[0], "--reader", urls[1]])
    try:
        with pytest.raises(SystemExit) as ended:
            CHECK["main"]()
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
    assert (ended.value.code == 0) is (fault is None), ended.value.code
    if fault is None:
        assert "8 of 8 buffers given back" in capsys.readouterr().out
