"""Flush on a graceful stop: the engine's FLUSH answer, POST /strata/flush and /strata/shutdown, and the server's own unload
write the conversations to the persistent SSD tier before the engine goes (--conversation-spill-persist).

    python -m unittest serve.test_flush_on_stop -v
"""
from __future__ import annotations

import io
import json
import queue
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COUNTS = {"written": 2, "bytes": 3 << 30, "ms": 2140.5, "on_ssd": 1, "not_worth": 1, "failed": 0, "persistent": True}


class EngineAnswer(unittest.TestCase):
    def _engine(self, lines):
        eng = object.__new__(StrataEngine)
        eng.lines = queue.Queue()
        for line in lines:
            eng.lines.put(line)
        eng.proc = type("P", (), {"stdin": io.StringIO(), "poll": lambda self: None})()
        eng.alive = lambda: True
        eng.batch = 0
        return eng

    def test_counts_after_interleaved_log_lines(self):
        eng = self._engine(["INFO conversation_cache_mib=8192\n", f"FLUSHED 2 {3 << 30} 2140.5 1 1 0 1\n"])
        self.assertEqual(eng._flush(5.0), COUNTS)
        self.assertEqual(eng.proc.stdin.getvalue(), "FLUSH\n")

    def test_no_persistent_tier(self):
        out = self._engine(["FLUSHED 0 0 0.0 0 0 0 0\n"])._flush(5.0)
        self.assertEqual((out["written"], out["persistent"]), (0, False))

    def test_refusal(self):
        with self.assertRaisesRegex(ValueError, "not now"):
            self._engine(["ERR not now\n"])._flush(5.0)


class FlushEngine(MockEngine):
    can_flush = True

    def __init__(self, tok, calls):
        super().__init__(tok, "ok")
        self.calls = calls

    def alive(self):
        return True

    def flush(self, timeout=None):
        self.calls.append("flush")
        return dict(COUNTS)

    def unload(self):
        self.calls.append("unload")


class Endpoints(unittest.TestCase):
    def setUp(self):
        self.calls = []
        tok = ByteTokenizer()
        self.svc = Service(FlushEngine(tok, self.calls), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.on_stop_request = lambda: self.calls.append("stop")
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path):
        req = urllib.request.Request(self.base + path, data=b"{}", headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_flush_keeps_the_server_up(self):
        code, body = self.post("/strata/flush")
        self.assertEqual((code, body["status"], body["written"], body["bytes"]), (200, "flushed", 2, 3 << 30))
        self.assertEqual(self.calls, ["flush"])
        self.assertFalse(self.svc.stop_flushed)

    def test_shutdown_flushes_then_stops_once(self):
        code, body = self.post("/strata/shutdown")
        self.assertEqual((code, body["status"], body["stopping"]), (200, "flushed", True))
        self.assertEqual(self.calls, ["flush", "stop"])
        self.assertTrue(self.svc.stop_flushed)       # the clean stop it starts does not flush again
        self.assertTrue(self.svc.draining)           # and takes no new request meanwhile

    def test_engine_without_flush(self):
        self.svc.engine.can_flush = False
        code, body = self.post("/strata/flush")
        self.assertEqual((code, body["status"]), (200, "unsupported"))
        self.assertEqual(self.calls, [])

    def test_own_unload_flushes_first(self):
        self.assertEqual(self.svc.unload(), "unloaded")
        self.assertEqual(self.calls, ["flush", "unload"])

    def test_busy_engine_is_not_flushed(self):
        self.svc.fifo.acquire()                      # a request holds the engine past the wait
        try:
            self.svc.flush_wait_s = 0.2
            code, _ = self.post("/strata/flush")
        finally:
            self.svc.fifo.release()
        self.assertEqual(code, 409)
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
