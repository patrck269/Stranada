"""A supervisor's graceful stop for a Strata server whose engine keeps its conversations on the SSD
(--conversation-spill-persist): POST /strata/shutdown (the server lets running requests finish, writes the conversations to
the SSD tier, answers, and stops as on Ctrl+C), then wait for the process to end, and end it (with its engine) the hard way
only when it does not.

llama-swap on Windows ends a model with `taskkill /f /t /pid ${PID}` (TerminateProcess: no handler runs, nothing is
flushed). Give the model this as its cmdStop instead, and an unloadTimeout above --timeout + --exit-wait:

    cmdStop: |
      <python> <Strata>\\terminal\\serve\\stop_flush.py
      --port ${PORT}
      --pid ${PID}

The server's API key, when it has one, is read from STRATA_API_KEY (llama-swap runs cmdStop with the model's environment).
Exit code 0 when the process ended, 1 when it was still running after the hard stop.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request


def say(msg: str) -> None:
    if sys.stdout is not None:                     # (pythonw without a pipe has none)
        print(f"[stop_flush] {msg}", flush=True)


def shutdown(port: int, timeout: float) -> str:
    """POST /strata/shutdown; the server's answer as one line, or why there was none."""
    req = urllib.request.Request(f"http://127.0.0.1:{port}/strata/shutdown", data=b"{}", method="POST",
                                 headers={"Content-Type": "application/json"})
    key = os.environ.get("STRATA_API_KEY", "").strip()
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return f"{r.status} {r.read().decode('utf-8', 'replace')}"
    except urllib.error.HTTPError as e:
        return f"{e.code} {e.read().decode('utf-8', 'replace')}"
    except (OSError, ValueError) as e:             # refused (not listening yet, or gone), timed out
        return f"no answer: {e}"


if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _k32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    _k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _SYNCHRONIZE, _WAIT_TIMEOUT = 0x00100000, 0x00000102

    def wait_exit(pid: int, timeout: float) -> bool:
        """True when process `pid` has ended (or never existed) within `timeout` seconds."""
        h = _k32.OpenProcess(_SYNCHRONIZE, False, pid)
        if not h:
            return True
        try:
            return _k32.WaitForSingleObject(h, int(max(0.0, timeout) * 1000)) != _WAIT_TIMEOUT
        finally:
            _k32.CloseHandle(h)

    def hard_stop(pid: int) -> None:
        subprocess.run(["taskkill", "/f", "/t", "/pid", str(pid)], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
else:
    import signal

    def wait_exit(pid: int, timeout: float) -> bool:
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            except PermissionError:
                pass
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.2)

    def hard_stop(pid: int) -> None:
        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except OSError:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, required=True, help="the server's port (llama-swap: ${PORT})")
    ap.add_argument("--pid", type=int, required=True, help="the server's process id (llama-swap: ${PID})")
    ap.add_argument("--timeout", type=float, default=170.0,
                    help="seconds to wait for the server's answer (running requests, then the flush); default 170")
    ap.add_argument("--exit-wait", type=float, default=30.0,
                    help="seconds the server then has to end before it is ended the hard way; default 30")
    a = ap.parse_args(argv)
    t0 = time.monotonic()
    answer = shutdown(a.port, a.timeout)
    say(f"POST /strata/shutdown -> {answer[:400]} ({time.monotonic() - t0:.1f} s)")
    try:
        ok = json.loads(answer.split(" ", 1)[1]).get("stopping") is True
    except (IndexError, ValueError, AttributeError):
        ok = False
    if wait_exit(a.pid, a.exit_wait if ok else 0.0):
        say(f"the server ended after {time.monotonic() - t0:.1f} s")
        return 0
    say(f"the server is still running after {time.monotonic() - t0:.1f} s: ending it and its engine")
    hard_stop(a.pid)
    return 0 if wait_exit(a.pid, 10.0) else 1


if __name__ == "__main__":
    sys.exit(main())
