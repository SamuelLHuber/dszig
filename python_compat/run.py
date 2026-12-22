"""Linux supervisor. Only the worker reads requests and writes protocol frames."""
import ctypes
import os
from pathlib import Path
import signal
import resource
import shutil
import subprocess
import sys
import tempfile
import time

import psutil


def main():
    seconds, memory_mib, parent = map(int, sys.argv[1:4])
    warm_mode = len(sys.argv) > 4 and sys.argv[4] == "warm"
    if not 1 <= seconds <= 86400 or not 128 <= memory_mib <= 65536:
        raise ValueError("invalid worker limits")
    # Adopt grandchildren so shutdown waits for even nested Deno processes.
    if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError("cannot supervise interpreters")
    cancelled = False

    def cancel(*_):
        nonlocal cancelled
        cancelled = True

    signal.signal(signal.SIGTERM, cancel)
    if os.getppid() != parent:
        return 125
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    deadline = time.monotonic() + seconds
    root = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="dszig-") as tmp:
        # Deno writes analysis databases and bytecode to its cache.
        cache = shutil.copytree(root / "deno", Path(tmp) / "deno")
        # DSPy deletes a rejected snapshot before retrying from the zip.
        # Only the per-request copy may be discarded.
        shutil.copyfile(root / "guest.snap", Path(tmp) / "guest.snap")
        env = dict(HOME=tmp, DSPY_CACHEDIR=tmp, DENO_DIR=str(cache),
                   DENO_NO_UPDATE_CHECK="1", DENO_NO_PROMPT="1", OPENBLAS_NUM_THREADS="1")
        if cancelled or os.getppid() != parent:
            return 125
        warm = ["--warm"] if warm_mode else []
        child = subprocess.Popen([sys.executable, "-I", "-B", root / "worker.py"] + warm,
                                 cwd=tmp, env=env, start_new_session=True)
        try:
            owner = psutil.Process()
            while child.poll() is None:
                if cancelled or os.getppid() != parent:
                    return 125
                if time.monotonic() >= deadline:
                    return 124
                rss = 0
                for process in owner.children(recursive=True):
                    try:
                        rss += process.memory_info().rss
                    except psutil.NoSuchProcess:
                        continue
                if rss > memory_mib * 1024 * 1024:
                    return 123
                time.sleep(0.025)
            return child.returncode
        finally:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            while True:
                try:
                    os.wait()
                except ChildProcessError:
                    break


if __name__ == "__main__":
    sys.exit(main())
