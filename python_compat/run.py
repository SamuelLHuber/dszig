"""Process-tree supervisor (Linux and macOS). Only the worker reads requests and writes protocol frames."""
import ctypes
import os
from pathlib import Path
import resource
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import psutil

IS_LINUX = sys.platform == "linux"
IS_DARWIN = sys.platform == "darwin"

if IS_DARWIN:
    _LIBPROC = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    _PROC_PGRP_ONLY = 2
    _LIBPROC.proc_listpids.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int]
    _LIBPROC.proc_listpids.restype = ctypes.c_int


def _pgrp_pids(pgid):
    capacity = 1024
    while True:
        buf = (ctypes.c_int32 * capacity)()
        nbytes = _LIBPROC.proc_listpids(_PROC_PGRP_ONLY, pgid, buf, ctypes.sizeof(buf))
        if nbytes <= 0:
            return []
        count = nbytes // 4
        if count < capacity:
            return [pid for pid in buf[:count] if pid > 0]
        capacity *= 2


def _darwin_tree_processes(owner, pgid, tracked):
    pids = set(_pgrp_pids(pgid))
    for proc in owner.children(recursive=True):
        pids.add(proc.pid)
        tracked.setdefault(proc.pid, proc)
    for pid in pids:
        if pid not in tracked:
            try:
                tracked[pid] = psutil.Process(pid)
            except psutil.NoSuchProcess:
                continue
    live = []
    for pid in list(tracked):
        proc = tracked[pid]
        try:
            if proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE:
                live.append(proc)
            else:
                tracked.pop(pid, None)
        except psutil.NoSuchProcess:
            tracked.pop(pid, None)
    return live


def _watch_exit(kq, pid):
    try:
        kq.control([select.kevent(
            pid,
            filter=select.KQ_FILTER_PROC,
            flags=select.KQ_EV_ADD | select.KQ_EV_ENABLE,
            fflags=select.KQ_NOTE_EXIT,
        )], 0)
    except ProcessLookupError:
        return False
    return True


def main():
    seconds, memory_mib, parent = map(int, sys.argv[1:4])
    warm_mode = len(sys.argv) > 4 and sys.argv[4] == "warm"
    if not 1 <= seconds <= 86400 or not 128 <= memory_mib <= 65536:
        raise ValueError("invalid worker limits")
    if IS_LINUX:
        # Adopt grandchildren so shutdown waits for even nested Deno processes.
        if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
            raise OSError("cannot supervise interpreters")
    elif not IS_DARWIN:
        raise OSError(f"unsupported platform: {sys.platform}")
    cancelled = False

    def cancel(*_):
        nonlocal cancelled
        cancelled = True

    signal.signal(signal.SIGTERM, cancel)
    if os.getppid() != parent:
        return 125
    kq = select.kqueue() if IS_DARWIN else None
    try:
        if kq is not None and (not _watch_exit(kq, parent) or os.getppid() != parent):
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
            owner = psutil.Process()
            tracked = {}
            child = subprocess.Popen([sys.executable, "-I", "-B", root / "worker.py"] + warm,
                                     cwd=tmp, env=env, start_new_session=True)
            try:
                if kq is not None:
                    _watch_exit(kq, child.pid)
                while child.poll() is None:
                    if cancelled or os.getppid() != parent:
                        return 125
                    if time.monotonic() >= deadline:
                        return 124
                    rss = 0
                    processes = (owner.children(recursive=True) if IS_LINUX
                                 else _darwin_tree_processes(owner, child.pid, tracked))
                    for process in processes:
                        try:
                            rss += process.memory_info().rss
                        except psutil.NoSuchProcess:
                            continue
                    if rss > memory_mib * 1024 * 1024:
                        return 123
                    if kq is not None:
                        try:
                            kq.control(None, 4, 0.025)
                        except InterruptedError:
                            pass
                    else:
                        time.sleep(0.025)
                return child.returncode
            finally:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                if IS_DARWIN:
                    for proc in list(tracked.values()):
                        try:
                            proc.kill()
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            pass
                child.wait()
                if IS_LINUX:
                    while True:
                        try:
                            os.wait()
                        except ChildProcessError:
                            break
                else:
                    reap_deadline = time.monotonic() + 5.0
                    while time.monotonic() < reap_deadline:
                        remaining_pgrp = _pgrp_pids(child.pid)
                        if remaining_pgrp:
                            try:
                                os.killpg(child.pid, signal.SIGKILL)
                            except (ProcessLookupError, PermissionError):
                                pass
                        live = _darwin_tree_processes(owner, child.pid, tracked)
                        for proc in live:
                            try:
                                proc.kill()
                            except (psutil.NoSuchProcess, psutil.AccessDenied):
                                pass
                        if not remaining_pgrp and not live:
                            break
                        time.sleep(0.01)
    finally:
        if kq is not None:
            kq.close()


if __name__ == "__main__":
    sys.exit(main())
