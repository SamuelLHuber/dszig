"""Exercise the real Zig pipe reader and Linux supervisor, including peer failure."""
import json
from pathlib import Path
import select
import shutil
import subprocess
import tempfile
import time

import psutil

from check import BUNDLE, DRIVER

LIMIT = 16 * 1024 * 1024


def frames():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "bin").symlink_to(BUNDLE / "bin")

        def exchange(request, response, error=None):
            (root / "run.py").write_text(
                "import sys\nsys.stdin.buffer.readline()\n"
                f"sys.stdout.buffer.write({response!r})\n"
            )
            result = subprocess.run([DRIVER, root], input=request, capture_output=True, timeout=20)
            if error:
                assert result.returncode and error in result.stderr, (error, result.stderr[:500])
            else:
                assert result.returncode == 0 and result.stdout == response, result.stderr[:500]

        valid = b'result\t42\n'
        exchange(b'{"text":"' + b'a' * (LIMIT - 12) + b'"}\n', valid)
        exchange(b'[' * 512 + b'0' + b']' * 512 + b'\n', valid)
        exchange(b'[' * 513 + b'0' + b']' * 513 + b'\n', valid, b'InvalidFrame')
        exchange(b' ' * LIMIT + b'\n', valid, b'StreamTooLong')
        exchange(b'{}', valid, b'EndOfStream')
        exchange(b'{\n', valid, b'InvalidFrame')
        for frame in (b'unexpected\t{}\n', b'result 1\n', b'result\t{\n', b'scores\t{}\n',
                      b'candidate\t{"count":1}\nresult\t42\n',
                      b'candidate\t{"count":1}\ncandidate\t{"count":1}\n'):
            exchange(b'{}\n', frame, b'InvalidFrame')
        exchange(b'{}\n', b'result\t42', b'MissingResponse')
        exchange(b'{}\nnope\n', b'lm\t{}\n', b'InvalidFrame')
    print("frame boundaries, malformed peers and callbacks passed", flush=True)


def refused_snapshot():
    # Use DSPy's own refusal case: an incompatible extension module layout.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("run.py", "worker.py", "deno.lock"):
            shutil.copyfile(BUNDLE / name, root / name)
        for name in ("bin", "deno", "guest.zip", "stdlib.zip"):
            (root / name).symlink_to(BUNDLE / name)
        size = (root / "stdlib.zip").stat().st_size
        data = (BUNDLE / "guest.snap").read_bytes()
        changed = data.replace(f"[{size},".encode(), f"[{size + 1},".encode())
        assert changed != data
        snapshot = root / "guest.snap"
        snapshot.write_bytes(changed)
        code = "import dspy; print(dspy.__version__)"
        request = dict(kind="interpreter", steps=[dict(code=code)])
        for _ in range(2):
            result = subprocess.run([DRIVER, root], input=json.dumps(request) + "\n", capture_output=True,
                                    text=True, timeout=60, check=True)
            assert result.stdout == 'result\t[{"output":"3.5.0\\n"}]\n', result.stdout
            assert snapshot.read_bytes() == changed
    print("rejected snapshot recovered twice without mutating the install", flush=True)


def shutdown(kill_parent, malformed=False):
    spec = dict(kind="interpreter", tools=[dict(name="pause")], steps=[dict(code="pause()")])
    with subprocess.Popen([DRIVER, BUNDLE], stdin=-1, stdout=-1, stderr=-1) as driver:
        try:
            driver.stdin.write(json.dumps(spec).encode() + b"\n")
            driver.stdin.flush()
            assert select.select([driver.stdout], [], [], 40)[0]
            assert driver.stdout.readline().startswith(b"tool\t")
            children = psutil.Process(driver.pid).children(recursive=True)
            assert any(p.name() == "deno" for p in children)
            if kill_parent:
                driver.kill()
            elif malformed:
                driver.stdin.write(b'bad reply\n')
                driver.stdin.flush()
            else:
                driver.stdin.close()
            assert driver.wait(timeout=10) != 0
            if malformed:
                assert b"InvalidFrame" in driver.stderr.read()
            # PID 1 may retain a zombie supervisor in a container. Its adopted
            # worker and Deno descendants must have been reaped before it exits.
            deadline = time.monotonic() + 10
            supervisor = children[0]
            # After reaping the worker the supervisor still removes the private
            # cache and snapshot. Wait for that cleanup under the same deadline.
            while time.monotonic() < deadline:
                try:
                    if supervisor.status() == psutil.STATUS_ZOMBIE:
                        break
                except psutil.NoSuchProcess:
                    break
                time.sleep(0.05)
            else:
                raise AssertionError("supervisor did not exit after shutdown")
            assert not any(p.is_running() for p in children[1:])
        finally:
            driver.kill()
    print("parent death" if kill_parent else "callback cancellation", "reaped worker and Deno")


if __name__ == "__main__":
    frames()
    refused_snapshot()
    shutdown(False)
    shutdown(False, malformed=True)
    shutdown(True)
