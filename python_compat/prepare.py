"""Build the relocatable compatibility bundle using the locked environment."""
import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv"
PREFIX = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT.parent / "zig-out"
OUT = PREFIX / "python-compat"


def main():
    if sys.platform not in ("linux", "darwin") or Path(sys.prefix) != ENV or sys.version_info[:3] != (3, 11, 17):
        raise SystemExit("Run uv run --locked --no-build prepare.py in python_compat on Linux or macOS")
    os.environ.update(DENO_DIR=str(ENV / "deno"), DSPY_CACHEDIR=str(ENV / "cache"))
    import dspy

    runner = Path(dspy.__file__).parent / "primitives/runner.js"
    subprocess.run([ENV / "bin/deno", "cache", "--no-config", "--frozen",
                    f"--lock={ROOT / 'deno.lock'}", runner], check=True)
    guest = dspy.PythonInterpreter(sandbox_packages=("pillow", "numpy", "pandas", "pyarrow", "sqlite3"))
    guest.provide_dspy()
    with guest:
        version = guest.execute("import dspy, numpy, pandas, pyarrow, sqlite3\nprint(dspy.__version__)")
        if version.strip() != "3.5.0":
            raise RuntimeError(version)

    # Install the managed interpreter itself. A copied venv alone still points
    # to the build machine's Python installation.
    stage = OUT.with_suffix(".staging")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    omit = shutil.ignore_patterns("__pycache__", "*.pyc")
    (stage / "bin").mkdir()
    shutil.copy2(sys.executable, stage / "bin/python3")
    shutil.copytree(Path(sys.base_prefix) / "lib", stage / "lib", symlinks=True, ignore=omit)
    shutil.copytree(sysconfig.get_path("purelib"), stage / "lib/python3.11/site-packages",
                    dirs_exist_ok=True, ignore=omit)
    shutil.copy2(ENV / "bin/deno", stage / "bin/deno")
    for name in ("npm", "remote"):
        shutil.copytree(ENV / "deno" / name, stage / "deno" / name)
    for key, filename in [("bundle", "guest.zip"), ("snapshot", "guest.snap"), ("stdlib", "stdlib.zip")]:
        prefix = f"--dspy-{key}="
        source = next(arg[len(prefix):] for arg in guest.deno_command if arg.startswith(prefix))
        shutil.copyfile(source, stage / filename)
    for name in ("worker.py", "run.py", "deno.lock", "uv.lock"):
        shutil.copyfile(ROOT / name, stage / name)
    with (stage / "SHA256SUMS").open("w") as manifest:
        for path in sorted(stage.rglob("*")):
            if path.is_file() and not path.is_symlink() and path.name != "SHA256SUMS":
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                print(digest, path.relative_to(stage), sep="  ", file=manifest)
    if OUT.exists():
        libc = ctypes.CDLL(None, use_errno=True)
        if sys.platform == "linux":
            # Linux RENAME_EXCHANGE publishes the complete tree in one operation.
            rc = libc.renameat2(-100, bytes(stage), -100, bytes(OUT), 2)
        else:
            # macOS RENAME_SWAP publishes the complete tree in one operation.
            rc = libc.renamex_np(bytes(stage), bytes(OUT), 2)
        if rc:
            raise OSError(ctypes.get_errno(), "cannot replace bundle")
        shutil.rmtree(stage)
    else:
        stage.rename(OUT)
    print(OUT)


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main()
