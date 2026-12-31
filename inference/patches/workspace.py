"""Reproduce the 12 GiB deterministic prefill workspace in a dedicated venv."""

import argparse
import hashlib
from importlib import metadata
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

ORIGINAL = "5aa8e5a1dee451462be512c0f88a9312fc11bf93ca694ddba3d78d8d9b84a406"
PATCHED = "d632313cc3754d25b5796415d7e0b1f96995f2d46d11727e03448afcdfbfaaf9"
OLD = b"SGLANG_FLASHINFER_WORKSPACE_SIZE.set(2048 * 1024 * 1024)"
NEW = OLD.replace(b"2048", b"12288")


def check(apply=False):
    dist = metadata.distribution("sglang")
    if dist.version != "1.0.0":
        raise RuntimeError("Expected SGLang 1.0.0")
    path = Path(dist.locate_file("sglang/srt/layers/attention/flashinfer_backend.py"))
    data = path.read_bytes()
    h = hashlib.sha256(data).hexdigest()
    if h == PATCHED:
        return
    if h != ORIGINAL:
        raise RuntimeError("Unknown flashinfer_backend.py, refusing to patch")
    if not apply:
        raise RuntimeError(
            "Run python -m inference.patches.workspace --apply in the dedicated venv first"
        )
    if (
        sys.prefix == sys.base_prefix
        or not path.resolve().is_relative_to(Path(sys.prefix).resolve())
        or path.is_symlink()
    ):
        raise RuntimeError("Use a dedicated virtual environment")
    updated = data.replace(OLD, NEW)
    if hashlib.sha256(updated).hexdigest() != PATCHED:
        raise ValueError("Patch verification failed")
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(updated)
    tmp = Path(f.name)
    tmp.chmod(path.stat().st_mode)
    tmp.replace(path)
    check()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--apply", action="store_true")
    check(p.parse_args().apply)
    print("FlashInfer workspace verified")
