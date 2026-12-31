"""Build and supervise an isolated SGLang server without modifying the weights."""

import importlib.metadata as metadata
import json, os, signal, socket, subprocess, sys, time
from pathlib import Path
from urllib.request import urlopen
from contextlib import contextmanager

HERE = Path(__file__).resolve().parent


def verify_engine():
    from .patches.workspace import check

    if not __debug__:
        raise RuntimeError("Python assertions required")
    check()
    for line in (HERE / "requirements-sglang.txt").read_text().splitlines():
        name, want = line.split("==")
        if metadata.version(name).split("+")[0] != want:
            raise RuntimeError(f"Expected {line}")


def identity(adapter, mis):
    info = adapter.info
    if adapter.settings.get("folder") == "lingdt":
        return "zeroton-lingdt-" + ("on" if mis else "off")
    return f"zeroton-{info.name}-{info.revision[:12]}-{int(mis)}"


def layouts(port):
    return Path("/tmp") / f"zeroton-layouts-{os.getuid()}-{port}"


def server_command(adapter, port, mis):
    verify_engine()
    info = adapter.info
    spec = adapter.server_spec(info)
    family = adapter.settings.get("family", type(adapter).__name__)
    if mis and not info.mis:
        raise ValueError("MIS is unsupported for this preset")
    env = os.environ.copy()
    env.update(
        MODEL=str(info.backbone),
        ZEROTON_MODEL=str(info.root),
        ZEROTON_FAMILY=family,
        ZEROTON_MIS=str(int(mis)),
        ZEROTON_LABELS=json.dumps(spec.labels),
        SGLANG_EXTERNAL_MODEL_PACKAGE=spec.plugin,
        OMP_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONPATH=os.pathsep.join(
            [str(HERE.parent), *filter(None, [env.get("PYTHONPATH")])]
        ),
        SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE="16384",
    )
    flags = "--tp-size 1 --random-seed 0 --dtype bfloat16 --is-embedding --max-running-requests 512 --chunked-prefill-size -1 --page-size 64 --attention-backend flashinfer --disable-decode-cuda-graph --disable-prefill-cuda-graph --disable-radix-cache --skip-server-warmup --enable-deterministic-inference --skip-tokenizer-init".split()
    fraction = {"LingDT": ".67", "Clef": ".85", "OpenJev": ".62"}.get(family, ".78")
    flags += ["--mem-fraction-static", fraction, "--context-length", str(info.limit)]
    if family == "LingDT":
        flags += "--max-prefill-tokens 32768 --max-mamba-cache-size 528 --trust-remote-code".split()
    elif family == "Clef":
        flags += "--max-total-tokens 196608 --max-prefill-tokens 32768 --max-mamba-cache-size 64".split()
        directory = layouts(port)
        directory.mkdir(mode=0o700, exist_ok=True)
        if (
            directory.is_symlink()
            or directory.stat().st_uid != os.getuid()
            or directory.stat().st_mode & 0o077
        ):
            raise RuntimeError("Unsafe layout directory")
        env.update(
            ZEROTON_LAYOUTS=str(directory),
            CLEF_HEAD_CONFIG=str(HERE / "adapters/clef/head.json"),
        )
    elif "27b" in info.name:
        flags += ["--max-mamba-cache-size", "64"]
    if mis or family == "LingDT":
        flags += ["--linear-attn-prefill-backend", "triton"]
    if mis:
        flags += ["--enable-mis"]
    cmd = [
        sys.executable,
        "-Bu",
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(info.backbone),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        identity(adapter, mis),
        *flags,
        *spec.flags,
    ]
    return cmd, env


def check_server(url, adapter, mis):
    with urlopen(url + "/v1/models", timeout=5) as response:
        (model,) = json.load(response)["data"]
    if (
        model["id"] != identity(adapter, mis)
        or model["max_model_len"] != adapter.info.limit
    ):
        raise ValueError("Wrong model, serving protocol, MIS setting or context length")


@contextmanager
def launch(adapter, mis, port=0, timeout=900):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd, env = server_command(adapter, port, mis)
    proc = subprocess.Popen(cmd, env=env, start_new_session=True)
    try:
        deadline = time.monotonic() + timeout
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"SGLang exited with {proc.returncode}")
            try:
                check_server(url, adapter, mis)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise TimeoutError("SGLang startup timed out")
                time.sleep(2)
        yield url
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
