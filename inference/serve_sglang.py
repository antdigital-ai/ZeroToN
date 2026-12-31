"""Start a checked decision server bound to localhost."""

import argparse, os
from pathlib import Path
from .models import adapter_for, MODELS
from .server import server_command


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--port", type=int)
    p.add_argument("--preset", choices=list(MODELS))
    p.add_argument("--mis", choices=["on", "off"])
    p.add_argument("--check-only", action="store_true")
    a = p.parse_args()
    adapter = adapter_for(a.preset or ("lingdt-mis" if a.mis == "on" else "lingdt-rsp"))
    info = adapter.inspect(a.model_path)
    adapter.load()
    mis = info.mis if a.mis is None else a.mis == "on"
    cmd, env = server_command(adapter, a.port or (30001 if mis else 30000), mis)
    print("Verified engine and model", info.name, flush=True)
    if not a.check_only:
        os.execve(cmd[0], cmd, env)


if __name__ == "__main__":
    main()
