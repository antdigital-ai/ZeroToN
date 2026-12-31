"""Build a verified serving directory with links, leaving original files untouched."""

import argparse, hashlib, json
from pathlib import Path
from tempfile import TemporaryDirectory
from .models import adapter_for, MODELS


def normalize(name, data, want):
    if hashlib.sha256(data).hexdigest() == want:
        return data
    cfg = json.loads(data)
    if name == "neohorse-4b":
        cfg["architectures"] = ["Qwen3_5ForConditionalGeneration"]
    elif name == "h2o-4b":
        cfg["architectures"] = ["Qwen3_5ForConditionalGeneration"]
        cfg["text_config"]["is_causal"] = False
    for sort in [False, True]:
        candidate = json.dumps(cfg, sort_keys=sort).encode()
        if hashlib.sha256(candidate).hexdigest() == want:
            return candidate
    raise ValueError("No matching serving config for " + name)


def prepare_weights(name, source, dest):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    adapter = adapter_for(name)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "view"
        for key, sha in adapter.settings["hashes"].items():
            path = stage / key
            path.parent.mkdir(exist_ok=True, parents=True)
            original = (source / key).resolve(strict=True)
            if path.name == "config.json":
                path.write_bytes(normalize(name, original.read_bytes(), sha))
            else:
                path.symlink_to(original)
        adapter.inspect(stage)
        stage.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=list(MODELS), required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--destination", type=Path, required=True)
    args = p.parse_args()
    prepare_weights(args.preset, args.source, args.destination)
