"""Registered profiles. Weights are supplied by the caller."""

import argparse, json
from pathlib import Path
from .adapters.causal import NeoHorse, OpenJev, SII, StartLux
from .adapters.bidirectional import H2O, PPLX, D3
from .adapters.ling import LingDT
from .adapters.schema_adapter import Clef
from .strategies import STRATEGIES

CONFIG = Path(__file__).with_name("configs")
MODELS = {}


def register_model(name, adapter, strategy, defaults):
    if name in MODELS or strategy not in STRATEGIES:
        raise ValueError(f"Invalid registration {name}")
    if defaults.get("mis") and strategy != "pointwise":
        raise ValueError("MIS requires pointwise inference")
    MODELS[name] = (
        adapter,
        dict(
            {"mis": False, "limit": 131072, "folder": name},
            **defaults,
            strategy=strategy,
        ),
    )


for name, model, strategy, key in [
    ("lingdt-rsp", LingDT, "joint", "rsp"),
    ("lingdt-mis", LingDT, "pointwise", "mis"),
    ("neohorse-4b", NeoHorse, "pointwise", "neo-v1"),
    ("openjev-9b", OpenJev, "pointwise", "open9-v1"),
    ("openjev-27b-v1.1", OpenJev, "pointwise", "open27-v2"),
    ("sii-27b", SII, "pointwise", "s27-v2"),
    ("startlux-27b", StartLux, "pointwise", "lux-v2"),
    ("d3-mini-4b", D3, "bidirectional", "d4-v1"),
    ("d3-27b", D3, "bidirectional", "d27-v2"),
    ("h2o-4b", H2O, "bidirectional", "h2o-v2"),
    ("pplx-27b", PPLX, "bidirectional", "pplx-v2"),
    ("clef-27b", Clef, "joint", "clef"),
]:
    defaults = dict(reference=key, mis=strategy == "pointwise", limit=262144)
    if model is LingDT:
        info = json.loads((CONFIG / "weights.json").read_bytes())
        defaults.update(
            folder="lingdt",
            hashes=info["sha256"],
            revision=info["revision"],
            limit=131072,
        )
    else:
        defaults.update(manifest=name + ".sha.json")
        if model is Clef:
            defaults.update(limit=131072)
        if model in (NeoHorse, OpenJev):
            defaults.update(backbone="backbone")
    register_model(name, model, strategy, defaults)


def adapter_for(name):
    factory, settings = MODELS[name]
    settings = settings.copy()
    if "manifest" in settings:
        settings["hashes"] = json.loads((CONFIG / settings["manifest"]).read_bytes())
    return factory(name, settings)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["list", "check"])
    p.add_argument("--preset", choices=list(MODELS))
    p.add_argument("--model-path", type=Path)
    p.add_argument("--weights-root", type=Path, default=Path("weights"))
    args = p.parse_args()
    if args.model_path and not args.preset:
        p.error("Use --preset with --model-path")
    failed = []
    for name in [args.preset] if args.preset else MODELS:
        adapter = adapter_for(name)
        spec = adapter.settings
        root = args.model_path or args.weights_root / spec["folder"]
        print(name, spec["strategy"], root)
        try:
            if args.command == "check":
                info = adapter.inspect(root)
                adapter.load()
                print("Verified", info.revision)
            else:
                print("Required:", ", ".join(spec["hashes"]))
                missing = [f for f in spec["hashes"] if not (root / f).is_file()]
                print("Missing:", ", ".join(missing) or "none")
        except Exception as exc:
            print(name, type(exc).__name__, exc)
            failed.append(name)
    if failed:
        raise SystemExit("Failed verification: " + ", ".join(failed))


if __name__ == "__main__":
    main()
