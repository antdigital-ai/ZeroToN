# Decision model guide

Use the [tested Linux environment](README.md#sglang-environment) for all decision profiles. Each service runs on a single H20-3e with BF16 weights, TP 1, prefill only and deterministic inference enabled. It accepts token IDs on a loopback classification endpoint. For other environments, use the [Chat Completions client](README.md#chat-completions) with a compatible generative model. A chat response cannot reproduce a dedicated decision head.

## Files and commands

Supply trusted snapshots under `weights/`. The linked JSON files give the exact relative paths and SHA-256 for every required file. The default directory is the preset name, with both LingDT profiles sharing `weights/lingdt/`. Run each command from the benchmark root. Each run evaluates 18,501 questions by default. Append `--limit 4` for a smoke run and choose a fresh output directory for a subsequent full run. Use `--resume` on an interrupted run.

| Preset and file manifest | Strategy | Context | Native scoring | Command |
|---|---|---:|---|---|
| [lingdt-rsp](configs/weights.json) | joint | 131,072 | MAP mask and marginals | `bash examples/decision.sh lingdt-rsp` |
| [lingdt-mis](configs/weights.json) | pointwise | 131,072 | Noul pointer | `bash examples/decision.sh lingdt-mis` |
| [neohorse-4b](configs/neohorse-4b.sha.json) | pointwise | 262,144 | Pointer projection | `bash examples/decision.sh neohorse-4b` |
| [openjev-9b](configs/openjev-9b.sha.json) | pointwise | 262,144 | LoRA and scalar temperature | `bash examples/decision.sh openjev-9b` |
| [openjev-27b-v1.1](configs/openjev-27b-v1.1.sha.json) | pointwise | 262,144 | LoRA and scalar temperature | `bash examples/decision.sh openjev-27b-v1.1` |
| [sii-27b](configs/sii-27b.sha.json) | pointwise | 262,144 | Option token rows | `bash examples/decision.sh sii-27b` |
| [startlux-27b](configs/startlux-27b.sha.json) | pointwise | 262,144 | Letter codebook | `bash examples/decision.sh startlux-27b` |
| [d3-mini-4b](configs/d3-mini-4b.sha.json) | bidirectional | 262,144 | Full attention and readout | `bash examples/decision.sh d3-mini-4b` |
| [d3-27b](configs/d3-27b.sha.json) | bidirectional | 262,144 | Full attention and readout | `bash examples/decision.sh d3-27b` |
| [h2o-4b](configs/h2o-4b.sha.json) | bidirectional | 262,144 | Pooled label rows | `bash examples/decision.sh h2o-4b` |
| [pplx-27b](configs/pplx-27b.sha.json) | bidirectional | 262,144 | Full attention and LM rows | `bash examples/decision.sh pplx-27b` |
| [clef-27b](configs/clef-27b.sha.json) | joint | 131,072 | Joint Schema fields | `bash examples/decision.sh clef-27b` |

## Weight downloads

Use the linked revisions with the corresponding [file manifests](MODELS.md#files-and-commands). Place each snapshot directly under the listed directory. Both LingDT presets share one checkpoint. Keep downloaded source directories for as long as the prepared directories link to them.

| Weight directory | Hugging Face revision | Setup |
|---|---|---|
| `weights/lingdt/` | [antdigital-ai/LingDT-Decision-Fast-1.1](https://huggingface.co/antdigital-ai/LingDT-Decision-Fast-1.1/tree/a8edb484e26e9c391474d1a42bd263582ecb94ad) | Add the ModelScope configuration below. |
| `weights/neohorse-4b/` | [TokenRhythm/NeoHorse-Jev-4B](https://huggingface.co/TokenRhythm/NeoHorse-Jev-4B/tree/434cb21d3a994a953d3ae5788405fcb2c4970554) | Arrange tokenizer files, then prepare. |
| `weights/openjev-9b/` | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) + [ZefanCai/Open-Jev-9B](https://huggingface.co/ZefanCai/Open-Jev-9B/tree/47e966881e489511c0c7f5633a9e1960a676a551) | Use backbone/ and checkpoint/. |
| `weights/openjev-27b-v1.1/` | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/8c0b3d30f3ae96f5c7f774de704bf0ada83e422a) + [ZefanCai/Open-Jev-27B-v1.1](https://huggingface.co/ZefanCai/Open-Jev-27B-v1.1/tree/28cf73067d5b337860bbef3c85b8b82ba8730956) | Use backbone/ and checkpoint/. |
| `weights/sii-27b/` | [jylin001206/SII-Decision-27B-Full](https://huggingface.co/jylin001206/SII-Decision-27B-Full/tree/8f5a51dcde7b0fd6a2eea3ab423bad5e3b11dfda) | Use snapshot directly. |
| `weights/startlux-27b/` | [startlux-models/StartLux-Decision-v1-27B](https://huggingface.co/startlux-models/StartLux-Decision-v1-27B/tree/5de3f54a7e0300b986d7cccbd3bf1cd59085dbac) | Use snapshot directly. |
| `weights/d3-mini-4b/` | [vllm-sr/d3-mini](https://huggingface.co/vllm-sr/d3-mini/tree/df99bf4ca4418bc6908ee68e9b7479af1f3b8800) | Use snapshot directly. |
| `weights/d3-27b/` | [vllm-sr/d3](https://huggingface.co/vllm-sr/d3/tree/62f07e54c6c3a5ff5f695107377edc43e1a86ea8) | Use snapshot directly. |
| `weights/h2o-4b/` | [h2oai/h2o-lightning-4b](https://huggingface.co/h2oai/h2o-lightning-4b/tree/aeaf265b6ae20f6efbe100714ae1ce6a340d5d66) | Run prepare_weights. |
| `weights/pplx-27b/` | [perplexity-ai/pplx-decider-v1.1-27b](https://huggingface.co/perplexity-ai/pplx-decider-v1.1-27b/tree/14c9d90137962d300f3de95633f7b6535e80c5ce) | Use snapshot directly. |
| `weights/clef-27b/` | [Cloudflare/clef](https://huggingface.co/Cloudflare/clef/tree/171287b2571042abec9e7b99752aee58216b0ed0) | Use snapshot directly. |

### Download commands

Run only the block for the model you want. Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) in a Bash shell from the benchmark root. Start with fresh directories. These examples use the default `weights/` root. Keep `snapshots/` in place for NeoHorse and H2O because their serving directories contain links. The benchmark checks SHA-256 values locally before inference.

#### Direct snapshots

For d3, SII, StartLux, PPLX and Clef, choose one line. The PPLX revision pins the tokenizer used by the preset.

```bash
hf download vllm-sr/d3-mini --revision df99bf4ca4418bc6908ee68e9b7479af1f3b8800 --local-dir weights/d3-mini-4b
hf download vllm-sr/d3 --revision 62f07e54c6c3a5ff5f695107377edc43e1a86ea8 --local-dir weights/d3-27b
hf download jylin001206/SII-Decision-27B-Full --revision 8f5a51dcde7b0fd6a2eea3ab423bad5e3b11dfda --local-dir weights/sii-27b
hf download startlux-models/StartLux-Decision-v1-27B --revision 5de3f54a7e0300b986d7cccbd3bf1cd59085dbac --local-dir weights/startlux-27b
hf download perplexity-ai/pplx-decider-v1.1-27b --revision 14c9d90137962d300f3de95633f7b6535e80c5ce --local-dir weights/pplx-27b
hf download Cloudflare/clef --revision 171287b2571042abec9e7b99752aee58216b0ed0 --local-dir weights/clef-27b
```

#### LingDT

Both LingDT presets use the [complete ModelScope snapshot](README.md#lingdt-on-sglang). To use Hugging Face instead, add the one missing [configuration file](https://modelscope.cn/models/antdigital/LingDT-Decision-Fast-1.1/resolve/38d62233c16dece50011a104a33641da5dcb370f/configuration.json) from that same ModelScope revision.

```bash
hf download antdigital-ai/LingDT-Decision-Fast-1.1 --revision a8edb484e26e9c391474d1a42bd263582ecb94ad --local-dir weights/lingdt
curl -fLsS 'https://modelscope.cn/models/antdigital/LingDT-Decision-Fast-1.1/resolve/38d62233c16dece50011a104a33641da5dcb370f/configuration.json' -o weights/lingdt/configuration.json
```

#### OpenJev

Use the matching Qwen backbone and the corresponding OpenJev decision checkpoint. Each block puts the LoRA adapter, head and temperature file under `checkpoint/`. Keep the pinned Qwen revision so the template and tokenizer configuration match.

**openjev-9b**

```bash
hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --local-dir weights/openjev-9b/backbone
hf download ZefanCai/Open-Jev-9B --include 'package/checkpoint/*' --revision 47e966881e489511c0c7f5633a9e1960a676a551 --local-dir snapshots/openjev-9b
cp -R snapshots/openjev-9b/package/checkpoint weights/openjev-9b/checkpoint
```

**openjev-27b-v1.1**

```bash
hf download Qwen/Qwen3.8-27B --revision 8c0b3d30f3ae96f5c7f774de704bf0ada83e422a --local-dir weights/openjev-27b-v1.1/backbone
hf download ZefanCai/Open-Jev-27B-v1.1 --include 'package/checkpoint/*' --revision 28cf73067d5b337860bbef3c85b8b82ba8730956 --local-dir snapshots/openjev-27b-v1.1
cp -R snapshots/openjev-27b-v1.1/package/checkpoint weights/openjev-27b-v1.1/checkpoint
```

#### NeoHorse and H2O

The preparation command creates a fresh serving directory and normalizes the configuration for SGLang. NeoHorse also needs two tokenizer files under `backbone/`. Keep the H2O revision pinned to get the matching single-file weights and `label_rows.safetensors`.

**neohorse-4b**

```bash
hf download TokenRhythm/NeoHorse-Jev-4B --revision 434cb21d3a994a953d3ae5788405fcb2c4970554 --local-dir snapshots/neohorse-4b
cp snapshots/neohorse-4b/tokenizer/tokenizer.json snapshots/neohorse-4b/tokenizer/tokenizer_config.json snapshots/neohorse-4b/backbone/
python -m inference.prepare_weights --preset neohorse-4b --source snapshots/neohorse-4b --destination weights/neohorse-4b
```

**h2o-4b**

```bash
hf download h2oai/h2o-lightning-4b --revision aeaf265b6ae20f6efbe100714ae1ce6a340d5d66 --local-dir snapshots/h2o-4b
python -m inference.prepare_weights --preset h2o-4b --source snapshots/h2o-4b --destination weights/h2o-4b
```

## Verify and run

Choose a prepared preset and activate the [SGLang environment](README.md#sglang-environment). Replace `d3-mini-4b` with any preset from the table. The short run evaluates four questions. Pick a separate output directory for a full run.

```bash
PRESET=d3-mini-4b
python -m inference.models list --weights-root "${WEIGHTS_ROOT:-weights}"
python -m inference.models check --preset "$PRESET" --weights-root "${WEIGHTS_ROOT:-weights}"
bash examples/decision.sh "$PRESET" --limit 4 --output-dir "runs/$PRESET-smoke"
```

For a serial run across all configured models, prepare all required directories first or add `--only` followed by the desired preset names.

```bash
python -m inference.reproduce --weights-root "${WEIGHTS_ROOT:-weights}" --output-dir runs/suite
```

The suite is serial. Use `--only openjev-9b d3-mini-4b clef-27b` to select a subset. Each model has a separate journal. The suite records missing files, failures and metrics in `summary.json` and exits with a nonzero status for any incomplete model. For an optional comparison after a full run, supply `--reference-dir` with your own `<reference>.jsonl.gz` predictions. The reference keys are defined in models.py. If the server is already running, replace `--launch` with `--base-url http://127.0.0.1:30001` for MIS or port 30000 otherwise. Start it with `python -m inference.serve_sglang --preset PRESET --model-path PATH` and matching settings. The client verifies the model, context window and MIS flag. It stops only servers it launched.

## Python and extensions

```python
from inference import load_model, evaluate

with load_model("openjev-9b", "weights/openjev-9b", mis=True) as model:
    row = dict(context="There are red and blue pens.", question="Which colors occur?",
               choices=[dict(id="a", text="red"), dict(id="b", text="green")])
    print(model.predict(**row))
    print(model.predict_batch([row]))
    report = evaluate(model, "runs/python-smoke", limit=4)
```

Three examples for registering additional local names with the same weights, protocol and plugin follow. Register in the same Python process before calling `load_model`. For another checkpoint provide its own file hashes and model settings. For a different template or head, implement [Adapter](interfaces.py) with an initializer accepting the name and settings, a loader, a server spec and encode/decode methods. Use a distinct plugin and check the architecture against the selected strategy. The built-in SGLang plugins depend on the pinned engine.

```python
from inference import register_model
from inference.models import adapter_for

for original in ("openjev-9b", "d3-mini-4b", "clef-27b"):
    adapter = adapter_for(original)
    defaults = dict(adapter.settings)
    defaults.pop("manifest", None)
    strategy = defaults.pop("strategy")
    register_model("local-" + original, type(adapter), strategy, defaults)
```

Pointwise MIS shares the common token prefix, retains each branch's first token and splits only between candidates. Pass `--mis off` for independent requests. Bidirectional profiles send one complete sequence per candidate, sorted by length within a question and restored by index. They reject MIS. Joint profiles use separate templates and decoders. LingDT makes one MAP decision. Clef groups fields under a nominal 16,383-token budget and expands to 131,071 for long states. Each group retains the complete context, question and candidate list. Clef's client and server must share a user and a local filesystem for request layouts. The runtime validates model-reported input length, output shape, finite values and complete candidate coverage.
