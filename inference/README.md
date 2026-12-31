# ZeroToN-Bench v2.3.3 Inference and Evaluation Guide

**English** · [简体中文](README.zh-CN.md)

**Run all commands from the project root**, the directory containing `evaluation/`, `examples/` and `inference/`. The inference clients score predictions automatically. If you already have predictions, go straight to [offline scoring](#offline-scoring).

| Task | Start here | Requirements |
|---|---|---|
| Evaluate a generative model through a compatible API | [Chat Completions](#chat-completions) | Linux or macOS, Python 3.9+ standard library and a model endpoint |
| Run a decision model locally | [Install SGLang](#sglang-environment) · [Prepare weights and run](#decision-model-weights-and-inference) | Linux, a GPU and the matching model weights |
| Score predictions | [Offline scoring](#offline-scoring) | Python 3.9+ standard library |

## Data format

The benchmark contains 18,501 questions. The files `evaluation/questions.jsonl.gz` and `evaluation/gold.jsonl.gz` contain the questions and answer keys respectively. Both use gzip-compressed UTF-8 JSON Lines. Match records by `id`.

Each question has an `id`, a `context`, a `question` and a list of `choices`. Each choice has an `id` and `text`. Give the model one question at a time, using only its context, question and option texts. In the answer key, `answers` lists the correct option IDs, `M` counts all options, `N` counts correct options and `source` identifies the dataset for grouped reporting.

```python
import gzip, json

with gzip.open("evaluation/questions.jsonl.gz", "rt", encoding="utf-8") as f:
    row = json.loads(next(f))
print(row["id"], row["question"], row["choices"])
```

## Chat Completions

Set `OPENAI_BASE_URL` and `MODEL`. Use HTTPS for remote services. If the endpoint requires authentication, set `OPENAI_API_KEY` in the environment. The first command runs the first 32 questions. The second runs all 18,501 questions in a separate output directory.

```bash
bash examples/api.sh
python3 -B -m inference.run_api --base-url "$OPENAI_BASE_URL" --model "$MODEL" \
  --output-dir runs/chat --concurrency 8 --timeout 300 --retries 3 --max-tokens 1024
```

[Prompt v1](prompts/v1.py) requests a JSON array of one-based option indices. The client sends one question per request at temperature zero and maps the indices to option IDs. Clear unrelated API keys before using a local server. Confirm that you can share the questions with the selected service and keep raw responses private.

- The default parser accepts unsorted arrays and positive integers written as strings without leading zeros. `--parser strict` requires integers in ascending order. Duplicate or out-of-range indices, booleans, malformed arrays, missing content and truncated responses score zero.
- Use `--revision` to record a model version. By default the provider controls thinking. `--thinking off` or `--thinking on` sets `chat_template_kwargs.enable_thinking`. The `--json-schema` option requests an integer array through `response_format`. Check that your provider supports these settings.
- The client can retry timeouts, connection interruptions and HTTP 408, 429, 500, 502, 503 or 504 with backoff. Incorrect or malformed answers do not trigger retries.

### Context budget

Reserve room for the longest rendered prompt plus the generation budget. Measure again after changing the tokenizer, template or thinking mode. The offline check below requires Transformers and a local tokenizer. Set `QWEN_MODEL` to the model directory.

```bash
python -m inference.context --tokenizer-path "$QWEN_MODEL" --thinking off \
  --context-length 81920 --max-tokens 1024
```

Set the context window on the server. The client uses `--max-tokens` to cap generation and `--context-length` to validate the budget. It checks local keyless servers via `/v1/models` and validates reported input token counts when available.

## SGLang environment

All 12 decision presets use the same setup. We tested Linux x86-64, Python 3.12 and CUDA 13 with one H20-3e per server, BF16, tensor parallelism of 1 and up to 512 concurrent requests. See the [model table](MODELS.md#files-and-commands) for context limits. JIT compilation requires a compatible driver and CUDA build tools.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r inference/requirements-sglang.txt
python -m inference.patches.workspace --apply
```

Use a dedicated virtual environment. The workspace script verifies the SGLang source before increasing the FlashInfer workspace for deterministic inference from 2 GiB to 12 GiB. Recreate the virtual environment to revert this change. The MIS attention hooks apply only to the server process.

### Decision model weights and inference

Local inference supports 11 decision models and 12 presets. Put weights under `weights/<preset>/` by default. Both LingDT presets share `weights/lingdt/`. Set `WEIGHTS_ROOT` to use another parent directory.

The links below point to pinned revisions. Follow the [download commands for each model](MODELS.md#download-commands). OpenJev requires both the backbone and the decision head. NeoHorse and H2O require a separate preparation step to create their serving directories.

| Preset | Hugging Face snapshot | Local directory |
|---|---|---|
| `lingdt-rsp`, `lingdt-mis` | [antdigital-ai/LingDT-Decision-Fast-1.1](https://huggingface.co/antdigital-ai/LingDT-Decision-Fast-1.1/tree/a8edb484e26e9c391474d1a42bd263582ecb94ad) | `weights/lingdt/` |
| `neohorse-4b` | [TokenRhythm/NeoHorse-Jev-4B](https://huggingface.co/TokenRhythm/NeoHorse-Jev-4B/tree/434cb21d3a994a953d3ae5788405fcb2c4970554) | `weights/neohorse-4b/` |
| `openjev-9b` | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) + [ZefanCai/Open-Jev-9B](https://huggingface.co/ZefanCai/Open-Jev-9B/tree/47e966881e489511c0c7f5633a9e1960a676a551) | `weights/openjev-9b/` |
| `openjev-27b-v1.1` | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/8c0b3d30f3ae96f5c7f774de704bf0ada83e422a) + [ZefanCai/Open-Jev-27B-v1.1](https://huggingface.co/ZefanCai/Open-Jev-27B-v1.1/tree/28cf73067d5b337860bbef3c85b8b82ba8730956) | `weights/openjev-27b-v1.1/` |
| `sii-27b` | [jylin001206/SII-Decision-27B-Full](https://huggingface.co/jylin001206/SII-Decision-27B-Full/tree/8f5a51dcde7b0fd6a2eea3ab423bad5e3b11dfda) | `weights/sii-27b/` |
| `startlux-27b` | [startlux-models/StartLux-Decision-v1-27B](https://huggingface.co/startlux-models/StartLux-Decision-v1-27B/tree/5de3f54a7e0300b986d7cccbd3bf1cd59085dbac) | `weights/startlux-27b/` |
| `d3-mini-4b` | [vllm-sr/d3-mini](https://huggingface.co/vllm-sr/d3-mini/tree/df99bf4ca4418bc6908ee68e9b7479af1f3b8800) | `weights/d3-mini-4b/` |
| `d3-27b` | [vllm-sr/d3](https://huggingface.co/vllm-sr/d3/tree/62f07e54c6c3a5ff5f695107377edc43e1a86ea8) | `weights/d3-27b/` |
| `h2o-4b` | [h2oai/h2o-lightning-4b](https://huggingface.co/h2oai/h2o-lightning-4b/tree/aeaf265b6ae20f6efbe100714ae1ce6a340d5d66) | `weights/h2o-4b/` |
| `pplx-27b` | [perplexity-ai/pplx-decider-v1.1-27b](https://huggingface.co/perplexity-ai/pplx-decider-v1.1-27b/tree/14c9d90137962d300f3de95633f7b6535e80c5ce) | `weights/pplx-27b/` |
| `clef-27b` | [Cloudflare/clef](https://huggingface.co/Cloudflare/clef/tree/171287b2571042abec9e7b99752aee58216b0ed0) | `weights/clef-27b/` |

For LingDT, you can use the [complete ModelScope snapshot](https://modelscope.cn/models/antdigital/LingDT-Decision-Fast-1.1). If you download from Hugging Face, follow the [LingDT instructions](MODELS.md#lingdt) to add `configuration.json`.

The example below runs d3-mini. Set `PRESET` to any preset from the table. The script starts and stops the local service and evaluates all 18,501 questions by default.

```bash
PRESET=d3-mini-4b
python -m inference.models check --preset "$PRESET" --weights-root "${WEIGHTS_ROOT:-weights}"
bash examples/decision.sh "$PRESET"
```

Pointwise causal models use MIS by default. Append `--mis off` to disable it. Bidirectional and joint models use their own inference paths. LingDT RSP-MAP and Clef each use a dedicated template and decision head. See the [batch commands and Python API](MODELS.md).

### LingDT on SGLang

Use the following commands to manage a service manually or compare MIS with independent requests. For routine evaluation, the launch script above handles the service lifecycle. The [ModelScope revision](https://modelscope.cn/models/antdigital/LingDT-Decision-Fast-1.1) is `38d62233c16dece50011a104a33641da5dcb370f`. See the [file hashes](configs/weights.json). The server enables `--trust-remote-code`, so use trusted checkpoints and code. It binds to loopback and checks the pointer and RSP heads at startup.

In the first terminal, start the service on port 30000.

```bash
export LINGDT_MODEL="${WEIGHTS_ROOT:-weights}/lingdt"
python -m inference.serve_sglang --model-path "$LINGDT_MODEL" --mis off --check-only
python -m inference.serve_sglang --model-path "$LINGDT_MODEL" --mis off
```

In a second terminal, activate the same environment and set `LINGDT_MODEL` to the same directory. The first command runs joint RSP-MAP inference. The second scores options independently on the first 32 questions for the MIS comparison. Initial compilation can take several minutes.

```bash
python -m inference.run_sglang --config inference/configs/lingdt_rsp.json \
  --concurrency 128 --timeout 900 --output-dir runs/rsp
python -m inference.run_sglang --config inference/configs/lingdt_mis.json \
  --mis off --limit 32 --concurrency 16 --timeout 900 --output-dir runs/off
```

Stop the first service to free the GPU. In the first terminal, start the MIS service on port 30001.

```bash
python -m inference.serve_sglang --model-path "$LINGDT_MODEL" --mis on
```

In the second terminal, run the same 32 questions and compare the selected sets.

```bash
bash examples/lingdt.sh
python -m evaluation.compare --gold evaluation/gold.jsonl.gz --sample \
  --a runs/off/predictions.jsonl --b runs/lingdt-demo/predictions.jsonl
```

RSP-MAP uses the set selected by the decision head and stores marginal probabilities separately. Pointwise Noul selects an option when its unrounded probability of true is strictly above 0.5. Numerical differences near the threshold can change decisions.

MIS shares the common prefix. Each option retains its own causal positions, attention mask and copy of the prefix state. The client splits oversized groups at option boundaries and rejects individual inputs that exceed the window. It checks the service identity, tokenizer, prefill length and output layout. Standard chat endpoints cannot invoke these decision heads directly.

## Outputs and resuming a run

Use `--limit K` for the first K questions. Omit it to evaluate all 18,501 questions. Start each experiment in a separate directory on a local filesystem that supports file locking and atomic renames.

| File | Contents |
|---|---|
| `run.json` | Configuration, file hashes, counts and timings. Timings include request preparation, transport, retries and journal writes. They exclude startup, data loading and scoring. |
| `ids.json`, `raw.jsonl` | Question IDs and raw records. API records include response text, finish reason and parse status. |
| `predictions.jsonl`, `metrics.json` | Predictions for offline scoring and evaluation metrics. Decision scores are keyed by option ID. |

To resume after an interruption, append `--resume` to the original command. Keep the model, inputs, code, inference settings and output directory unchanged. You can adjust timeouts and retry counts. The client reuses completed records, discards a partial final line and logs failed requests separately. Use only trusted run directories. Keep API keys out of URLs and command arguments.

## Offline scoring

Each prediction line must contain the question `id` and a `pred` list of option IDs. Use `[]` for an empty selection and `null` for an invalid answer. A full evaluation requires every question ID exactly once. The command below scores the predictions from the full API run. Replace the path after `--pred` to score a different file.

```bash
python3 -B evaluation/score.py --gold evaluation/gold.jsonl.gz \
  --pred runs/chat/predictions.jsonl --out metrics.json
```

SetEM requires an exact set match. F1 is computed per question. If both sets are empty, both scores are 1. An invalid answer scores 0 on both metrics.

Micro averages over questions. MN-Macro gives each nonempty M/N cell equal weight, and Dom-Macro gives each domain equal weight. The benchmark has 13 nonempty M/N cells and six domains. See `per_source` for individual source results and the [group definitions](../evaluation/groups.py) for the mapping.

RankEM applies to questions with 1 ≤ N < M. Every eligible question needs a finite score for each option. A hit requires all correct options to score strictly above all incorrect options.
