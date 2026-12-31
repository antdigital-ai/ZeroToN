# ZeroToN-Bench v2.3.3 推理与评估指南

[English](README.md) · **简体中文**

**所有命令都在项目根目录运行**，即包含 `evaluation/`、`examples/` 和 `inference/` 的目录。推理脚本会自动计分。已有预测可直接[离线评分](#离线评分)。

| 使用场景 | 入口 | 所需环境 |
|---|---|---|
| 通过兼容 API 评估生成式模型 | [Chat Completions](#chat-completions-api) | Linux 或 macOS，Python 3.9+ 标准库和可用的模型服务 |
| 本地评估决策模型 | [安装 SGLang](#sglang-环境配置) · [准备权重并运行](#决策模型权重与运行) | Linux、GPU 和对应的模型权重 |
| 复算已有预测 | [离线评分](#离线评分) | Python 3.9+ 标准库 |

## 数据格式

评测共 18,501 道题。`evaluation/questions.jsonl.gz` 存放题目，`evaluation/gold.jsonl.gz` 存放金标。两者都是 gzip 压缩的 UTF-8 JSON Lines 文件，通过 `id` 对齐。

题目含 `id`、`context`、`question`、`choices`。每个选项含 `id` 和 `text`。只向模型提供单题的上下文、问题和选项文本。金标的 `answers` 为正确选项 ID 列表，`M`、`N` 分别是选项数和正确项数，`source` 用于分组评分。

```python
import gzip, json

with gzip.open("evaluation/questions.jsonl.gz", "rt", encoding="utf-8") as f:
    row = json.loads(next(f))
print(row["id"], row["question"], row["choices"])
```

## Chat Completions API

设置 `OPENAI_BASE_URL` 和 `MODEL`。远程服务使用 HTTPS，需要鉴权时在环境变量中设置 `OPENAI_API_KEY`。客户端会向所选服务发送题目。第一条命令试跑 前 32 题，第二条命令在独立目录中运行全部 18,501 道题。

```bash
bash examples/api.sh
python3 -B -m inference.run_api --base-url "$OPENAI_BASE_URL" --model "$MODEL" \
  --output-dir runs/chat --concurrency 8 --timeout 300 --retries 3 --max-tokens 1024
```

[Prompt v1](prompts/v1.py) 要求模型返回从 1 开始的选项序号数组。客户端以温度 0 逐题请求，将序号转换为选项 ID。使用本地服务时清除无关的密钥。请确认题目可以发送至所选服务，原始响应保留在本地。

- 默认解析器接受未排序的数组及无前导零的正整数数字串。`--parser strict` 要求整数升序排列。重复、越界、布尔值、非数组、缺失内容或截断等无效输出均计零分。
- 可用 `--revision` 记录模型版本。思考模式默认由服务决定。`--thinking off` 或 `on` 会设置 `chat_template_kwargs.enable_thinking`。`--json-schema` 通过 `response_format` 请求整数数组。使用前请确认服务端支持这些参数。
- 超时、连接中断或 HTTP 408、429、500、502、503、504 可以退避重试。模型答错或回答格式无效不会触发重试。

### 上下文预算

服务窗口至少要容纳最长输入和输出预算。更换分词器、模板或思考配置后请重新测量。以下检查需要 Transformers 和本地分词器，先将 `QWEN_MODEL` 设为模型目录。

```bash
python -m inference.context --tokenizer-path "$QWEN_MODEL" --thinking off \
  --context-length 81920 --max-tokens 1024
```

`--max-tokens` 控制生成上限。`--context-length` 用于校验预算，服务窗口需在服务端设置。无密钥的本地服务会通过 `/v1/models` 检查，客户端也会检查服务报告的输入用量。

## SGLang 环境配置

全部 12 个决策模型配置共用以下安装流程。实测环境为 Linux x86-64、Python 3.12、CUDA 13，每个服务使用一张 H20-3e，BF16、TP 1，最多 512 个并发请求。窗口大小见[模型配置表](MODELS.md#files-and-commands)。JIT 编译需要兼容的驱动和 CUDA 构建工具。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r inference/requirements-sglang.txt
python -m inference.patches.workspace --apply
```

请使用独立虚拟环境。工作区脚本先校验 SGLang 源码，再把确定性模式下的 FlashInfer 工作区从 2 GiB 调到 12 GiB。重建虚拟环境即可还原。MIS 的注意力修改只作用于服务进程。

### 决策模型权重与运行

本地推理支持 11 个决策模型、12 种配置。权重默认放在 `weights/<配置名>/`，LingDT 两种配置共用 `weights/lingdt/`。可用 `WEIGHTS_ROOT` 指定其他权重根目录。

下表链接指向固定版本。请按[分模型下载命令](MODELS.md#download-commands)准备权重。OpenJev 需要同时下载主干和决策头，NeoHorse 和 H2O 需先准备服务目录。

| 运行配置 | Hugging Face 权重 | 本地目录 |
|---|---|---|
| `lingdt-rsp`、`lingdt-mis` | [antdigital-ai/LingDT-Decision-Fast-1.1](https://huggingface.co/antdigital-ai/LingDT-Decision-Fast-1.1/tree/a8edb484e26e9c391474d1a42bd263582ecb94ad) | `weights/lingdt/` |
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

LingDT 可直接使用 [ModelScope 完整快照](https://modelscope.cn/models/antdigital/LingDT-Decision-Fast-1.1)。从 Hugging Face 下载时，需按 [LingDT 下载说明](MODELS.md#lingdt)补齐 `configuration.json`。

以 d3-mini 为例，将 `PRESET` 改为上表任一配置即可切换模型。启动脚本会自动管理本地服务，默认评估全部 18,501 道题。

```bash
PRESET=d3-mini-4b
python -m inference.models check --preset "$PRESET" --weights-root "${WEIGHTS_ROOT:-weights}"
bash examples/decision.sh "$PRESET"
```

逐项因果模型默认使用 MIS，可追加 `--mis off`。双向模型和整组联合模型使用各自的推理路径。LingDT RSP-MAP 与 Clef 分别使用独立模板和决策头。详见[批量运行和 Python 接口](MODELS.md)。

### 手动启动 LingDT 和对比 MIS

如需手动启动服务或对比 MIS，可使用下面的命令。上面的自动启动脚本已能完成常规评估。LingDT 的 [ModelScope 版本](https://modelscope.cn/models/antdigital/LingDT-Decision-Fast-1.1) 为 `38d62233c16dece50011a104a33641da5dcb370f`，文件指纹见[权重清单](configs/weights.json)。服务会启用 `--trust-remote-code`，请使用可信的权重和代码。服务绑定本机回环地址，启动时核对指针头和 RSP 决策头。

在第一个终端启动端口 30000 的服务。

```bash
export LINGDT_MODEL="${WEIGHTS_ROOT:-weights}/lingdt"
python -m inference.serve_sglang --model-path "$LINGDT_MODEL" --mis off --check-only
python -m inference.serve_sglang --model-path "$LINGDT_MODEL" --mis off
```

在另一个终端激活相同环境，并设置同一个 `LINGDT_MODEL`。第一条命令评估整组 RSP-MAP，第二条命令在 前 32 题上独立评估每个选项，供后续与 MIS 比较。首次编译可能需要几分钟。

```bash
python -m inference.run_sglang --config inference/configs/lingdt_rsp.json \
  --concurrency 128 --timeout 900 --output-dir runs/rsp
python -m inference.run_sglang --config inference/configs/lingdt_mis.json \
  --mis off --limit 32 --concurrency 16 --timeout 900 --output-dir runs/off
```

停止第一个服务以释放 GPU，在第一个终端启动端口 30001 的 MIS 服务。

```bash
python -m inference.serve_sglang --model-path "$LINGDT_MODEL" --mis on
```

在第二个终端评估相同的 32 道题并对比选集。

```bash
bash examples/lingdt.sh
python -m evaluation.compare --gold evaluation/gold.jsonl.gz --sample \
  --a runs/off/predictions.jsonl --b runs/lingdt-demo/predictions.jsonl
```

RSP-MAP 使用决策头输出的选集，另存边缘概率。逐项 Noul 仅在未经舍入的真值概率严格大于 0.5 时选中该项，阈值附近可能受数值误差影响。MIS 共享公共前缀，各候选保留独立的因果位置、注意力掩码及前缀状态副本。超长组按候选边界拆分，单个输入超过窗口时会报错。客户端核对服务标识、分词器、预填充长度及输出布局。普通聊天接口无法直接调用这些决策头。

## 运行结果与断点续跑

使用 `--limit K` 试跑前 K 题，去掉该参数即可评测全部 18,501 道题。每次新实验使用独立目录，选择支持文件锁和原子重命名的本地文件系统。

| 文件 | 内容 |
|---|---|
| `run.json` | 运行参数、文件指纹、题量及耗时。耗时包含请求准备、传输、重试和写入记录，不含启动、加载数据和评分 |
| `ids.json`、`raw.jsonl` | 题号和逐题原始记录。API 记录包含响应文本、停止原因和解析状态 |
| `predictions.jsonl`、`metrics.json` | 可复算的逐题预测和评测指标。决策模型分数按选项 ID 保存 |

中断后在原命令追加 `--resume`。保持模型、输入、代码、推理配置和输出目录不变，允许调整超时与重试次数。程序复用已完成的记录，丢弃末尾未写完整的行，失败请求另记日志。仅使用自己可信的运行目录。不要把 API 密钥写入 URL 或命令参数。

## 离线评分

已有预测时可以直接评分。预测文件每行包含题目 `id` 和 `pred`。后者填写选项 ID 列表。`[]` 表示预测空集，`null` 表示无效回答。完整评估要求每个题号出现且仅出现一次。以下命令使用 API 全量运行生成的 `runs/chat/predictions.jsonl`。如使用其他预测文件，请替换 `--pred` 后的路径。

```bash
python3 -B evaluation/score.py --gold evaluation/gold.jsonl.gz \
  --pred runs/chat/predictions.jsonl --out metrics.json
```

SetEM 要求预测集合完全匹配。F1 逐题计算。两集合均为空时两项均为 1，无效回答两项均计 0。Micro 按题平均，MN-Macro 和 Dom-Macro 分别对非空的 M/N 分组和领域等权平均。RankEM 只统计 1 ≤ N < M 的题目。每道符合条件的题都须提供完整、有限的选项分数，且所有正项分数严格高于所有负项才算命中。本题集包含 13 个非空 M/N 分组和 6 个领域。各题源明细见 `per_source`。详见[分组定义](../evaluation/groups.py)。
