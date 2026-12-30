<p align="center"><img src="assets/zeroton/zeroton.svg" alt="ZeroToN" width="395"></p>

<p align="center">
  <strong>LingDT-Decision-Fast-1.1</strong><br>
  <a href="https://huggingface.co/antdigital-ai/LingDT-Decision-Fast-1.1"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging_Face-E6B422?style=flat-square&amp;logo=huggingface&amp;logoColor=white"></a>
  <a href="https://www.modelscope.cn/collections/antdigital/LingDT-Decision-Fast-11"><img alt="ModelScope" src="https://img.shields.io/badge/ModelScope-624AFF?style=flat-square&amp;logo=modelscope&amp;logoColor=white"></a>
  <a href="https://openrouter.ai/antdigital"><img alt="OpenRouter · Ant Digital" src="https://img.shields.io/badge/OpenRouter-Ant_Digital-242424?style=flat-square&amp;logo=openrouter&amp;logoColor=white"></a>
  <a href="https://maas.antdigital.com/models/modelservice-1795057387430001240"><img alt="DTMaaS" src="https://img.shields.io/badge/DTMaaS-1562DD?style=flat-square"></a>
</p>

<p align="center"><a href="./README.md">English</a> · 简体中文 · <a href="https://huggingface.co/datasets/antdigital-ai/ZeroToN">Hugging Face</a></p>

**给定一组候选项，哪些符合要求？可能一个也没有，也可能有多个。**

ZeroToN 是一个多选决策数据集，收录 **12,128 道题**，覆盖 **19 个数据来源、6 类任务**。每题提供上下文、问题和 *M* 个候选项。正确答案的数量 *N* 随题目变化，使用时不向模型提供。

| 答案类型 | 题数 | 占比 | 示例答案 |
| :--- | ---: | ---: | :--- |
| Zero · 无匹配项 | 873 | 7.20% | `[]` |
| One · 恰好一项 | 3,117 | 25.70% | `["O001"]` |
| Many · 两项及以上 | 8,138 | 67.10% | `["O001", "O002"]` |

## 加载数据

Hugging Face 上的全部题目位于一个名为 `test` 的分片中。用于基准评测时，请将该分片作为保留集，避免用其中的答案训练模型或调整提示词和阈值。

```bash
pip install datasets
```

```python
from datasets import load_dataset

data = load_dataset("antdigital-ai/ZeroToN", split="test")
print(data.num_rows)
print(data.column_names)

row = data[0]
inputs = {key: row[key] for key in ("context", "question", "choices")}
print(inputs["question"])
print(inputs["choices"][:3])
```

## 数据示例

![六类任务示例](assets/zeroton/overview-zh.svg)

用户要求将歌曲加入歌单并播放，两个意图同时成立。以下为简化示例，仅展示与任务相关的字段。

```json
{
  "context": "Add this song to my playlist and play it.",
  "question": "Select all intents that apply.",
  "choices": [
    {"id": "O001", "text": "PlayMusic"},
    {"id": "O002", "text": "AddToPlaylist"},
    {"id": "O003", "text": "GetWeather"}
  ],
  "answers": ["O001", "O002"],
  "M": 3,
  "N": 2
}
```

同一组候选项下，如果用户只要求播放歌曲，答案为 `["O001"]`。如果用户要求设置闹钟，答案为 `[]`。空数组表示没有任何候选项匹配，是有效标注。

## 字段说明

| 字段 | 类型 | 含义 |
| :--- | :--- | :--- |
| `context` | 字符串 | 用户请求、对话、文段或其他判断依据 |
| `question` | 字符串 | 说明选择条件的任务指令 |
| `choices` | 对象列表 | 每个候选项含题内唯一的字符串 `id` 和选项文本 `text` |
| `id` | 字符串 | 题目标识，用于关联预测与原题 |
| `answers` | 字符串列表 | 正确候选项的 ID 集合，顺序无关 |
| `M` | 整数 | 候选数量，等于 `len(choices)`，范围 2–147 |
| `N` | 整数 | 正确答案数量，等于 `len(answers)`，范围 0–28 |
| `source` | 字符串 | 上游数据来源标识 |

仅将 **`context`、`question` 和 `choices`** 作为模型输入。候选 ID 只在当前题内有效，不能跨题复用其含义。其余字段用于数据管理、标注核对或分组分析。

## 任务与来源

| 任务 | 题数 | 数据来源 |
| :--- | ---: | :--- |
| 意图识别与路由 | 6,398 | BlendX（CLINC150、SNIPS、Banking77、ATIS） |
| 情感理解与内容安全 | 2,776 | BRIGHTER-EN、GoEmotions、Jigsaw |
| 阅读理解与推理 | 1,596 | SATA、MultiRC、TruthfulQA-MC2、ValueEval |
| 法律与医学 | 790 | Unfair-ToS、ECtHR-B、EURLEX、CUAD、PubMed-MeSH |
| 对话状态追踪 | 510 | SGD、MultiWOZ |
| 商品匹配与检索 | 58 | Amazon ESCI |

各来源的原始记录经过统一格式转换、质量筛查和必要的标注修订。数据以英语为主。

## 候选数量与答案数量分布

![候选数量与答案数量的联合分布](assets/zeroton/analysis.svg)

<details>
<summary>查看完整题量表</summary>

| M | N = 0 | N = 1 | N = 2–3 | N ≥ 4 | 合计 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 2–8 | 873 | 1,203 | 3,093 | 474 | 5,643 |
| 9–20 | 0 | 163 | 946 | 492 | 1,601 |
| 21–64 | 0 | 759 | 193 | 50 | 1,002 |
| ≥ 65 | 0 | 992 | 2,762 | 128 | 3,882 |
| **合计** | **873** | **3,117** | **6,994** | **1,144** | **12,128** |

</details>

**覆盖范围。** 全部 873 道空集题都只有 2–8 个候选项，因此无法用本数据集判断模型在更大候选池中返回空集的能力。意图识别与路由占全部题目的 52.75%，跨任务比较时应考虑来源分布差异。

## 排行榜

集合精确匹配（SetEM）要求预测的选项 ID 集合与标准答案完全一致，顺序不限。**MN Macro** 对上表中 13 个非空分组的准确率取算术平均。**Micro** 对全部 12,128 道题等权计分。

| 排名 | 模型 | MN Macro (%) | Micro (%) |
| ---: | :--- | ---: | ---: |
| 1 | [d3](https://huggingface.co/vllm-sr/d3) | **65.43** | 73.91 |
| 2 | [pplx-decider-v1.1-27b](https://huggingface.co/perplexity-ai/pplx-decider-v1.1-27b) | **65.29** | 71.98 |
| 3 | [StartLux-Decision-v1-27B](https://github.com/StartLuxLabs/StartLux-Decision/blob/main/v1/README.md) | **64.27** | 71.10 |
| 4 | [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | **59.91** | 68.53 |
| 5 | [LingDT-Decision-Fast-1.1](https://huggingface.co/antdigital-ai/LingDT-Decision-Fast-1.1) (总参数 7.9B，每个 token 约激活 1.3B) | **59.80** | 78.01 |
| 6 | [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | **55.92** | 63.33 |
| 7 | [d3-mini](https://huggingface.co/vllm-sr/d3-mini) | **54.39** | 60.02 |
| 8 | [h2o-lightning-4b](https://huggingface.co/h2oai/h2o-lightning-4b) | **47.94** | 48.55 |
| 9 | [SII-Decision-27B](https://huggingface.co/jylin001206/SII-Decision-27B-Full) | **47.55** | 53.34 |
| 10 | [NeoHorse-Jev-4B](https://huggingface.co/TokenRhythm/NeoHorse-Jev-4B) | **40.34** | 42.49 |
| 11 | [kev-9b](https://huggingface.co/jaredpalmer/kev-9b) | **40.32** | 40.82 |
| 12 | [clef](https://huggingface.co/Cloudflare/clef) | **39.48** | 43.52 |
| 13 | [SII-Decision-4B](https://huggingface.co/jylin001206/SII-Decision-4B-Full) | **38.98** | 37.59 |
| 14 | [Open-Jev-9B](https://huggingface.co/ZefanCai/Open-Jev-9B) | **28.14** | 28.45 |
| 15 | [Open-Jev-27B-v1.1](https://huggingface.co/ZefanCai/Open-Jev-27B-v1.1) | **16.66** | 15.27 |
| 16 | [Lev-1.4B](https://huggingface.co/songdj/Lev-1.4B) | **13.67** | 15.56 |
| 17 | [Lev-2.6B](https://huggingface.co/songdj/Lev-2.6B) | **3.76** | 5.38 |

## 数据使用注意事项

- 上游数据来自公开数据集，可能与模型预训练或微调语料重叠。
- 内容安全等任务可能包含冒犯性或令人不适的原文。
- 使用和再分发数据时，请遵守各上游数据集的许可条款。
