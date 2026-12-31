<p align="center"><img src="assets/zeroton/zeroton.svg" alt="ZeroToN" width="395"></p>

<p align="center"><a href="./README.md">English</a> · 简体中文 · <a href="https://huggingface.co/datasets/antdigital-ai/ZeroToN">Hugging Face</a></p>

**ZeroToN-Bench v2.3.3** 测试模型在不知道正确选项数量时，能否选出全部正确项，同时排除错误项。每道题提供背景材料、题干和 *M* 个候选项，模型需要提交一组选项 ID。

[题集](evaluation/questions.jsonl.gz)覆盖 **6 个领域、20 个数据源，共 18,501 道题**。按正确选项数量 *N* 划分，774 道题没有正确项，5,968 道题只有一个正确项，11,759 道题有多个正确项。

## 评测

环境配置、模型推理和评分步骤见[评测指南](inference/README.zh-CN.md)。

## 排行榜

**SetEM（%）** 表示整题准确率。预测集合与金标完全相同才算正确，选项顺序不影响得分。榜单按 **MN Macro** 降序排列，该指标对 [数据分布](#数据分布)表中 13 个非空的 M、N 分组等权平均。**Micro** 对每道题等权，**Domain Macro** 对每个领域等权。

| 排名 | 模型 | 推理方式 | MN Macro | Micro | Domain Macro |
| ---: | :--- | :--- | ---: | ---: | ---: |
| 1 | [LingDT-Decision-Fast-1.1](https://huggingface.co/antdigital-ai/LingDT-Decision-Fast-1.1)<br><a href="https://huggingface.co/antdigital-ai/LingDT-Decision-Fast-1.1"><img height="16" alt="Hugging Face" src="https://img.shields.io/badge/Hugging_Face-E6B422?style=flat-square&amp;logo=huggingface&amp;logoColor=white"></a> <a href="https://www.modelscope.cn/collections/antdigital/LingDT-Decision-Fast-11"><img height="16" alt="ModelScope" src="https://img.shields.io/badge/ModelScope-624AFF?style=flat-square&amp;logo=modelscope&amp;logoColor=white"></a> <a href="https://openrouter.ai/antdigital"><img height="16" alt="OpenRouter · Ant Digital" src="https://img.shields.io/badge/OpenRouter-Ant_Digital-242424?style=flat-square&amp;logo=openrouter&amp;logoColor=white"></a> <a href="https://maas.antdigital.com/models/modelservice-1795057387430001240"><img height="16" alt="DTMaaS" src="https://img.shields.io/badge/DTMaaS-1562DD?style=flat-square"></a> | RSP-MAP | **52.90** | 65.229 | 53.81 |
| 2 | [LingDT-Decision-Fast-1.1](https://huggingface.co/antdigital-ai/LingDT-Decision-Fast-1.1) | MIS | **43.40** | 51.365 | 42.06 |
| 3 | [Cloudflare Clef-27B](https://huggingface.co/Cloudflare/clef) | Joint Schema | **43.39** | 47.592 | 51.42 |
| 4 | [StartLux-27B](https://github.com/StartLuxLabs/StartLux-Decision/blob/main/v1/README.md) | MIS | **34.71** | 36.155 | 43.95 |
| 5 | [d3-27B](https://huggingface.co/vllm-sr/d3) | Bidirectional | **33.43** | 35.820 | 44.66 |
| 6 | [PPLX-27B](https://huggingface.co/perplexity-ai/pplx-decider-v1.1-27b) | Bidirectional | **31.85** | 34.063 | 43.38 |
| 7 | [d3-mini-4B](https://huggingface.co/vllm-sr/d3-mini) | Bidirectional | **27.60** | 28.928 | 36.25 |
| 8 | [H2O-4B](https://huggingface.co/h2oai/h2o-lightning-4b) | Bidirectional | **25.46** | 25.642 | 30.55 |
| 9 | [SII-Decision-27B](https://huggingface.co/jylin001206/SII-Decision-27B-Full) | MIS | **25.03** | 24.939 | 35.60 |
| 10 | [Kev-9B](https://huggingface.co/jaredpalmer/kev-9b) | MIS | **25.01** | 24.577 | 28.81 |
| 11 | [OpenJev-27B-v1.1](https://huggingface.co/ZefanCai/Open-Jev-27B-v1.1) | MIS | **23.45** | 21.502 | 27.50 |
| 12 | [OpenJev-9B](https://huggingface.co/ZefanCai/Open-Jev-9B) | MIS | **23.42** | 23.718 | 26.35 |
| 13 | [NeoHorse-4B](https://huggingface.co/TokenRhythm/NeoHorse-Jev-4B) | MIS | **22.09** | 22.080 | 25.67 |
| 14 | [SII-Decision-4B](https://huggingface.co/jylin001206/SII-Decision-4B-Full) | MIS | **20.11** | 19.048 | 25.46 |

RSP-MAP 和 Joint Schema 同时看到全部选项。MIS 和双向编码模型逐项独立判断，仅在选项为真的概率大于 0.5 时选入。LingDT 两行使用同一份权重。

榜单中的 14 种配置有 12 种提供了[推理预设](inference/MODELS.md)，SII-Decision-4B 和 Kev-9B 仅提供成绩。[SetEM 与 F1 分数表（CSV，%）](results/v2.3.3.csv)。

## 数据分布

| 领域 | 题数 | 来源 |
| :--- | ---: | :--- |
| 意图识别 | 7,192 | BlendX (ATIS, Banking77, CLINC150, SNIPS) |
| 情绪 | 4,462 | BRIGHTER-EN, GoEmotions |
| 问答与事实判断 | 2,578 | SATA, MultiRC, TruthfulQA-MC2 |
| 安全与价值观 | 2,550 | Jigsaw, ValueEval |
| 法律 | 1,260 | EURLEX, Unfair-ToS, ECtHR-A, ECtHR-B, CUAD |
| 对话、生物医学与购物 | 459 | SGD, MultiWOZ 2.2, PubMed-MeSH, Amazon ESCI-US |

| M | N = 0 | N = 1 | N = 2–3 | N ≥ 4 | 合计 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 2–8 | 774 | 2,257 | 4,789 | 599 | 8,419 |
| 9–20 | 0 | 604 | 1,377 | 856 | 2,837 |
| 21–64 | 0 | 1,955 | 462 | 109 | 2,526 |
| ≥ 65 | 0 | 1,152 | 3,235 | 332 | 4,719 |
| 合计 | 774 | 5,968 | 9,863 | 1,896 | 18,501 |

774 道空集题的候选数均不超过 8。题集未覆盖长候选列表下的空集判断。

## 加载数据

在仓库根目录运行以下代码。题目和金标分开存储，通过 `id` 关联。请勿将金标用于提示词、训练或阈值调优。

```python
import gzip
import json

with gzip.open("evaluation/questions.jsonl.gz", "rt", encoding="utf-8") as f:
    row = json.loads(next(f))
print(row["question"])
print([option["text"] for option in row["choices"][:3]])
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

## 数据使用注意事项

- 上游数据来自公开数据集，可能与模型预训练或微调语料重叠。
- 内容安全等任务可能包含冒犯性或令人不适的原文。
- 使用和再分发数据时，请遵守各上游数据集的许可条款。
