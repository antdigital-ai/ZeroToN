<p align="center"><img src="assets/zeroton/zeroton.svg" alt="ZeroToN" width="395"></p>

<p align="center">English · <a href="./README.zh-CN.md">简体中文</a> · <a href="https://huggingface.co/datasets/antdigital-ai/ZeroToN">Hugging Face</a></p>

**ZeroToN-Bench v2.3.3** tests whether models can select every correct option and exclude every incorrect one without knowing how many answers to choose. Each question provides a context, an instruction and *M* options. The model returns a set of option IDs.

The [dataset](evaluation/questions.jsonl.gz) contains **18,501 questions from 20 sources across six domains**. The number of correct options *N* varies. There are 774 questions with no correct option, 5,968 with one and 11,759 with two or more.

## Evaluation

For evaluation instructions, including environment setup, model inference and scoring, see the [Evaluation Guide](inference/README.md).

## Leaderboard

**Micro SetEM** is the primary metric. It measures the percentage of questions for which the predicted set matches the answer key exactly, regardless of order. The table ranks **16 configurations across 15 models** by Micro SetEM. **Bold** marks the highest score in each column. All scores are percentages.

| Rank | Model | Interface | Micro SetEM | Micro F1 | MN Macro SetEM | MN Macro F1 | Dom-Macro SetEM | Dom-Macro F1 |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | [LingDT-Decision-Fast-1.1](https://huggingface.co/antdigital-ai/LingDT-Decision-Fast-1.1)<br><a href="https://huggingface.co/antdigital-ai/LingDT-Decision-Fast-1.1"><img height="16" alt="Hugging Face" src="https://img.shields.io/badge/Hugging_Face-E6B422?style=flat-square&amp;logo=huggingface&amp;logoColor=white"></a> <a href="https://www.modelscope.cn/collections/antdigital/LingDT-Decision-Fast-11"><img height="16" alt="ModelScope" src="https://img.shields.io/badge/ModelScope-624AFF?style=flat-square&amp;logo=modelscope&amp;logoColor=white"></a> <a href="https://openrouter.ai/antdigital"><img height="16" alt="OpenRouter · Ant Digital" src="https://img.shields.io/badge/OpenRouter-Ant_Digital-242424?style=flat-square&amp;logo=openrouter&amp;logoColor=white"></a> <a href="https://maas.antdigital.com/models/modelservice-1795057387430001240"><img height="16" alt="DTMaaS" src="https://img.shields.io/badge/DTMaaS-1562DD?style=flat-square"></a> | Multi-choice | **65.23** | 83.69 | 52.90 | 78.28 | 53.81 | 81.62 |
| 2 | LingDT-Decision-4B | Multi-choice | 64.74 | 83.90 | 53.15 | 81.32 | 55.62 | 82.70 |
| 3 | LingDT-Decision-27B | Multi-choice | 64.36 | **84.35** | **53.80** | **81.92** | **59.96** | **84.21** |
| 4 | [LingDT-Decision-Fast-1.1](https://huggingface.co/antdigital-ai/LingDT-Decision-Fast-1.1) | Noul | 51.37 | 77.59 | 43.40 | 77.49 | 42.06 | 77.24 |
| 5 | [Cloudflare Clef-27B](https://huggingface.co/Cloudflare/clef) | Noul | 47.59 | 74.71 | 43.39 | 74.98 | 51.42 | 77.42 |
| 6 | [StartLux-27B](https://github.com/StartLuxLabs/StartLux-Decision/blob/main/v1/README.md) | Noul | 36.16 | 69.42 | 34.71 | 70.94 | 43.95 | 74.35 |
| 7 | [d3-27B](https://huggingface.co/vllm-sr/d3) | Noul | 35.82 | 70.09 | 33.43 | 71.49 | 44.66 | 75.43 |
| 8 | [PPLX-27B](https://huggingface.co/perplexity-ai/pplx-decider-v1.1-27b) | Noul | 34.06 | 67.49 | 31.85 | 69.30 | 43.38 | 73.93 |
| 9 | [d3-mini-4B](https://huggingface.co/vllm-sr/d3-mini) | Noul | 28.93 | 65.01 | 27.60 | 66.57 | 36.25 | 70.92 |
| 10 | [H2O-4B](https://huggingface.co/h2oai/h2o-lightning-4b) | Noul | 25.64 | 60.86 | 25.46 | 61.36 | 30.55 | 66.28 |
| 11 | [SII-Decision-27B](https://huggingface.co/jylin001206/SII-Decision-27B-Full) | Noul | 24.94 | 61.58 | 25.03 | 63.49 | 35.60 | 69.96 |
| 12 | [Kev-9B](https://huggingface.co/jaredpalmer/kev-9b) | Noul | 24.58 | 60.85 | 25.01 | 63.13 | 28.81 | 66.53 |
| 13 | [OpenJev-9B](https://huggingface.co/ZefanCai/Open-Jev-9B) | Noul | 23.72 | 51.57 | 23.42 | 52.12 | 26.35 | 56.75 |
| 14 | [NeoHorse-4B](https://huggingface.co/TokenRhythm/NeoHorse-Jev-4B) | Noul | 22.08 | 58.87 | 22.09 | 60.18 | 25.67 | 64.32 |
| 15 | [OpenJev-27B-v1.1](https://huggingface.co/ZefanCai/Open-Jev-27B-v1.1) | Noul | 21.50 | 39.34 | 23.45 | 44.21 | 27.50 | 45.94 |
| 16 | [SII-Decision-4B](https://huggingface.co/jylin001206/SII-Decision-4B-Full) | Noul | 19.05 | 55.21 | 20.11 | 57.85 | 25.46 | 63.76 |

**SetEM** scores the entire answer set. **F1** gives partial credit for overlap between the predicted and correct sets. Both metrics are computed per question. **Micro** weights questions equally, **MN Macro** weights the 13 nonempty [M/N groups](#dataset-distribution) equally, and **Dom-Macro** weights the six domains equally.

**Multi-choice** selects a set jointly using RSP-MAP. **Noul** returns a binary decision for each option. Cloudflare Clef-27B uses a joint schema for these decisions. The other Noul configurations judge each option independently and select it when its probability exceeds 0.5.

<details>
<summary>LingDT-Decision-Fast-1.1 · Multi-choice gains over Noul (percentage points)</summary>

Both runs use the same weights. Differences are computed before rounding.

| Micro SetEM | Micro F1 | MN Macro SetEM | MN Macro F1 | Dom-Macro SetEM | Dom-Macro F1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| +13.86 | +6.10 | +9.50 | +0.79 | +11.75 | +4.38 |

</details>

[Download scores at source precision (CSV)](results/v2.3.3.csv) · [View 12 inference presets](inference/MODELS.md)

LingDT-Decision-4B, LingDT-Decision-27B, SII-Decision-4B and Kev-9B have leaderboard results only.

## Dataset distribution

| Domain | Questions | Sources |
| :--- | ---: | :--- |
| Intent detection | 7,192 | BlendX (ATIS, Banking77, CLINC150, SNIPS) |
| Emotion | 4,462 | BRIGHTER-EN, GoEmotions |
| QA & Truth | 2,578 | SATA, MultiRC, TruthfulQA-MC2 |
| Safety & Values | 2,550 | Jigsaw, ValueEval |
| Legal | 1,260 | EURLEX, Unfair-ToS, ECtHR-A, ECtHR-B, CUAD |
| Dialogue, biomedicine & shopping | 459 | SGD, MultiWOZ 2.2, PubMed-MeSH, Amazon ESCI-US |

| M | N = 0 | N = 1 | N = 2–3 | N ≥ 4 | Total |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 2–8 | 774 | 2,257 | 4,789 | 599 | 8,419 |
| 9–20 | 0 | 604 | 1,377 | 856 | 2,837 |
| 21–64 | 0 | 1,955 | 462 | 109 | 2,526 |
| ≥ 65 | 0 | 1,152 | 3,235 | 332 | 4,719 |
| Total | 774 | 5,968 | 9,863 | 1,896 | 18,501 |

All 774 empty sets occur in questions with at most eight candidates. The benchmark does not test empty-set detection on longer lists.

## Load the dataset

Run this from the repository root. Match questions and answer keys by `id`. Keep answer keys out of prompts, training and threshold tuning.

```python
import gzip
import json

with gzip.open("evaluation/questions.jsonl.gz", "rt", encoding="utf-8") as f:
    row = json.loads(next(f))
print(row["question"])
print([option["text"] for option in row["choices"][:3]])
```

## Example

![Six illustrative examples](assets/zeroton/overview.svg)

A request to add a song to a playlist and play it expresses two intents. This simplified example shows the task fields.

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

With the same candidates, “Play this song” maps to `["O001"]`. “Set an alarm” maps to `[]`. An empty list is a valid annotation indicating that none of the candidates applies.

## Data fields

| Field | Type | Description |
| :--- | :--- | :--- |
| `context` | string | Request, dialogue, passage, or other evidence |
| `question` | string | Instruction defining which options apply |
| `choices` | list of objects | Each option has a string `id` unique within the example and a `text` field |
| `id` | string | Example identifier for joining predictions to records |
| `answers` | list of strings | Correct choice IDs, interpreted as an unordered set |
| `M` | integer | Number of candidates, equal to `len(choices)`, from 2 to 147 |
| `N` | integer | Number of correct options, equal to `len(answers)`, from 0 to 28 |
| `source` | string | Upstream dataset identifier |

Use only **`context`, `question`, and `choices`** as model inputs. Choice IDs are local to each example. Reserve all other fields for record matching, annotation checks, or analysis.

## Usage notes

- Public source datasets may overlap with pretraining or fine-tuning data.
- Some examples, particularly in content safety tasks, may contain offensive or distressing text.
- Use and redistribution are subject to each upstream dataset’s license.
