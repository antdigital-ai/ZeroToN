<p align="center"><img src="assets/zeroton/zeroton.svg" alt="ZeroToN" width="395"></p>

<p align="center">English · <a href="./README.zh-CN.md">简体中文</a> · <a href="https://huggingface.co/datasets/antdigital-ai/ZeroToN">Hugging Face</a></p>

**ZeroToN-Bench v2.3.3** tests whether models can select every correct option and exclude every incorrect one without knowing how many answers to choose. Each question provides a context, an instruction and *M* options. The model returns a set of option IDs.

The [dataset](evaluation/questions.jsonl.gz) contains **18,501 questions from 20 sources across six domains**. The number of correct options *N* varies. There are 774 questions with no correct option, 5,968 with one and 11,759 with two or more.

## Evaluation

For evaluation instructions, including environment setup, model inference and scoring, see the [Evaluation Guide](inference/README.md).

## Leaderboard

**SetEM (%)** measures how often the predicted set exactly matches the answer key, regardless of order. The leaderboard ranks configurations by **MN Macro**, the average SetEM across the 13 nonempty cells in the [dataset distribution](#dataset-distribution) table. **Micro** gives each question equal weight. **Domain Macro** gives each domain equal weight.

| Rank | Model | Inference | MN Macro | Micro | Domain Macro |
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

RSP-MAP and Joint Schema see all options together. MIS and bidirectional models judge one option at a time and select it when its probability of being true exceeds 0.5. The two LingDT rows use the same weights.

The [inference presets](inference/MODELS.md) cover 12 of the 14 rows. SII-Decision-4B and Kev-9B have scores only. [SetEM and F1 scores (CSV, %)](results/v2.3.3.csv).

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
