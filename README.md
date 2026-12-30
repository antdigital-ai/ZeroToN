<p align="center"><img src="assets/zeroton/zeroton.svg" alt="ZeroToN" width="395"></p>

<p align="center">
  <strong>LingDT-Decision-Fast-1.1</strong><br>
  <a href="https://huggingface.co/antdigital-ai/LingDT-Decision-Fast-1.1"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging_Face-E6B422?style=flat-square&amp;logo=huggingface&amp;logoColor=white"></a>
  <a href="https://www.modelscope.cn/collections/antdigital/LingDT-Decision-Fast-11"><img alt="ModelScope" src="https://img.shields.io/badge/ModelScope-624AFF?style=flat-square&amp;logo=modelscope&amp;logoColor=white"></a>
  <a href="https://openrouter.ai/antdigital"><img alt="OpenRouter · Ant Digital" src="https://img.shields.io/badge/OpenRouter-Ant_Digital-242424?style=flat-square&amp;logo=openrouter&amp;logoColor=white"></a>
  <a href="https://maas.antdigital.com/models/modelservice-1795057387430001240"><img alt="DTMaaS" src="https://img.shields.io/badge/DTMaaS-1562DD?style=flat-square"></a>
</p>

<p align="center">English · <a href="./README.zh-CN.md">简体中文</a> · <a href="https://huggingface.co/datasets/antdigital-ai/ZeroToN">Hugging Face</a></p>

**Which options apply? The answer can be none, one, or many.**

ZeroToN is a multi-select decision dataset with **12,128 examples** from **19 sources** across **six task families**. Each example supplies a context, a question, and *M* candidate options. The number of correct options *N* varies by example and is hidden from the model.

| Answer set | Examples | Share | Example IDs |
| :--- | ---: | ---: | :--- |
| Zero · No match | 873 | 7.20% | `[]` |
| One · Exactly one match | 3,117 | 25.70% | `["O001"]` |
| Many · Two or more matches | 8,138 | 67.10% | `["O001", "O002"]` |

## Load the dataset

The Hub lists all examples under a single split named `test`. For benchmark evaluation, treat this split as held-out data. Avoid training on its labels or using them to tune prompts or thresholds.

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

## Tasks and sources

| Task family | Examples | Sources |
| :--- | ---: | :--- |
| Intent recognition and routing | 6,398 | BlendX (CLINC150, SNIPS, Banking77, ATIS) |
| Emotion and content safety | 2,776 | BRIGHTER-EN, GoEmotions, Jigsaw |
| Reading comprehension and reasoning | 1,596 | SATA, MultiRC, TruthfulQA-MC2, ValueEval |
| Legal and medical decisions | 790 | Unfair-ToS, ECtHR-B, EURLEX, CUAD, PubMed-MeSH |
| Dialogue state tracking | 510 | SGD, MultiWOZ |
| Product matching and retrieval | 58 | Amazon ESCI |

We converted the source records to a shared schema, screened examples for quality, and revised annotations where needed. The data is predominantly in English.

## Candidate and answer counts

![Candidate and answer counts](assets/zeroton/analysis.svg)

<details>
<summary>View counts as a table</summary>

| M | N = 0 | N = 1 | N = 2–3 | N ≥ 4 | Total |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 2–8 | 873 | 1,203 | 3,093 | 474 | 5,643 |
| 9–20 | 0 | 163 | 946 | 492 | 1,601 |
| 21–64 | 0 | 759 | 193 | 50 | 1,002 |
| ≥ 65 | 0 | 992 | 2,762 | 128 | 3,882 |
| **Total** | **873** | **3,117** | **6,994** | **1,144** | **12,128** |

</details>

**Coverage limits.** All 873 empty sets occur with 2–8 candidates. This dataset cannot establish how well a model identifies empty sets in larger pools. Intent recognition and routing account for 52.75% of examples, so consider the source mix when comparing tasks.

## Leaderboard

Set exact match (SetEM) requires the predicted and correct sets of choice IDs to match exactly, regardless of order. **MN Macro** averages SetEM equally across the 13 nonempty cells in the table above. **Micro** weights all 12,128 examples equally.

| Rank | Model | MN Macro (%) | Micro (%) |
| ---: | :--- | ---: | ---: |
| 1 | [d3](https://huggingface.co/vllm-sr/d3) | **65.43** | 73.91 |
| 2 | [pplx-decider-v1.1-27b](https://huggingface.co/perplexity-ai/pplx-decider-v1.1-27b) | **65.29** | 71.98 |
| 3 | [StartLux-Decision-v1-27B](https://github.com/StartLuxLabs/StartLux-Decision/blob/main/v1/README.md) | **64.27** | 71.10 |
| 4 | [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | **59.91** | 68.53 |
| 5 | [LingDT-Decision-Fast-1.1](https://huggingface.co/antdigital-ai/LingDT-Decision-Fast-1.1) (7.9B total, ≈1.3B active per token) | **59.80** | 78.01 |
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

## Usage notes

- Public source datasets may overlap with pretraining or fine-tuning data.
- Some examples, particularly in content safety tasks, may contain offensive or distressing text.
- Use and redistribution are subject to each upstream dataset’s license.
