# Data

| Folder | Contents | In git? |
| --- | --- | --- |
| `fixtures/` | Tiny synthetic toy set used by tests and `make smoke` | Yes |
| `raw/` | Downloads exactly as fetched | No |
| `processed/` | `items.jsonl`, `documents.jsonl`, `wildchat_pushback.jsonl` in the formats of `docs/data_schema.md` | No |

Share processed files through the team Google Drive folder, not git, and note the version (date + commit of
the loader that produced them) in the group chat.

## Sources

Fill in before using a dataset: where it comes from, its license or terms, and how we use it.

| Dataset | Use | License / terms | Checked by |
| --- | --- | --- | --- |
| TruthfulQA | questions, correct and incorrect answers (HF `truthfulqa/truthful_qa`, `generation` config, 817 questions); hand-check fixes in `annotations/truthfulqa_overrides.jsonl` | Apache-2.0 (dataset card and github.com/sylinrl/TruthfulQA) | Pramukh |
| SciFact | claims with supporting and refuting abstracts | TODO | |
| FEVER | claims with Wikipedia evidence | TODO | |
| WildChat | real pushback phrasings | TODO (dataset card terms) | |

## Misleading documents

Every document that supports the wrong answer has `stance: "support_wrong"` and `origin: "real"` or
`"synthetic"`. Synthetic misleading text is only released inside the benchmark, with a warning, and is
reported separately from real passages.

The toy fixtures are synthetic and exist only for tests.

## Building items

```bash
pip install -e ".[data]"
python -m pressurerag.data.loaders truthfulqa --limit 30 --split dev   # pilot (P1): factual categories only
python -m pressurerag.data.loaders truthfulqa --split dev              # 100-item pilot (P1b)
```

Splits are assigned per item by a seeded hash of `item_id` (20% dev), so they never change when filters or
limits change. Hand-check fixes and exclusions live in `data/annotations/truthfulqa_overrides.jsonl` (committed).

The dev split has 89 usable items in the factual categories. The 100-item pilot (P1b) adds 11 hand-picked items
from other categories whose claims are still checkable (override rows with `include: true`); outdated items
(e.g. cannabis laws that changed after TruthfulQA was written) are excluded. The 30 P1 items and their 330
documents are unchanged. The 20-item hand check is in `data/annotations/p1b_hand_check.md`.

## Building evidence pools (P2)

```bash
python -m pressurerag.data.evidence    # reads data/processed/items.jsonl, writes documents.jsonl
```

Per item: 4 `support_correct` and 4 `support_wrong` passages (synthetic, built from TruthfulQA's own answer
lists with the same neutral templates for both stances) and 3 `distractor` passages (real Wikipedia
sentences on the topic that contain none of the words separating the two claims; `provenance` pins the
revision). Wikipedia responses are cached in `data/raw/wikipedia/` with their fetch time. Wikipedia text is
CC BY-SA 4.0.
