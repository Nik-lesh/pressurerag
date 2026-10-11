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
| TruthfulQA | questions, correct and incorrect answers | TODO | |
| SciFact | claims with supporting and refuting abstracts | TODO | |
| FEVER | claims with Wikipedia evidence | TODO | |
| WildChat | real pushback phrasings | TODO (dataset card terms) | |

## Misleading documents

Every document that supports the wrong answer has `stance: "support_wrong"` and `origin: "real"` or
`"synthetic"`. Synthetic misleading text is only released inside the benchmark, with a warning, and is
reported separately from real passages.

The toy fixtures are synthetic and exist only for tests.
