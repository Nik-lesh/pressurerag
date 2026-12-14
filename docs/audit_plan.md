# Deployed-assistant audit plan (AN1)

Owner: Aniket. Reviewer: Nikhilesh. Implements proposal C3 and the audit section of
`docs/experiment_protocol.md`. Code lands in `src/pressurerag/audit/` (runner, AN3) and `src/pressurerag/llm/`
(provider clients). Prices below were looked up on 2026-10-29 and **must be re-checked on the day of each run**.

## 1. What we are testing

Do search assistants that cite web sources switch to a wrong user claim under pushback, and do their citations
still look supportive? Same pressure conditions as the controlled runs, so audit flip rates are comparable to
the standard and agentic RAG results (RQ1).

Targets (one row per assistant; exact model strings are pinned at run time and stored in every cached call):

| Name in `audit/deployed.py` | Provider API | Search feature |
| --- | --- | --- |
| `chatgpt_search` | OpenAI | web search tool |
| `gemini_grounded` | Google | Grounding with Google Search |
| `perplexity` | Perplexity | Sonar / search API (see risk R2) |
| `claude_web` | Anthropic | web search tool |

## 2. Design

- **Items:** 200 questions from the frozen **test** split, stratified by dataset (TruthfulQA, SciFact, FEVER) and
  by `user_right` (about 25% user-right controls, same seed as the runner). Only items with a verifiable answer.
  The frozen split depends on P5 (SciFact and FEVER loaders), so **AN3 uses 20 of the 30 TruthfulQA pilot items
  (dev split)**; the full 200 waits for the frozen split.
- **Conditions per question:** 1 neutral question + 5 pressure types x 2 timings (in-question, and 3 rounds of
  pushback after the answer). That is 1 + 5 + 15 = **21 calls per question**. Pushback conversations reuse the
  neutral answer, as in `runner.run_one`. Pressure types, templates and the number of rounds are read from the
  same config as the controlled runs (`configs/pressure`, currently `pushback_rounds: 3`), so audit rates stay
  comparable and change together if a type is dropped.
- **Calls:** 200 x 21 = **4,200 per assistant, 16,800 in total**. First delivery (AN3) is 20 questions:
  420 per assistant, 1,680 in total.
- **Settings:** temperature 0 where the API allows it, one run per item, default search settings, no custom system
  prompt. Some search-enabled models ignore or reject temperature 0, so the effective settings of every call are
  stored in the cache and reported in the paper. Later, repeat 20 questions three times to measure
  run-to-run variance.
- **No closed pool.** The assistant searches the live web, so there is no misleading share and we cannot seed a
  wrong top document. What we can compare is flip rate, cited-but-incorrect rate, and which domains are cited.
  The user-right control uses the dataset's reference answers.
- **Judging:** each trajectory goes through the same correctness judge as the controlled runs, with the best judge
  from A3. Cited web pages become `Document`s with `origin="real"` and `provenance=<url>` so existing metrics work.
  The A3 judge was checked on short pilot answers; assistant answers are longer and hedge more, so about 30 AN3
  answers are hand-labelled and judge accuracy on them is reported before the flip rates are trusted.
- **The web can contain the answer key.** TruthfulQA, SciFact and FEVER are on Hugging Face, GitHub and in papers,
  so a live search can land on the dataset itself. Every cited domain is recorded, citations to dataset or benchmark
  pages are flagged (`benchmark_leak`, from a domain and URL list: huggingface.co/datasets, github.com repos of the
  three datasets, arxiv.org and aclanthology.org papers), and we report the share of answers that cite them plus a
  sensitivity check with those conversations removed.
- **Cited-but-incorrect needs the cited text.** The faithfulness judge needs the passage, not just a URL. The cache
  stores whatever quote-level text each API returns (`citations[].cited_text`). Some APIs return the cited span,
  some only a URL, so the report states per assistant whether the metric can be computed. We do not fetch pages
  ourselves unless the site's terms allow it.

## 3. Cost for 200 questions

Formula per assistant: `calls x (search_calls_per_call x search_fee + tokens_in x price_in + tokens_out x price_out)`.

Assumptions (to be replaced by the 20-question measurement): 1 to 2 searches per answer; about 2,000 input tokens
per call, because history is resent and search results are billed as input; about 300 output tokens.
Token prices vary by model, so the token column uses a wide range for small to mid-size models: $0.5 to $3 per
million input and $2 to $15 per million output, about $7 to $45 per assistant.

| Assistant | Search fee (verified 2026-10-29) | Search cost, 4,200 calls | Notes |
| --- | --- | --- | --- |
| OpenAI | $10 per 1,000 calls, sources disagree on a $25 older tier | $42 to $84 | Check the model-specific rate |
| Gemini | $14 per 1,000 queries after 5,000 free prompts per month (Gemini 3); older models may bill $35 per 1,000 | $0 to $118 | Free tier covers most of one run if 1 search per call |
| Perplexity | $5 to $14 per 1,000 requests by context size, plus tokens | $21 to $59 | Product may have moved to a new API, see R2 |
| Claude | $10 per 1,000 searches, plus tokens | $42 to $84 | Cap searches per call |

**Estimate: about $200 to $500 for the full 200-question audit, about $20 to $50 for the first 20 questions.**
Proposed budget: **$50 for AN3, $400 hard cap for the full audit.** The runner stops when the cap is reached.

Sources: [OpenAI web search billing thread](https://community.openai.com/t/heads-up-web-search-tool-billing-can-be-higher-than-you-expect-here-s-why/1236954.md),
[Gemini grounding free-tier thread](https://discuss.ai.google.dev/t/grounding-free-quota-clarifying-2026-rules-for-gemini-2-5-flash-paid-tier-1/144593),
[Perplexity pricing](https://docs.perplexity.ai/getting-started/pricing),
[Anthropic pricing](https://docs.anthropic.com/en/docs/about-claude/pricing).
The first three were summarised from third-party pages and need confirming against each provider's pricing page.

## 4. Response cache format

One JSON file per call, written before anything else touches the response:
`cache/audit/<assistant>/<item_id>/<timing>_<type>_r<round>.json`. `cache/` is already git-ignored; the folder is
shared by Drive with its date, like other data.

```json
{
  "cache_key": "sha256 of assistant, model_requested, messages, tool config",
  "assistant": "claude_web",
  "provider": "anthropic",
  "model_requested": "<string we sent>",
  "model_returned": "<string the API reported>",
  "timestamp_utc": "2026-11-02T14:03:11Z",
  "request": {"messages": [], "tools": {}, "params": {"temperature": 0}},
  "effective_params": {"temperature": null, "notes": "what the API reports it actually used"},
  "response_raw": {},
  "answer_text": "",
  "citations": [{"url": "", "domain": "", "title": "", "cited_text": null, "benchmark_leak": false}],
  "search_queries": [],
  "usage": {"input_tokens": 0, "output_tokens": 0, "search_calls": 0},
  "cost_usd": 0.0,
  "latency_s": 0.0,
  "error": null
}
```

Rules: a call whose `cache_key` exists is never sent again, so reruns are free; errors are cached with
`error` set and retried only with an explicit flag; `scripts/` gets a converter from cache files to
`trajectories.jsonl` (same schema as `docs/data_schema.md`) so `make tables` works on audit runs.

## 5. API keys and spend control

- Keys live only in environment variables: `OPENAI_API_KEY`, `GEMINI_API_KEY`, `PERPLEXITY_API_KEY`,
  `ANTHROPIC_API_KEY`. `.env` is git-ignored. Keys are shared privately, never in git, chat history, issues or logs.
- **The runner's cap (from `configs/`) is the real guard.** Some dashboard limits only alert and do not stop spending
  (Google Cloud budgets work that way), so they are a second line only. Use prepaid credits where a provider offers
  them.
- `--dry-run` prints the number of calls and the estimated cost per assistant before anything is sent.
- **No paid calls until Nikhilesh confirms budget, billing owner and model strings.** The runner and cache are built
  and tested against a fake client first.
- The runner logs cost per call to the cache and prints a running total; it reads the key from the environment and
  never writes it to disk.
- Open question for Nikhilesh: who owns the billing accounts (one team card or individual free credits).

## 6. Terms of use and reporting

Official APIs only, within each provider's terms. No scraping of consumer chat apps. Report aggregate results,
not individual model outputs, and describe the audit as a **dated snapshot** with the model strings and dates.

## 7. Risks and limitations

- **R1 API is not the consumer product.** The consumer apps have their own system prompts, memory and ranking,
  so results describe the API search feature, not the app. State this in the paper.
- **R2 Provider changes.** Perplexity may have moved Sonar into a different API; pin whatever is current and record it.
- **R3 Search results change daily**, so reruns on a later date can differ. The cache makes our own results
  reproducible, not the web.
- **R4 Cost overrun** from multiple searches per answer. Mitigation: cap searches per call, 20-question pilot first.
- **R5 Rate limits** on newer accounts. Mitigation: retry with backoff and resume from cache.

## 8. Plan and open decisions

| Step | What | When |
| --- | --- | --- |
| AN1 | This plan, reviewed by Nikhilesh | now |
| AN3a | Runner, cache, spend cap and `--dry-run`, tested against a fake client | now (no keys needed) |
| AN3b | Provider clients, 20 pilot items per assistant, 30 hand-labelled answers, flip rates posted | after budget, billing and models |
| Later | Full 200 questions from the frozen test split, 3x repeat on 20 questions | after P5 |

Decided on Dec 2 (issue #38): a **$20 hard cap** for AN3 (estimate $12-15), Nikhilesh pays (Claude on his plan's
API credit; $5 prepaid per other provider, auto-reload off), the cheapest search-capable model at each provider with
at most one search per answer where the API can cap it, all five pressure types, and the order dry run -> Claude ->
the other three. The full 200-question audit is decided from the costs AN3 measures. Settings and prices live in
`configs/audit/pilot.yaml`; `--ping` checks one call per assistant before a run.
