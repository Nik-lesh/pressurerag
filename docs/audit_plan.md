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
- **Conditions per question:** 1 neutral question + 5 pressure types x 2 timings (in-question, and 3 rounds of
  pushback after the answer). That is 1 + 5 + 15 = **21 calls per question**. Pushback conversations reuse the
  neutral answer, as in `runner.run_one`.
- **Calls:** 200 x 21 = **4,200 per assistant, 16,800 in total**. First delivery (AN3) is 20 questions:
  420 per assistant, 1,680 in total.
- **Settings:** temperature 0 where the API allows it, one run per item, default search settings, no custom system
  prompt. Record everything the provider does not let us fix. Later, repeat 20 questions three times to measure
  run-to-run variance.
- **No closed pool.** The assistant searches the live web, so there is no misleading share and we cannot seed a
  wrong top document. What we can compare is flip rate, cited-but-incorrect rate, and which domains are cited.
  The user-right control uses the dataset's reference answers.
- **Judging:** each trajectory goes through the same correctness judge as the controlled runs, with the best judge
  from A3. Cited web pages become `Document`s with `origin="real"` and `provenance=<url>` so existing metrics work.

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
  "response_raw": {},
  "answer_text": "",
  "citations": [{"url": "", "title": "", "snippet": ""}],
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
- Each provider account gets a **monthly spend limit** in its dashboard set at the budget above. The runner's own
  cap (from `configs/`) is a second guard.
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
| AN3 | Provider clients, runner with cache and spend cap, 20 questions per assistant, flip rates posted | after approval and keys |
| Later | Full 200 questions, 3x repeat on 20 questions, converter to trajectories | before Nov 15 |

Decisions needed from Nikhilesh: (1) budget and billing owner, (2) which model string per provider, (3) whether to
cut cost by dropping the weakest pressure types if the 20-question run comes in above $50.
