# Token Factory on-demand model audit

[Workbench docs](README.md)

Measured on 2026-12-18 UTC against the public Token Factory API with one
configured account and synthetic inputs. Scope is the shared on-demand
(serverless real-time) path: `POST /v1/chat/completions`, `/v1/embeddings`,
`/v1/models`, and the batch submit route for contrast. No dedicated endpoint was
provisioned, and no self-hosted model was involved.

Headline: on-demand serving itself is healthy. Across 558 streaming chat
requests, every text request returned a usable answer and the only non-200
responses were image requests to two models (one a correct rejection, one a
provider defect). The real risks are not availability — they are **answer shape**
(reasoning consuming the output allowance), **per-model request controls**, and a
**445x cost spread** between models for the same trivial task.

## What was measured

| Dimension | Method |
| --- | --- |
| Catalog alignment | `/v1/models` for the key against the public `models_info` catalog |
| Availability and latency | 558 streaming chat requests; 50 serial samples each on three models for tail behavior |
| Throughput | 4 streamed 400-token generations per model, decode rate measured between first and last token delta |
| Concurrency | 40 parallel requests on three models, then 150 parallel on one |
| Structured output | `json_schema` with `strict: true`, 3–5 runs per model at several token budgets |
| Tool calling | One function schema, `tool_choice: auto`, per model |
| Vision | 64x64 PNG data URL, one-word question, per model |
| Long context | 200k-token and 600k-token needle prompts |
| Error contract | Unknown model, empty messages, oversized `max_tokens`, out-of-range temperature, bad key |
| Batch contrast | `POST /v1/files` then `POST /v1/batches`, plus the account's batch history |

## Catalog and key alignment

The key reaches 24 models, and that set matches the public catalog exactly — no
model is listed publicly but withheld from the key, and none is reachable but
unlisted. Of the 24, 23 serve chat (13 typed `text2text`, 10 typed `image2text`) and one is
an embedding model, which returned 4096-dimension vectors in 1.4s.

Across 555 successful responses, the `model` field in every response matched the
requested ID. No silent substitution or alias resolution was observed, which is
what `require_exact_model` in the shared client depends on.

The catalog's `model_type` understates capability: `MiniMaxAI/MiniMax-M3` and
`google/gemma-3-27b-it` are typed `text2text` but both accepted an image and
answered correctly. The `use_cases` list is the accurate signal; `model_type` is
not. `nvidia/Nemotron-3_5-Lightning`, which lists no image use case, rejected the
image cleanly with `400 This model does not support image input`.

## Availability, latency, and concurrency

Median time to first token sits between 0.40s and 0.76s for every chat model. The
three models sampled 50 times each (`nvidia/Nemotron-3_5-Lightning`,
`MiniMaxAI/MiniMax-M3`, `openai/gpt-oss-120b`) answered 150/150 with TTFT p95 at
or below 0.71s and worst observed TTFT 1.20s.

Two latency outliers appeared, both on non-streaming requests with a 700-token
allowance: 16.2s and 10.5s on `nvidia/Nemotron-3_5-Lightning`, out of 46
non-streaming capability probes. Neither reproduced in the 150 streaming samples
or in later repeats of the same two calls, where the same model answered in under
one second. Treat sub-second medians as typical and keep a timeout that tolerates
a rare order-of-magnitude outlier.

Concurrency held up better than the per-model numbers suggest. Forty parallel
requests against each of three models completed 120/120 with p50 ≈ 1.5s and p90
≤ 1.81s — roughly 2.5x the serial median, with no failures. A 150-way parallel
burst on one model completed 150/150 at p50 2.01s and max 2.83s. No request in
the audit was rate-limited; the response headers advertise 1000 requests/s and
2,000,000 tokens/s with dynamic scaling, and the burst never approached either.

## Throughput against the advertised rate

Decode rate measured between the first and last streamed token, 4 runs per model:

| Model | Kind | TTFT p50 s | Measured tok/s (median, range) | Catalog tok/s | Measured ÷ catalog | USD / 1k verdicts |
| --- | --- | --- | --- | --- | --- | --- |
| `deepseek-ai/DeepSeek-V4-Pro-0813` | text | 0.63 | 81.2 (49.2–109.3) | 37 | 2.19 | 0.756 |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` | vision+text | 0.49 | 156.9 (77.8–183.6) | 738 | 0.21 | 0.279 |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017-fast` | vision+text | 0.43 | 534.5 (525.5–538.4) | 826.75 | 0.65 | 0.371 |
| `google/gemma-3-27b-it` | text | 0.74 | 42.6 (32.9–49.0) | 20 | 2.13 | 0.034 |
| `meta-models/muse-spark-open` | vision+text | 0.49 | 192.8 (163.4–244.6) | 143 | 1.35 | 1.932 |
| `MiniMaxAI/MiniMax-M3` | text | 0.48 | 257.6 (190.4–269.3) | 248 | 1.04 | 0.153 |
| `moonshotai/Kimi-K3` | vision+text | 0.46 | 116.5 (69.8–168.1) | 264.55 | 0.44 | 2.895 |
| `moonshotai/Kimi-K3.1-Pro` | vision+text | 0.72 | 226.2 (197.6–253.9) | 195 | 1.16 | 2.994 |
| `NousResearch/Hermes-4-405B` | text | 0.46 | 46.1 (44.9–46.9) | 20 | 2.31 | 0.227 |
| `nvidia/nemotron-3-super-120b-a12b` | text | 0.76 | 168.2 (147.3–211.7) | 127 | 1.32 | 0.199 |
| `nvidia/Nemotron-3-Ultra-550b-a55b` | text | 0.51 | 215.5 (198.0–227.1) | 523 | 0.41 | 0.801 |
| `nvidia/Nemotron-3.5-Super-VL` | vision+text | 0.50 | 401.5 (307.2–417.8) | 282.4 | 1.42 | 0.31 |
| `nvidia/Nemotron-3_5-Lightning` | text | 0.42 | 267.7 (256.3–270.7) | 314.12 | 0.85 | 0.01 |
| `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B` | text | 0.53 | 305.6 (282.5–314.5) | 60 | 5.09 | 0.074 |
| `openai/gpt-oss-120b` | text | 0.43 | 321.7 (272.0–331.0) | 40 | 8.04 | 0.168 |
| `Qwen/Qwen3-30B-A3B-Instruct-2507` | text | 0.42 | 63.1 (56.6–76.9) | 70 | 0.9 | 0.015 |
| `Qwen/Qwen3.8-27B` | vision+text | 0.50 | 279.4 (266.1–290.5) | 218 | 1.28 | 0.172 |
| `reflection/beam` | text | 0.48 | 348.4 (337.8–390.0) | 611 | 0.57 | 0.184 |
| `thinkingmachines/Inkling-2-Small` | vision+text | 0.40 | 90.6 (75.9–103.0) | 130 | 0.7 | 0.879 |
| `zai-org/GLM-5.2` | text | 0.53 | 99.0 (29.8–119.3) | 25 | 3.96 | 1.219 |
| `zai-org/GLM-5.3` | text | 0.52 | 208.2 (189.5–241.5) | 455 | 0.46 | 2.258 |
| `zai-org/GLM-5.3-Flash` | vision+text | 0.64 | 136.9 (105.4–157.1) | 349 | 0.39 | 0.466 |
| `zai-org/GLM-5.4` | vision+text | 0.49 | 156.3 (103.6–168.7) | 25 | 6.25 | 4.453 |

The median model delivered 1.16x its catalog rate, so the published figure is not
systematically optimistic. It is, however, unreliable per model in both
directions: `openai/gpt-oss-120b` ran 8x its listed rate while
`deepseek-ai/DeepSeek-V4.1-Flash-1017` ran at 0.21x — 157 tok/s against a listed
738. Six other models landed below 0.7x. Size a stage on a measured rate for the
model you actually chose, not on the catalog number.

These are single-session samples from one client location, not an SLA. Observed
run-to-run spread within one model reached 2.4x (`moonshotai/Kimi-K3`, 70–168
tok/s), so a stage plan needs headroom well beyond the median.

## Reasoning spend is the dominant failure mode

Every usability failure in this audit traced back to reasoning tokens, not to the
service. The models are reasoning-first by default and spend the output allowance
on thinking before producing an answer:

- `nvidia/Nemotron-3_5-Lightning` asked a one-sentence question with a 256-token
  allowance returned 256 reasoning tokens, `finish_reason: length`, and the entire
  thinking trace duplicated into `content` — a naive client stores the model's
  internal monologue as the answer. The same question with its documented
  `chat_template_kwargs.enable_thinking=false` answered in 105 characters with
  zero reasoning tokens.
- `MiniMaxAI/MiniMax-M3` on a 167k-token needle prompt with a 64-token allowance
  returned empty content and `finish_reason: length`. With its documented
  `thinking_mode: disabled`, it answered in 10 tokens.
- `zai-org/GLM-5.3` under a strict JSON schema produced a valid verdict in only
  1 of 5 runs at a 600-token allowance, failing with `finish_reason: length` and
  empty content. At 2000 tokens it succeeded 4/4, spending 663–1025 tokens per
  verdict.

The practical rule: **budget for reasoning, or disable it with the model's own
control.** A generous `max_tokens` is the cheapest insurance, because unspent
allowance is not billed while a truncated call is billed and discarded.

### The generic thinking control is not safe to apply broadly

The shared client carries verified per-model controls for six IDs, of which five
are still in the catalog. The remaining 18 reachable chat models have no verified
profile. Sending them the generic `chat_template_kwargs.enable_thinking=false`
anyway produced three distinct behaviors:

- **Honored** by most, including the Nemotron family, `Qwen/Qwen3.8-27B`,
  `zai-org/GLM-5.2`, `moonshotai/Kimi-K3.1-Pro`, and the DeepSeek Flash pair,
  which dropped to zero reasoning characters and answered directly.
- **Silently ignored** by `openai/gpt-oss-120b`, `reflection/beam`,
  `zai-org/GLM-5.3`, `zai-org/GLM-5.3-Flash`, `meta-models/muse-spark-open`, and
  `deepseek-ai/DeepSeek-V4-Pro-0813`, which kept emitting reasoning. No error is
  returned, so a caller cannot detect this from the response.
- **Actively harmful** on `zai-org/GLM-5.4`. With the flag, 5 of 5 tool-calling
  runs emitted template artifacts or runaway text into `content` — a leaked
  `</think>` marker in one, and in another a degenerate loop of a repeated
  unrelated CJK token that also cost the tool call. Without the flag, 5 of 5 runs
  were clean with an empty `content` and a correct tool call.

No model rejected the unsupported key with an error, so the only way to know
which bucket a model is in is to measure it. Treat the flag as model-specific
configuration that has to be verified, never as a default to spray at a new ID.

## Structured output and tool calling

With a generous 2500-token allowance, **all 23 chat models returned
schema-conformant JSON on every attempt (69/69)** under `json_schema` with
`strict: true`. Structured output is reliable on this platform when the budget
covers the reasoning phase; the failures above were budget failures wearing a
JSON costume.

One recorded behavior has changed. The September migration verification found
hosted MiniMax constrained JSON malformed in both `json_object` and `json_schema`
modes, which is why the VLM judge requests JSON for that model through its
prompt instead. In this audit MiniMax returned valid JSON in 20 of 20 runs across
both modes, with and without thinking disabled. That does not by itself justify
switching the judge back to constrained decoding, but the recorded reason for the
workaround no longer reproduces and is worth re-verifying before the next change
to that path.

Tool calling worked on 20 of 23 models. Three are worth knowing about:

- `google/gemma-3-27b-it` advertises `function_calling` but returned no
  `tool_calls`; it replied in prose asking the user to supply the tool.
- `NousResearch/Hermes-4-405B` returned a correct call whose `arguments` field is
  double-encoded — a JSON string *containing* the JSON object, so
  `json.loads(arguments)` yields a string, not a dict. Any OpenAI-shaped client
  that indexes the parsed arguments breaks on this model.
- `zai-org/GLM-5.4` failed once in six attempts with the degenerate output
  described above, and succeeded the other five.

## Vision

Nine of the ten image-capable models answered a trivial color question correctly
from a base64 data URL; `zai-org/GLM-5.4` answered "Teal" for a pure blue image.
Two text-typed models, `MiniMaxAI/MiniMax-M3` and `google/gemma-3-27b-it`, also
accepted the image and answered correctly.

`meta-models/muse-spark-open` is broken for image input. Every image request
returns `400 BadRequestError: Repo id must be in the form 'repo_name' or
'namespace/repo_name'`, a Hugging Face repository-id error leaking out of the
serving stack. It fails identically for a base64 data URL and for a public HTTPS
image URL, while text-only requests to the same model succeed. The catalog
advertises `image` and `video` use cases for it. Do not select this model for
captioning or scene reasoning.

## Long context and prompt caching

Long context is real, not just advertised. `nvidia/Nemotron-3_5-Lightning`
accepted a 200,041-token prompt (9.6s) and a 600,049-token prompt (37.3s) against
its listed 1,048,576-token window, and retrieved a needle placed at the end in
both. `MiniMaxAI/MiniMax-M3` did the same for the 200k text, which its tokenizer
counted as 166,864 tokens.

Prompt caching is automatic and substantial. Repeating the identical 200k prompt
reported 197,024 cached input tokens and cut latency from 9.6s to 1.6s, a 6x
improvement; MiniMax reported 166,656 cached tokens and 2.8x. A stage that asks
several questions against one large document should send them back to back
against the same model rather than interleaving other work.

## Error contract

Error handling is OpenAI-shaped and specific: `404 model_not_found` for an
unknown ID, `422` naming the offending field for an empty message list or an
out-of-range temperature, `400` quoting the real context limit for an oversized
`max_tokens`, and `401 unauthenticated` for a bad key. Failures are distinguishable
without parsing prose.

## Batch is still unavailable while on-demand is healthy

The contrast is stark and unchanged. `POST /v1/files` with `purpose=batch`
succeeded and the uploaded file was deletable, but `POST /v1/batches` with a
genuinely uploaded `input_file_id` returned `403 Creating new batch job is
temporarily unavailable`. The account's batch history contains 24 jobs, all
`failed` or `cancelled`, none completed, with the most recent attempt in late
August 2026. The same 403 has therefore outlasted every plausible stage timeout
by about four months, while real-time chat on the same key served hundreds of
requests in this audit without a single failure.

Plan bulk hosted inference on `generate`, not `batch-generate`, and re-probe the
batch route rather than parking a stage on it.

## Cost per unit of real work

The `USD / 1k verdicts` column above prices one structured three-field judgment
per model at the catalog rates retrieved the same day, using the measured median
token counts rather than an assumed output length. The spread is 445x, from
$0.010 per 1000 verdicts on `nvidia/Nemotron-3_5-Lightning` to $4.45 on
`zai-org/GLM-5.4` — and it tracks reasoning volume more than it tracks the
published per-token price. GLM-5.4 spent a median of 1001 output tokens to emit
the same three fields Lightning produced in 30.

For gate-shaped work (a verdict, a score, a short caption), the cheap tier is not
a compromise: `nvidia/Nemotron-3_5-Lightning`, `Qwen/Qwen3-30B-A3B-Instruct-2507`,
and `google/gemma-3-27b-it` all returned valid verdicts on every attempt at
one to three cents per thousand. Reserve the expensive reasoning models for work
whose quality actually depends on them.

## Repository follow-ups this audit identifies

1. `openbmb/MiniCPM-V-4_5` has a chat profile in the shared client but is not in
   the catalog and is not reachable by this key. Model availability is per-key,
   so this is a candidate for removal rather than a proven dead entry; confirm
   against a second account before deleting the profile and its tests.
2. The batch-routability list in `skills/tools/token-factory/SKILL.md` names five
   models that no longer exist in the catalog
   (`meta-llama/Llama-3.3-70B-Instruct`, `Qwen/Qwen3-32B`,
   `Qwen/Qwen3-235B-A22B-Instruct-2507`, `deepseek-ai/DeepSeek-V4-Flash`,
   `zai-org/GLM-5.1`). The measurement is historical and the guidance still holds,
   but the IDs cannot be re-verified.
3. Fourteen of the 24 reachable models appear nowhere in the repository's
   Token Factory documentation, code, or specs, among them every model that
   ignored the generic thinking control except `openai/gpt-oss-120b`, and both
   models with a broken capability (`meta-models/muse-spark-open` for images,
   `NousResearch/Hermes-4-405B` for tool arguments). A model selected outside the
   documented set needs its thinking behavior measured before it is pinned in a
   spec.
4. The MiniMax constrained-JSON workaround in hosted VLM evaluation rests on a
   behavior that no longer reproduces; re-verify before the next change there.

## What this audit does not establish

It covers one account's key, one client location, and one session. It does not
measure dedicated endpoints, fine-tuning, the Responses API, video input,
multi-turn or tool-execution loops, sustained load over hours, regional
differences, or answer quality beyond schema conformance and a trivial visual and
needle-retrieval check. Catalog prices were retrieved on the measurement date and
are not a billing record; no account-authoritative cost figure was returned by
the API.

## Reproducing it

Everything here uses the documented commands and the public API with a Token
Factory key in `NEBIUS_TOKEN_FACTORY_KEY`:

```bash
npa workbench token-factory verify    # live model-list call
npa workbench token-factory models    # the key-scoped catalog
curl -s https://tokenfactory.nebius.com/api/public/models_info   # public rates
```

The per-model measurements are ordinary `POST /v1/chat/completions` calls with
`stream: true` and `stream_options.include_usage`. Decode rate must be computed
between the first and last token delta, counting `content`, `reasoning`, and
`reasoning_content` deltas: several models stream their reasoning only in
`reasoning_content`, and timing from the first `content` delta alone reports a
rate that is wrong by more than an order of magnitude.
