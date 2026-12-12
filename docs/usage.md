# Using ArcAngel

```
systemctl --user start arcangel        # or, in the foreground: server/run.sh
systemctl --user stop arcangel         # frees the GPU memory
journalctl --user -u arcangel -f       # logs
```

The API is at `http://127.0.0.1:8082/v1` with the model name `inkling-2-mini`. It has no authentication, so it
listens on localhost only. `GET /stats` gives running totals: requests, tokens, tok/s, the last answer's
timings and how much of the context is in use. `GET /metrics` gives the same and more for Prometheus (see
[Monitoring](#monitoring)).

## Settings

`~/.config/arcangel/arcangel.env` (written by the installer; restart the service after editing it):

| Setting | What it does |
|---|---|
| `ARCANGEL_MODEL`, `ARCANGEL_CTX`, `ARCANGEL_KV_BITS` | the model file, context length and K/V cache precision (4 or 8) |
| `ARCANGEL_PORT` | API port (default 8082) |
| `ARCANGEL_METRICS_PORT`, `ARCANGEL_METRICS_HOST` | a second listener that serves only Prometheus `/metrics` and `/health` (off by default; see [Monitoring](#monitoring)) |
| `ARCANGEL_REASONING` | default reasoning effort: `low` (the model's own default, `high`, is slow); requests can pass `reasoning_effort` |
| `ARCANGEL_OFFLOAD` | offload setup: the layers whose experts stay in RAM |
| `ARCANGEL_SPEC`, `ARCANGEL_SPEC_K` | speculative decoding: `copy` (the default) or the path of a DSpark GGUF; guesses per step (default 3) |
| `ARCANGEL_OFFLOAD_SPEC` | `0` turns speculative decoding off in the offload setups (on by default) |
| `ARCANGEL_DFLASH2` | the DFlash2 draft model's folder (default: the installer's, `~/.local/share/arcangel/dflash2`, when it is there); `off` turns it off |
| `ARCANGEL_GPU_SAMPLE` | `0` samples on the CPU (Python) instead of the GPU; the GPU is used for requests without `top_p` / `top_k` |
| `ARCANGEL_EXPERT_CACHE_MB` | offload setup: VRAM for the cache of frequently used experts (default: what is free) |
| `ARCANGEL_STASH_RAM_GB` | RAM for stashed conversations (default: a quarter of RAM) |
| `ARCANGEL_CHUNK` | prompt chunk in tokens (default: the largest that fits, 2048 on the Pro B70 and 1024 elsewhere; bigger reads prompts faster on big chips, at some VRAM) |
| `ARCANGEL_PARALLEL` | **experimental**: requests served at the same time (default 1); see [Several requests at once](usage.md#several-requests-at-once-experimental) |
| `ARCANGEL_DEVICE` | which GPU to use on multi-GPU machines (default: the one with the most memory) |
| `ARCANGEL_TP`, `ARCANGEL_TP_DEVS` | **experimental**: `ARCANGEL_TP=2` splits the model across two cards (the two discrete cards with the most memory, or `ARCANGEL_TP_DEVS=0,1`); see [Two cards](usage.md#two-cards-experimental) |

## Monitoring

`GET /metrics` serves Prometheus metrics on the API port. The API listens on localhost and has no authentication, so
for a Prometheus on another machine, set `ARCANGEL_METRICS_PORT` (or `--metrics-port`). It opens a second listener
that serves only `/metrics` and `/health`, and you can publish that one on the network while the API stays local
(in Docker: add the port to `ports:`; `ARCANGEL_METRICS_HOST` / `--metrics-host` picks its address).

```yaml
scrape_configs:
  - job_name: arcangel
    static_configs:
      - targets: ["arcangel-host:9464"]   # ARCANGEL_METRICS_PORT=9464
```

All names start with `arcangel_`:

| Metric | What it counts |
|---|---|
| `requests_total{finish}` | chat completions, by `stop`, `length`, `tool_calls`, `cancelled` (client went away), `error` |
| `prompt_tokens_total`, `prompt_tokens_processed_total` | prompt tokens, and those the engine actually ran (the rest came from the cache) |
| `completion_tokens_total` | tokens generated |
| `prompt_seconds_total`, `generation_seconds_total` | time in prefill and in decode |
| `spec_checks_total`, `spec_drafted_tokens_total`, `spec_accepted_tokens_total` | speculative decoding |
| `http_requests_total{method,path,code}` | every HTTP response (`method` is `GET`, `POST` or `other`, unknown paths are `other`) |
| `queue_wait_seconds`, `time_to_first_token_seconds`, `prompt_seconds`, `request_duration_seconds` | histograms, per chat completion; one request runs at a time, so the others wait in the queue |
| `generation_tokens_per_second`, `prefill_tokens_per_second` | histograms of each request's speed |
| `prompt_tokens`, `completion_tokens` | histograms of request sizes |
| `requests_running`, `requests_waiting` | gauges: the request generating now (0 or 1) and those queued behind it |
| `context_used_tokens`, `context_size_tokens`, `stashed_conversations`, `kv_cache_bits` | gauges: engine state |
| `build_info{version,model}`, `last_request_timestamp_seconds`, `process_start_time_seconds` | the running server (the last without the prefix) |

Useful queries:

```promql
# decode speed (tok/s) and output throughput (tok/s of wall time)
rate(arcangel_completion_tokens_total[5m]) / rate(arcangel_generation_seconds_total[5m])
rate(arcangel_completion_tokens_total[5m])
# prefill speed and prompt-cache hit rate
rate(arcangel_prompt_tokens_processed_total[5m]) / rate(arcangel_prompt_seconds_total[5m])
1 - rate(arcangel_prompt_tokens_processed_total[5m]) / rate(arcangel_prompt_tokens_total[5m])
# p95 time to first token, and speculative decoding's acceptance rate
histogram_quantile(0.95, sum by (le) (rate(arcangel_time_to_first_token_seconds_bucket[5m])))
rate(arcangel_spec_accepted_tokens_total[5m]) / rate(arcangel_spec_drafted_tokens_total[5m])
# share of time the engine is busy
rate(arcangel_prompt_seconds_total[5m]) + rate(arcangel_generation_seconds_total[5m])
```

## Good to know

- **Conversations are cached.** The server keeps the current conversation on the GPU and continues it without
  re-reading the prompt, and stashes up to two more in system RAM, so an agent's side requests (titles,
  summaries) do not cost a full re-read.
- **It never spills.** The engine refuses to start rather than overflow into system RAM unexpectedly. If it
  reports too little free VRAM, close other GPU programs or lower the context. A desktop on the same card uses
  0.8-1.2 GB on a B580, and that amount moves around.
- **DSpark** is an optional draft model:
  `ARCANGEL_SPEC=/path/to/dspark-Inkling-2-Mini-Q8_0.gguf` (the current file from Unsloth's repository; the
  `_Old` one does not work). It helps on Lunar Lake and is slower than copy drafting on discrete cards.
  With offloading, copy drafting and DFlash2 work too (DSpark does not).

## Several requests at once (experimental)

`ARCANGEL_PARALLEL=4` (or `--parallel 4`) works like llama.cpp's `--parallel 4`: the context is split into four
slots of `ARCANGEL_CTX / 4` tokens. Each slot keeps its own conversation on the GPU (K/V cache, sliding-window and
recurrent state), so up to four clients (agents, a chat UI, their side requests) are served at once and none of
them re-reads its prompt because another one ran in between. A request goes back to the slot whose conversation it continues, else
to an empty slot, else to the least recently used one; a fifth request waits for a slot.

The slots take turns at the GPU one decode step (or speculative check) at a time. Long prompts are read one
prompt chunk at a time (`--prompt-slice` sets the tokens), and while a long prompt and answers in other slots both
wait, each gets about half of the GPU time, so a long prompt does not hold up the answers being written meanwhile
(Arc Pro B50, Qwen4: a short request beside a 55k-token prompt starts in 1.4 s and writes at full speed; the long
prompt takes about as long as alone). The turns are not batched together the way llama.cpp's are: the speed is shared, so
two answers written at once each go at about half the speed of one. `GET /stats` lists the slots
(`busy`, `ctx_used`).

Copy drafting and Qwen4's MTP drafts work in every slot. The DSpark and DFlash2 draft models hold one
conversation's state, so they are not loaded with `--parallel` above 1, nor is tensor parallel (`ARCANGEL_TP`)
supported with it.

## Two cards (experimental)

`ARCANGEL_TP=2` runs one model across two Xe2 cards (tensor parallel): each card holds half of every layer's
attention heads, KV cache and expert width, so each needs about half the weights and half the cache. The cards
exchange two small vectors per layer visit (96 per token for Inkling, 82 for Qwen4), each waiting for the other
through Level Zero events. Inkling: copy drafting and DFlash2 work as on one card; DSpark and expert offloading do
not. Qwen4: MTP and copy drafting work as on one card; each card keeps half of every expert in its hot-expert cache,
so it caches about twice the experts (a B580: 203 of 256 a layer instead of 86) and the CPU computes far fewer.

The installer offers it when it finds two of the same card: Inkling `./install.sh --setup dual`, with a recipe per
card in [cards.tsv](../cards.tsv) (on two B580s, UD-Q4_K_XL with a 192k context); Qwen4 `./install.sh --model qwen4
--setup q2|q4 --dual` (the one-card recipe, split). By hand:

```bash
# ~/.config/arcangel/arcangel.env
ARCANGEL_TP=2
# ARCANGEL_TP_DEVS=0,1      # the two cards, in ARCANGEL_DEVICE numbering (default: the two discrete cards with the most memory)
```

It is new. Inkling: checked with both halves on one B580 (the answers match the single-card engine's), and by a
user on two Arc Pro B70s (151 tok/s with speculative decoding, with an earlier exchange scheme). Qwen4: checked with
both halves on one B580 only (the same accuracy as one card); from one half's kernel times, two B580s should decode
~1.3x and read prompts ~1.5x as fast as one, the hyper-connection mixing, router and head being run on both cards. If you try it, please report the
server's `tensor parallel` log line, `tok/s` and any errors in an issue. `ARCANGEL_TP_P2P=0` turns off
peer-to-peer copies between the cards.

The installer adds this provider to `~/.config/opencode/opencode.json` (a backup is kept):

```json
"arcangel": {
  "npm": "@ai-sdk/openai-compatible",
  "name": "ArcAngel",
  "options": { "baseURL": "http://127.0.0.1:8082/v1" },
  "models": {
    "inkling-2-mini": {
      "name": "Inkling 2 Mini (ArcAngel, Q2_K_XL, 96k)",
      "tool_call": true, "reasoning": true,
      "limit": { "context": 98304, "output": 32768 }
    }
  }
}
```
