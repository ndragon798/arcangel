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
| `ARCANGEL_SESSION_CACHE`, `ARCANGEL_SESSION_CACHE_GB` | Qwen4: a folder to save long conversations in, so they continue without being read again after a restart or a sleep, or when more are in use than fit in RAM (off by default; see [Session cache](#session-cache-on-disk)) |
| `ARCANGEL_SLEEP_IDLE_SECONDS` | free the GPU memory after this many seconds without requests; the next request loads the model again (off by default; see [Sleeping when idle](#sleeping-when-idle)) |
| `ARCANGEL_CHUNK` | prompt chunk in tokens (default: the largest that fits, 2048 on the Pro B70 and 1024 elsewhere; bigger reads prompts faster on big chips, at some VRAM) |
| `ARCANGEL_DEVICE` | which GPU to use on multi-GPU machines (default: the one with the most memory) |
| `ARCANGEL_TP`, `ARCANGEL_TP_DEVS` | **experimental**: `ARCANGEL_TP=2` splits the model across two cards (the two discrete cards with the most memory, or `ARCANGEL_TP_DEVS=0,1`); see [Two cards](usage.md#two-cards-experimental) |
| `ARCANGEL_DEVICES` | **experimental**, Qwen4: one engine on each listed card (e.g. `1,0`, the main card first), two requests at once, one copy of the experts in RAM; `ARCANGEL_CTX` / `ARCANGEL_KV_BITS` take one value or one a card; see [Two cards, two requests at once](#two-cards-two-requests-at-once-experimental-qwen4) |

## Sleeping when idle

`ARCANGEL_SLEEP_IDLE_SECONDS=600` (`--sleep-idle-seconds 600`), like llama.cpp's `--sleep-idle-seconds`: after ten
minutes without a chat completion the server closes its engines. The model, the K/V cache and the draft models leave
the card, and with an offload setup or several cards the experts' pinned copy leaves RAM too. The server keeps
listening. The next chat completion loads the model again before it starts. That takes about as long as the
service's start (the model file is usually still in the page cache), so that answer starts later. The prompt cache
and stashed conversations are gone, so its prompt is read in full.

`/health`, `/stats`, `/metrics`, `/v1/models` and `/tokenize` answer while asleep without waking it, and do not count
as activity. If the model cannot be loaded again, for example because another program now uses the card's memory,
the request gets a 503 and the server stays asleep. The next request tries again. `/stats` has `"sleeping": true`, and
`/metrics` has `arcangel_sleeping`, `arcangel_sleeps_total`, `arcangel_wakes_total` and `arcangel_wake_seconds`.

## Session cache on disk

Qwen4. Set `ARCANGEL_SESSION_CACHE=/some/private/folder` (`--session-cache`) and the server saves the engine state of
long conversations: their K/V cache, the attention indexer's keys and the model's recurrent state, about 13.4 KB a
token with 8-bit K/V, so a 200k-token conversation takes ~2.7 GB. A conversation then continues from the files
instead of being read again (minutes at long context):

- after a restart of the server or the container,
- after a sleep (`ARCANGEL_SLEEP_IDLE_SECONDS`),
- when you come back to one of several conversations (the RAM stash keeps six copies, the last two of each),
- when a conversation's last part changes (an edit, or an agent that rewrites its last turn) and one of its
  last two saves ends before the change.

It saves a conversation when the server switches away from it, before a sleep, on a clean stop (SIGTERM: give
Docker time, e.g. `stop_grace_period: 60s`), and every 16k new tokens (`ARCANGEL_SESSION_CHECKPOINT_TOKENS`) in case
of a crash. A save only appends what is new since the last one. Only conversations of 20,000+ tokens are saved
(`ARCANGEL_SESSION_CACHE_MIN_TOKENS`), and a second version of a saved conversation (an agent's fork for a summary,
say) only once it has 16,384 tokens of its own. `ARCANGEL_SESSION_CACHE_GB` (default 50) caps the folder, and the least
recently used conversations go first.

The files are your conversations (token ids decode back to the text): the folder is created private (0700); delete it
to clear them. Saved conversations are used only by the same model file, K/V setting and engine build: anything else
is deleted at start. In Docker, mount a writable folder owned by uid 10001 and point the variable at it:

```yaml
    environment:
      - ARCANGEL_SESSION_CACHE=/cache
    volumes:
      - /home/me/arcangel-cache:/cache   # mkdir, then: sudo chown 10001:10001 /home/me/arcangel-cache
    stop_grace_period: 60s
```

If the server cannot write there (e.g. Docker created the folder as root), it says so once at start
(`cache: session cache: OFF: ... chown 10001:10001 ...`) and runs without the cache.

Logs: `cache: saved a conversation to disk (...)`, `cache: loaded a conversation from disk (...)`, `cache: evicted
...`. Metrics: see [Monitoring](#monitoring) (`session_cache_*`, and `prompt_reused_tokens_total{source="disk"}` for
the prompt tokens it saved reading).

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

All names start with `arcangel_`. With several cards (`ARCANGEL_DEVICES`) every per-request metric and every engine
gauge also carries `device`, the card that ran the request (its `ARCANGEL_DEVICE` number), so a dashboard can show
each card on its own (`sum by (device) (...)`); `queue_wait_seconds`, `requests_waiting` and `http_requests_total`
are the cards' together. With one engine the label is there only when `ARCANGEL_DEVICE` is set.

| Metric | What it counts |
|---|---|
| `requests_total{finish}` | chat completions, by `stop`, `length`, `tool_calls`, `cancelled` (client went away), `error` |
| `prompt_tokens_total`, `prompt_tokens_processed_total` | prompt tokens, and those the engine actually ran (the rest came from the cache) |
| `completion_tokens_total` | tokens generated |
| `prompt_seconds_total`, `generation_seconds_total` | time in prefill and in decode |
| `spec_checks_total`, `spec_drafted_tokens_total`, `spec_accepted_tokens_total` | speculative decoding |
| `http_requests_total{method,path,code}` | every HTTP response (`method` is `GET`, `POST` or `other`, unknown paths are `other`) |
| `queue_wait_seconds`, `time_to_first_token_seconds`, `prompt_seconds`, `request_duration_seconds` | histograms, per chat completion; one request runs at a time on a card, so the others wait in the queue |
| `generation_tokens_per_second`, `prefill_tokens_per_second` | histograms of each request's speed |
| `prompt_tokens`, `completion_tokens` | histograms of request sizes |
| `requests_running`, `requests_waiting` | gauges: the request generating now on each card (0 or 1) and those queued |
| `context_used_tokens`, `context_size_tokens`, `stashed_conversations`, `kv_cache_bits` | gauges: each card's engine state |
| `prompt_reused_tokens_total{source}` | prompt tokens not read again, by where their state came from: `live` (the card held it), `stash` (RAM), `disk` (session cache); with the prefill speed, the time each cache saves |
| `prompt_reread_tokens_total` | prompt tokens read again although the card or a stash held them, per card: the prompt changed before the point their state was kept at (the state cannot be rewound) |
| `card_up`, `card_losses_total`, `card_reopens_total` | several cards: whether each serves now, times the driver lost it, times it was opened again |
| `stash_bytes`, `stash_budget_bytes`, `stashes_total`, `stash_restores_total`, `stash_drops_total{reason}`, `stash_restore_seconds` | RAM stashes, per card: RAM in use against `ARCANGEL_STASH_RAM_GB`, conversations stashed and switched back to, and those dropped (`outdated`: an older copy of a conversation stashed again twice since, harmless; `budget`: raise `ARCANGEL_STASH_RAM_GB`; `count`: six a card) |
| `session_cache_bytes`, `session_cache_entries`, `session_cache_saves_total`, `session_cache_written_bytes_total`, `session_cache_save_seconds`, `session_cache_hits_total`, `session_cache_misses_total`, `session_cache_load_seconds`, `session_cache_evictions_total`, `session_cache_errors_total{op}` | `ARCANGEL_SESSION_CACHE`: what it holds, saves (bytes written: SSD wear) and their times, loads and long prompts nothing held, conversations evicted for the budget, failed saves and loads |
| `sleeping`, `sleeps_total`, `wakes_total`, `wake_seconds` | `ARCANGEL_SLEEP_IDLE_SECONDS`: 1 while the engines are closed, the closes and reloads, a histogram of reload times |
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
  re-reading the prompt, and stashes up to six copies of others in system RAM, so an agent's side requests (titles,
  summaries) do not cost a full re-read. With Qwen4 a stash includes the last reply (from 128 tokens), so the next
  turn reads only what is new.
- **It never spills.** The engine refuses to start rather than overflow into system RAM unexpectedly. If it
  reports too little free VRAM, close other GPU programs or lower the context. A desktop on the same card uses
  0.8-1.2 GB on a B580, and that amount moves around.
- **DSpark** is an optional draft model:
  `ARCANGEL_SPEC=/path/to/dspark-Inkling-2-Mini-Q8_0.gguf` (the current file from Unsloth's repository; the
  `_Old` one does not work). It helps on Lunar Lake and is slower than copy drafting on discrete cards.
  With offloading, copy drafting and DFlash2 work too (DSpark does not).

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

## Two cards, two requests at once (experimental, Qwen4)

`ARCANGEL_DEVICES=1,0` (`--devices 1,0`) runs one Qwen4 engine on each listed card in one server process. Each card
has its own context length, K/V cache, hot-expert cache and conversations, and two requests run at the same time,
one on each card. All the engines read one pinned copy of the experts in host RAM and one mapping of the n-gram table,
so the second card costs only its own VRAM weights: two separate servers would each pin their own copy of the experts.

```bash
# ~/.config/arcangel/arcangel.env: the B50 (device 1) first, the B580 (device 0) second
ARCANGEL_DEVICES=1,0
ARCANGEL_CTX=262144,98304   # one for all, or one a card
ARCANGEL_KV_BITS=8
```

A request goes to the card that holds the most of its prompt (its conversation, live or stashed), else to an empty
card, else to the least recently used one; the first card listed wins ties, so list the main card first. A prompt
too long for a card waits for one it fits. `GET /stats` lists the cards under `cards` (its top-level `n_ctx`,
`ctx_used` and `kv_bits` are those of the card that finished a request last); the request log lines name the device.
The stash RAM (`ARCANGEL_STASH_RAM_GB`) is per card (default: a quarter of RAM split between them).
`ARCANGEL_DEVICE` numbering: `sycl-ls` lists the Level Zero GPUs in order. Not with `ARCANGEL_TP` (which splits one
engine over two cards) or the Inkling drafters.

Measured with Qwen4-35B-A3B UD-Q2_K_XL on an Arc Pro B50 (256k context) and an Arc B580 (96k), 8-bit K/V cache,
copy drafting: two separate servers held 26.6 GiB of host RAM once loaded (27.2 GiB after a few requests on each
card); one server with `ARCANGEL_DEVICES=1,0` held 13.6 GiB (14.0 GiB), at the same decode speed on each card
(B50 67-84 tok/s, B580 84-97 tok/s, two requests at once).

**When a card is lost.** The GPU driver sometimes loses a card (a hang or a fault: `UR_RESULT_ERROR_DEVICE_LOST`), and a
process that lost one cannot use it again. So each card's engine runs in a process of its own. When its card is lost,
the process crashes, or a call never returns, only that process is ended and replaced:

- the other cards go on undisturbed, and new requests go to them meanwhile;
- a request the lost card was running starts over on another card if nothing of its answer had been sent yet, else the
  client gets an error; a prompt no other card fits waits up to two minutes for the card to come back;
- the card's live conversation and its RAM stashes are gone; what the session cache saved comes back from disk;
- a card lost again within the hour is opened again after 30 s, then 2 min, then 10 min.

The log has a `card:` line for each step; metrics: `arcangel_card_up`, `arcangel_card_losses_total`,
`arcangel_card_reopens_total`. The processes share one copy of the experts through shared memory.
`ARCANGEL_CARD_PROCESSES=0` runs every card in the server's own process, as before.

**Saved conversations and engine updates.** The session cache only uses conversations saved by the same engine library,
and deletes others at start. When an update is known to compute the same, `ARCANGEL_SESSION_CACHE_ALSO=<sha256 of the
earlier libinkling.so>` keeps the ones it saved (needed for one start; they are marked as the new library's).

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
