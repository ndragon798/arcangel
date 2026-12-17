# Session cache on disk (design)

Status: implemented, 2026-12-14. Qwen4 first; the C API is shaped so Inkling can follow.

Decisions (2026-12-14):
- The cache lives in `/home/nathan/models/arcangel-cache`, with a 50 GB budget.
- Any change to the engine invalidates the cache. Entries record a sha256 of `libinkling.so` as well as the format
  number, so this needs no hand-bumped version.
- Conversations under 20,000 tokens are not saved.

## Why

A conversation's engine state exists only in VRAM, plus up to two conversation stashes in RAM (`ink_stash`, ~13.4 KB a
token for Qwen4 with 8-bit K/V). Everything else is lost, and the next request re-reads the whole prompt at ~1,000
tok/s on a B50:

- **Restarts**: a new image, a crash restart (B580 GPU resets), or `docker compose up -d` re-read every conversation.
  In the logs that is 60-220 s per conversation.
- **Sleep** (`--sleep-idle-seconds`): closing the engines drops the RAM stashes too; the first request after a wake
  re-reads its conversation (~800 s of re-reads across 5 wakes in one test).
- **More than two active conversations** (opencode sessions, subagents, title and summary requests): the third
  evicts a RAM stash, and that conversation is re-read when it comes back.

A 200k-token conversation is ~2.7 GB of state and reads back from NVMe in ~1-2 s (estimated; to be measured). A disk
tier of a few dozen conversations turns all three cases into seconds.

## What is saved

For a conversation at its prompt end `p` (the point the server already snapshots, `SNAP_PROMPT`):

| part | size | changes |
|---|---|---|
| tokens `[0, p)` | 4 B / token | append-only |
| K and V rows `[0, p)` of the 11 attention layers (10 QSA + MTP) | 2 x 2 heads x 272 B = 1,088 B / layer / token (8-bit) | **append-only**: a row never changes once written |
| indexer pooled keys, blocks `[0, p / 4)` | 128 x 4 B / 4 tokens / layer | append-only (a block is written once it completes) |
| recurrent state at `p` (DeltaNet state and conv history, PLE history, MTP pending residual, the raw-key tail) | ~65 MB, fixed | replaced as a whole |

Because the rows are append-only, a save writes only the rows added since the last save, plus the fixed-size state.
That keeps SSD writes close to the text actually processed. Rewriting 2-3 GB per switch would cost hundreds of GB a
day at the switching rates in the logs.

## Design

### Engine (C API, `src/capi.cpp`, `src/qwen4.{h,cpp}`)

Raw blobs only; the file format, index and policy live in the server, where they are easy to change and test.

```c
// the layout a file must match: fills out[8] = {format, n_attn_layers, row_bytes (K+V of one token, all layers),
// pooled_bytes (one block, all layers), pool, state_bytes, kv_bits, n_ctx}; returns 0 / -1
int ink_kv_layout(void * h, long long * out);
// copy K/V rows [p0, p1) and pooled blocks [b0, b1) of the live sequence to dst (host), [layer][K rows | V rows | pooled]
int ink_rows_read(void * h, int p0, int p1, int b0, int b1, void * dst);
// the inverse: write them into the engine (before ink_state_load)
int ink_rows_write(void * h, int p0, int p1, int b0, int b1, const void * src);
// a snapshot's recurrent state (Snap: ssm, conv, ple, pending, ktail) as one blob, and back into snapshot `id` with
// its tokens; ink_restore(id) then makes it live (K/V rows below p come from ink_rows_write)
int ink_state_save(void * h, int snap_id, void * dst);
int ink_state_load(void * h, int snap_id, const int32_t * toks, int n, const void * src);
```

- `ink_rows_read` reads the device rows, which are valid below the live sequence's prompt end. It is called while
  the server holds the engine (between requests), so it cannot race with decode. A typical delta is a few hundred to
  a few thousand tokens, i.e. a few MB and milliseconds.
- **The format number** is a constant in `qwen4.cpp`, bumped whenever the row or state layout changes. That includes
  `kv_rb`, `Snap` members, and the head count or row order.
- TpPair: rows and state per shard, concatenated (shard 0 then shard 1); the layout reports the sum. This can come
  later: the session cache is off with `ARCANGEL_TP` until then.

### Files (server)

`--session-cache DIR` (`ARCANGEL_SESSION_CACHE`; off when unset). One directory per conversation, `DIR/<uuid>/`:

- `meta.json`, written last on every save through a temp file and `rename`, so a crash leaves the previous version.
  It holds:
  - `format`, and the `layout` array from `ink_kv_layout`
  - `model`: GGUF path, size, mtime, and a sha256 of its first 4 MiB (the header and tensor table)
  - `kv_bits`
  - `p`: committed tokens
  - `blocks`: committed pooled blocks
  - `segments`: a list of `[p0, p1, b0, b1, offset]` in `rows.bin`
  - `state_p`: the token count `state.bin` belongs to
  - `created`, `last_used`
- `tokens.bin`: int32, appended. Only the first `p` tokens count; anything beyond is the tail of a save that never
  committed.
- `rows.bin`: segments appended. A segment past the committed list is ignored and truncated on load.
- As built, the state of the commit before the last is kept too (`state-<p>.bin`, ~65 MB; `prev` in `meta.json`). Its
  rows and tokens are the start of the same files, so a prompt whose last tokens changed can go on from there.
- `state.bin`: the recurrent state at `state_p`, replaced through a temp file and `rename`. A save writes the rows
  and the state first and `meta.json` last, so `p == state_p` always holds for a committed save.
- The directory is mode 0700 and the files 0600. They contain the conversations: token ids decode straight back to
  text.

On startup the server scans `DIR`. It deletes entries whose `format`, `layout`, `model` or `kv_bits` do not match, and
entries left half-written (no `meta.json`). It loads each remaining entry's tokens into an in-memory index of
`{id: (tokens, p, bytes, last_used)}`: 40 long conversations are ~30 MB.

### When to save (write-back, not write-through)

Saving on every request would rewrite the 65 MB state each time: ~190 GB a day at one request every 30 s. Instead the
live conversation is flushed only when it is about to be lost, or periodically:

1. **Switching away.** In `Engine.load_prompt`, at the two places `_stash_active` runs today. The conversation
   is also stashed in RAM, as now, so switching back stays a sub-second RAM restore. The RAM stash also holds the reply
   after the prompt; the saved files end at the prompt, so a conversation that comes back from disk reads its last
   reply again.
2. **Sleep.** In `Server._sleep`, before `release()`. RAM stashes are already on disk: they were flushed when they
   were stashed.
3. **Shutdown.** On SIGTERM: a handler that waits for the running request's turn (the engine lock), flushes, then
   exits. Docker sends SIGTERM and kills after the grace period, so the compose file gets `stop_grace_period: 60s`.
4. **Checkpoint.** If the live conversation has grown by more than `--session-checkpoint-tokens` (default 16k) since
   its last flush, it is flushed after the request ends. This protects against crashes (GPU resets) at a bounded
   write cost.

A flush runs where the engine is held anyway (the request's turn, the sleep, the shutdown), synchronously:
`ink_rows_read` of the delta rows in segments of 8,192 tokens (a bounded host buffer), each appended to `rows.bin`, then
the tokens, then `ink_state_save(SNAP_PROMPT)` into `state-<p>.bin` (temp file, fsync, rename), then `meta.json` (temp
file, fsync, rename). A writer thread was considered and left out. Measured on a B50: a first save of 29k / 48k
tokens takes 0.3 / 0.4 s, and an append plus the state ~0.05 s. Deltas are small, so a background queue would add
ordering and crash cases for little gain.

**Forks.** Agents fork a long conversation for one reply (a summary, say) and go on with the original. On a switch or
a checkpoint, another version of a saved or stashed conversation is not saved until it has 16,384 tokens of its own
(`Engine._split`): it would be written in full, or take over the original's entry. A fork that also leaves RAM is read
again from the last saved point before it left the original, if there is one. Before a sleep or a shutdown the live
conversation is always saved.

A conversation is saved only if its prompt has at least `--session-cache-min-tokens` tokens (default 20,000). Title
and summary requests stay out.

### When to load

`Engine.load_prompt` already compares the live conversation (lcp) with the RAM stashes. The disk index joins the
same choice. The best disk candidate is the entry with the largest `p` where `prompt[:p] == entry.tokens` and
`p < n_ctx`. Only a whole entry counts, because the recurrent state exists only at `p`. Agent conversations are
append-only, so the usual case is the whole entry.

The disk entry wins if its `p` exceeds the point both the live conversation and the best RAM stash can go on from by
at least 4096 tokens. Loading costs ~1 s per 200k tokens; reading 4096 tokens costs ~4 s. That point is not the lcp:
when the prompt changes before the live prompt snapshot, the live conversation can save nothing, however much it
shares (`Engine._resume`).

Loading a disk entry:
1. Stash the live conversation in RAM and flush it, as for a switch. Not flushed when it continues this same entry: the
   append would replace the state at `p` that is about to be loaded.
2. `np.memmap` `rows.bin`, and call `ink_rows_write` per segment straight from the mapping (no extra RAM copy).
3. `ink_state_load` into a free snapshot id, `ink_restore`, then `ink_save(SNAP_PROMPT)`.
4. Set `tokens`, `prompt_len` and `disk_id` (the entry this live conversation continues) on the Engine.
5. Update `last_used`.

The request then reads only `prompt[p:]`. The live conversation remembers its `disk_id` and committed `p`, so the
next flush appends `[p, new_p)` to the same entry instead of starting a new one.

**Divergence.** opencode's compaction rewrites history, and edits do too. A prompt that diverges inside an entry
(lcp < `p`) cannot use it, because there is no recurrent state there. It is read normally and becomes a new entry
on its next flush; the old one ages out. Checkpoints inside an entry (a state every 32k tokens, 65 MB each) would
allow resuming at the last one before the divergence; that is listed under later work, not this design.

### Eviction

- **`--session-cache-gb`** (default 50): least recently used first, after each committed save and at startup.
  The live conversation's entry and any entry being written are never evicted.
- **Engine RAM stashes** keep their own budget (`--stash-ram-gb`). Eviction from RAM no longer loses anything when
  the cache is on, since everything stashed has been flushed.

### Several cards (`--devices`)

One index for the process, behind one lock (saves and loads take turns). Engines with the same layout (same `kv_bits`) can load each other's
entries, so a conversation can move to the other card. An entry is used only when `p < n_ctx` of the card loading it.
The lock also means an entry being written is never loaded before its write commits.

`acquire_card` keeps choosing by live and RAM reuse, as now; the disk lookup happens on the chosen card. Ranking
cards by disk reuse is not needed, since a disk entry loads on any card.

### Configuration

| flag / env | default | |
|---|---|---|
| `--session-cache DIR` / `ARCANGEL_SESSION_CACHE` | off | the directory (writable, private) |
| `--session-cache-gb` / `ARCANGEL_SESSION_CACHE_GB` | 50 | disk budget |
| `--session-cache-min-tokens` / `ARCANGEL_SESSION_CACHE_MIN_TOKENS` | 20000 | smallest conversation worth saving |
| `--session-checkpoint-tokens` | 16384 | flush the live conversation after it grows this much (0: only on switch, sleep, exit) |

Compose (`docker-compose.arcangel-dual.yaml`):
```yaml
    environment:
      - ARCANGEL_SESSION_CACHE=/cache
    volumes:
      - /home/nathan/models/arcangel-cache:/cache   # owned by 10001:10001, mode 700
    stop_grace_period: 60s
```

### Logs and metrics

Logs:
```
cache: saved a conversation to disk (+3,120 tokens, now 162,004; 41 MB rows + 65 MB state, 0.21 s)
cache: loaded a conversation from disk (162,004 tokens, 2.17 GiB, 1.4 s)
cache: evicted a conversation from disk (88,213 tokens, 1.18 GiB, last used 3 d ago; 47.6 of 50 GiB)
cache: session cache: 23 conversations, 31.2 GiB (startup; 2 entries dropped: different model)
```

Metrics:
- `arcangel_session_cache_bytes`, `arcangel_session_cache_entries`
- `arcangel_session_cache_hits_total`, `arcangel_session_cache_load_seconds` (histogram)
- `arcangel_session_cache_written_bytes_total` (SSD wear at a glance)

## Risks

- **Wrong state loaded.** This is the serious one. It is contained by the format number and layout check, the model
  identity check, and a fail-safe on load: any error drops the entry and falls back to reading the prompt. The
  real-card test checks the continuation against a re-read, as `tests/stash_qwen4.py` does for RAM stashes.
- **Numerics across engine builds.** A newer build may round differently. Rows from an older build are still K/V of
  the same model, but not bit-identical to what this build would compute. Kernel changes bump the format number,
  which invalidates the cache, the safe default. The cost is one re-read per conversation after an upgrade.
- **SSD wear.** Bounded by the write-back policy: roughly the text processed plus 65 MB per switch, sleep, exit or
  checkpoint. It shows in `session_cache_written_bytes_total`.
- **Disk full.** A failed write leaves `meta.json` at the previous commit; the server logs it, drops the entry, and
  serves on.
- **Privacy.** The files are conversation transcripts in token form, in a private directory. Deleting the directory
  clears them. `docs/usage.md` says so.

## Work, in order

1. **Engine primitives.**
   - Write `ink_kv_layout`, `ink_rows_read` / `ink_rows_write` and `ink_state_save` / `ink_state_load` for the Qwen4
     Engine, plus the format constant.
   - The real-card round trip needs no files: read A's rows and state, close and reopen the engine, write them back,
     and continue R. `tests/stash_qwen4.py` gains this case.
2. **Server: file format and index.**
   - `SessionCache` class (new file, `server/session_cache.py`): scan, validate, prefix lookup, save (delta + state),
     load (memmap), LRU eviction.
   - Unit tests with a mock engine that keeps K/V in numpy:
     - a byte-exact round trip
     - an append after a load
     - divergence making a new entry
     - eviction order
     - crash recovery: a torn segment, or a missing meta
     - a layout mismatch being dropped
3. **Hook it in.**
   - Flush points: switch, sleep, SIGTERM, checkpoint.
   - The load candidate in `load_prompt`.
   - The flags, `run.sh`, the compose example, docs, logs and metrics.
4. **End to end on the cards.**
   - A 150k conversation in opencode, `docker compose restart`: expect `loaded a conversation from disk` and a
     request reading only the new tokens.
   - Measure load time and write volume.
   - Then a sleep/wake.
   - Then three sessions in turn.

Later:
- Checkpoints inside an entry, to resume after a divergence.
- Prefetching the most recent entry on wake or startup.
- TpPair.
- Inkling (FastEngine rows and state).
- Compressing the state blob (DeltaNet f32 state compresses poorly; probably not worth it).
