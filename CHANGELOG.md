# Changelog

ArcAngel has two release channels:

- **Stable**: the `main` branch, tagged `vX.Y.Z` at each release. Tested on real cards before it is tagged. Docker:
  `ghcr.io/itstxl/arcangel:latest` (also `:stable` and `:vX.Y.Z`).
- **Nightly**: the `nightly` branch. Changes land there first, some of them marked experimental, and move to a
  stable release once they have been tested. Docker: `ghcr.io/itstxl/arcangel:nightly`. The rolling
  [nightly pre-release](https://github.com/itstxl/arcangel/releases/tag/nightly-build) lists what it has that the
  last stable release does not.

A release is published only once its Docker image has built: if a build fails, the nightly pre-release stays on the
last commit that built. Every push and pull request also gets a quick build and the CPU-only tests (ci.yml).

The server reports its version at start-up and in `GET /health` and `GET /stats`.

## Unreleased (nightly)

- **Qwen4: session cache on disk.** `ARCANGEL_SESSION_CACHE=/folder` (`--session-cache`) saves long
  conversations' engine state (20,000+ tokens; ~13.4 KB a token), so they continue in about a second instead of
  being read again (minutes at long context) after a restart, a sleep, or when more conversations are in use than
  the RAM stash keeps. Saves append only what is new: when the server switches away, before a sleep, on SIGTERM,
  and every 16k new tokens. Capped at `ARCANGEL_SESSION_CACHE_GB` (50), least recently used first. Saved state
  is used only by the same model, K/V setting and engine build. C API: `ink_kv_layout`, `ink_rows_read` /
  `ink_rows_write`, `ink_state_save` / `ink_state_load`. Metrics for both caches: `prompt_reused_tokens_total`
  by source (`live`, `stash`, `disk`), the RAM stashes per card (bytes against the budget, stashes, switches back,
  drops by reason, restore time) and the session cache's saves, loads, misses, evictions and errors.
- **A long prompt whose last part changed no longer reads everything again** when an older stash or the session cache
  holds a copy that ends before the change (a 160k-token conversation: ~165 s). The server compared how many tokens
  each copy shares, and the live conversation always shared the most, though its state cannot be rewound. The RAM
  stash now keeps up to six copies (was three; `ARCANGEL_STASH_RAM_GB` still caps it) and, when full, drops a
  conversation's copies older than its last two first. The session cache keeps the states of a conversation's last
  two saves (~65 MB more each), and no longer writes a whole second copy (~2 GB at 160k tokens) when an agent forks a
  conversation for one reply. New metric
  `prompt_reread_tokens_total`; `stash_drops_total` has `reason="outdated"`.
- **Several cards: losing one no longer takes the server down.** When the driver lost a card (`DEVICE_LOST`), every
  request sent to it failed until the server was restarted, and in the end the whole server hung: a process cannot use a
  card again once it has lost it. Each card's engine now runs in a process of its own (`server/card_worker.py`), which is
  ended and replaced in the background while the other cards serve on; a request that had not sent anything yet starts
  over on another card. The processes share one copy of the experts (C API `ink_open_card`, `ink_pool_bytes`). Metrics
  `card_up`, `card_losses_total`, `card_reopens_total`; `ARCANGEL_CARD_PROCESSES=0` for one process as before.
  `ARCANGEL_SESSION_CACHE_ALSO` keeps conversations an earlier build of the library saved.
- **Qwen4: a stashed conversation keeps the reply written after its prompt.** Switching away kept the conversation
  only up to its last prompt's end, so the next turn read the model's own reply again (agents taking turns on a card:
  ~10 s after a 9,236-token reply). A stash now holds the conversation up to the reply's end, with the state at the
  prompt's end beside it for a reply that comes back changed. Replies under 128 tokens are still left out; a kept one
  costs its tokens and ~65 MB for the second state, both counted in `ARCANGEL_STASH_RAM_GB`.
- **Stashing when two conversations share a long start:** a conversation is now stashed whenever switching would lose
  1,024+ of its tokens. Before, two agent sessions with the same long system prompt never stashed each other. The log
  now says when a conversation is stashed, switched back to (with the restore time) or dropped.
- **Qwen4: conversation stashes.** Switching between two long conversations no longer re-reads the other one from
  scratch (a 160k-token conversation: ~160 s on a B50). As with Inkling, the server keeps conversations in
  host RAM: their K/V rows, the indexer's pooled keys and the recurrent state (C API `ink_stash`; ~13.4 KB a token
  with 8-bit K/V, `--stash-ram-gb` / `ARCANGEL_STASH_RAM_GB` sets the budget). Qwen4 snapshots now also keep the
  indexer's raw keys of the unfinished last block, which the key ring overwrote once a reply ran past one prompt chunk.
- **Sleep when idle:** `ARCANGEL_SLEEP_IDLE_SECONDS` (`--sleep-idle-seconds`), like llama.cpp's flag. After that
  many seconds without a chat completion the engines close, giving the card's VRAM (and pinned host RAM) back. The
  next chat completion loads the model again first (a 503 if it cannot). `/health`, `/stats`, `/metrics`,
  `/v1/models` and `/tokenize` answer without waking it. Off by default.
- **Metrics by card:** with several cards (`ARCANGEL_DEVICES`), the per-request metrics and the engine gauges carry a
  `device` label (the card that ran the request), so Grafana can show each card's speed, requests and context. The
  gauges were summed over the cards before (`context_size_tokens` read 360448 for 256k + 96k), and
  `stashed_conversations` counted only the first card's. One engine: unchanged unless `ARCANGEL_DEVICE` is set.
- **Builds ~6x faster:** the GPU code is compiled per kernel by up to 8 `ocloc` processes at once (`INK_DEVICE_SPLIT`,
  `INK_LINK_JOBS`): the engine's compile step 1,680 -> 258 s on 24 threads, same load time and speed.
- **Qwen4 on two cards, two requests at once (EXPERIMENTAL):** `ARCANGEL_DEVICES=1,0` (`--devices`) runs one engine on
  each listed card in one process, each with its own context (`ARCANGEL_CTX=262144,98304`), K/V cache and
  conversations; a request goes to the card holding its conversation. The engines share one pinned host copy of the
  experts and one mapping of the n-gram table (C API `ink_open_shared`) where two servers would each pin their own.
  Qwen4 UD-Q2_K_XL on a Pro B50 + B580: 13.6 GiB of host RAM instead of 26.6 GiB for two servers, same speed.

- **Qwen4: copy drafting with `--spec-draft-k` 4 to 7 no longer fails:** Qwen4 checks at most `spec_max` tokens (4 by
  default). Copy drafts grown after a fully kept one were already capped there (#21), but the first copy draft took
  `--spec-draft-k` as given, so with 4 or more a check ran past the limit and the request failed with HTTP 500
  ("qwen4 engine: verify batch larger than spec_max()"). It is now capped the same way.
- **A long prompt is served from the cache again after its own follow-up (#24, #14):** in `bench/sbench.py`'s
  `long` / `follow` pair, `long` was read in full on every pass (74k-87k tokens, 76-92 s) though the follow-up was
  cached: `long` is a strict prefix of the follow-up the engine held, and a snapshot cannot be rewound, so only a
  request at least one token past a snapshot could use it (its first token needs logits, which snapshots do not
  hold). The server now keeps the logits beside the prompt snapshot and each stashed conversation, so a request that
  is exactly a snapshotted prompt (a retried request, or `long` from its stash) reads nothing, and a stashed prompt
  that matches the request exactly wins over the longer live conversation. Up to 3 conversations are stashed (was
  2; the host RAM budget, `--stash-ram-gb`, still applies), so `long`, its follow-up and an edited file all stay
  cached between short requests.
- **Inkling engine: prompt scratch buffers freed once on close:** buffers the prompt path grows after start-up (dequant
  scratch, bias table, attention K/V packing, expert scratch and offsets) were allocated outside the engine's list of
  allocations: a grown buffer leaked on `ink_close`, and the planned one it replaced was freed a second time. One
  helper (`FastEngine::regrow`) now swaps the entry in that list, so the destructor frees each buffer exactly once.
- **The server now exits on a dead tensor-parallel engine:** a failed shard breaks the engine for good ("a shard
  failed earlier; restart the engine"), but the process kept serving `GET /health` 200 and 500ing every request, so
  a supervisor with `Restart=on-failure` never saw a failure -- the slot sat dead until someone noticed. The engine
  now exposes its state over the C API (`ink_alive()`: 1 serving, 0 broken, both TP engines), `/health` answers 503
  once an engine is broken, and the first request to hit one exits 70 after reporting the error, so systemd / an init
  container restarts it (docs/tensor_parallel.md).

- Fix: with expert offloading (`ARCANGEL_OFFLOAD` / `INK_OFFLOAD`, Inkling 2 Mini) and speculative decoding, a request
  could fail with HTTP 500 "cpu experts: at most 8 tokens per batch" once a copy draft was kept whole: the next check
  was allowed 16 tokens, and the CPU expert kernel takes 8. The engine now reports 8 as its longest check with CPU
  experts (`ink_max_check`), and longer checks take the prompt path instead of failing. Without offloading checks stay
  16 tokens. Since 2861fc4 (16-token checks).


- **Prometheus metrics**: `GET /metrics` (on the API port) has throughput (tokens and the time spent reading prompts
  and generating, so decode and prefill tok/s and the prompt-cache hit rate), histograms of queue wait, time to first
  token, prefill and request duration, per-request speeds and sizes, requests by finish reason, HTTP responses,
  speculative decoding's drafted and kept tokens, and gauges for running and queued requests, context in use and
  stashed conversations. `ARCANGEL_METRICS_PORT` (`--metrics-port`) adds a listener that serves only `/metrics` and
  `/health`, for a Prometheus on another machine while the API, which has no authentication, stays on localhost.
  No new dependency. See docs/usage.md, Monitoring.
- **Qwen4-35B-A3B Q4: prompt reading +29-34%** (B580, server): 1,045 / 1,075 / 1,074 -> 1,348 / 1,424 / 1,436 tok/s
  at 4k / 30k / 90k. The next layer's experts now stream in without a copy queue waiting on the compute queue (that
  wait slowed the next kernel ~6 ms a layer); 4096-token prompt chunks when the lent cache slots hold them (half the
  PCIe expert traffic a token, the cache keeps its size); prompt attention on the matrix units for the 4- and 8-bit
  K/V caches (`attend_sx`, 24% faster than the scalar kernel).
- **Qwen4 Q4 decode a few % faster:** new code 100 -> 110 tok/s, edit 142 -> 147, after 4k / 30k 93 / 86 -> 98 / 89.
  The CPU computes its missed experts two rows at a time (same results bit for bit), the GPU queues the next layer
  before the CPU's part is done (a Level Zero event the host signals), cheaper cache bookkeeping in the router.
- **Qwen4 on two cards (EXPERIMENTAL):** `ARCANGEL_TP=2` now splits Qwen4-35B-A3B across two cards as it does
  Inkling (each card holds half of every layer's heads and expert width, and caches twice the experts). Installer:
  `./install.sh --model qwen4 --setup q2|q4 --dual`, or offered when it finds two of the same card. Checked with both
  halves on one B580 (same accuracy as one card); estimated ~1.3x decoding and ~1.5x prompt reading on two B580s, not
  yet measured on real cards: reports welcome. Design: docs/tensor_parallel.md.
- `bench/depth.py`: the long-context benchmark behind the README's depth rows. `test-qwen4`: `Q4_LG_SAVE` /
  `Q4_LG_CMP` compare two engine runs' logits.

## v1.2.1

Released 2026-12-05.

- **Qwen4-35B-A3B Q4 decode ~2x** (B580, UD-Q4_K_XL, 96k context, server): short 49 -> 81 tok/s, new code 52 -> 101,
  a file rewrite 68 -> 145, new code after 4k / 30k / 90k 45 / 43 / 39 -> 86 / 79 / 76. Q2 faster too: 83 / 107 /
  148 -> 92 / 118 / 164, after 4k / 30k / 90k 77 / 73 / 70 -> 98 / 92 / 83. Same accuracy (mean KL against llama.cpp
  0.0086 for Q4, 0.013 for Q2).
  - The Q4_K / Q5_K / Q6_K experts repacked at load into planes (lossless, the same bytes): the expert kernels 3-5x
    faster, and misses read over PCIe in 16-byte loads.
  - The experts a token misses in the card's cache are computed by the CPU (AVX2, from the pinned system RAM, which it
    reads ~3x faster than the GPU over PCIe) while the GPU runs the cached ones; the best-scored miss of each layer is
    copied into the cache afterwards on a copy engine. `Q4_NO_CPU=1` turns it off.
  - The MTP block's experts are managed on the device too and its drafts take the fused MoE; the draft's head scores
    the first 98,304 ids and the chat's control tokens (99.8% of code and prose tokens): a draft 2.5 -> 1.3 ms.
  - Long context: the indexer's block scores a sub-group per block, its top-k with the scores in registers, its query
    on the fused kernel: decode after 90k 15.3 -> 13.5 ms a token.
  - Sampling (temperature > 0) on the GPU for Qwen4, as for Inkling: no logits copied to the server.
  - The n-gram table is read with `MADV_RANDOM` and every row's page requested before decoding (removes the 30%
    swings on 32 GB machines, where the table does not stay in the page cache), on a helper thread with the pass.
- `docker compose up --build --watch arcangel` rebuilds and restarts the server when image inputs change.
- Docker builds retry failed GPU package index downloads and stop instead of falling back to Ubuntu 24.04's older GPU compiler.
- Reduced the serving Docker image size by shipping only the oneAPI libraries needed at runtime, including both Level Zero adapters, and leaving the compiler packages in the build stage.

## v1.2.0

Released 2026-12-04.

**Qwen4-35B-A3B joins Inkling 2 Mini, and Inkling 2 Mini is much faster.** Arc B580 (12 GB), the default recipes,
through the server; llama.cpp (Vulkan) on the same card, model and quant.

Qwen4-35B-A3B (UD-Q2_K_XL, 96k context, 8-bit K/V; llama.cpp with its experts of 16 layers in system RAM, the least
that loads, no drafting):

| | ArcAngel v1.2 | llama.cpp |
|---|---|---|
| Short answer | **83 tok/s** | 23 tok/s (3.5x) |
| New code | **107 tok/s** | 23 tok/s (4.6x) |
| Rewriting a file | **148 tok/s** | 23 tok/s (6.5x) |
| New code after 4k / 30k / 90k of source | **77 / 73 / 70 tok/s** | 22 at 4k; 1.8 at 30k |
| Prompt reading at 4k / 30k / 90k | **1,306 / 1,292 / 1,258 tok/s** | 307 at 4k; 38 at 30k |

Inkling 2 Mini (UD-Q2_K_XL, 96k context, 4-bit K/V, DFlash2; llama.cpp with its DSpark draft model):

| | v1.1 | ArcAngel v1.2 | llama.cpp |
|---|---|---|---|
| New code | ~90 tok/s | **135 tok/s** | 33-38 tok/s (~3.8x) |
| Rewriting a file | ~140 tok/s | **272 tok/s** | |
| New code after 4k / 30k / 90k of source | 75 / 71 / 52 | **117 / 95 / 78 tok/s** | ~18 at 30k (5.3x); 90k does not fit |
| Prompt reading at 4k / 90k (drafter loaded) | 984 / 705 | **1,616 / 1,268 tok/s** | ~225 at 4k (7.2x); 90k does not fit |
| Prompt reading, peak (8k, more free VRAM) | ~1,000 | **~2,500 tok/s** | |

- **Qwen4-35B-A3B** (Qwen), a second model with its own engine: 256 experts (8 a token, 3B active), Gated DeltaNet
  and sparse attention, a built-in MTP block that ArcAngel drafts with. `./install.sh --model qwen4`, API model
  `qwen4-35b-a3b`, natively or in Docker. `./install.sh` asks which model to install (on cards with a Qwen4 recipe;
  `-y` keeps Inkling 2 Mini).
  - The experts live in pinned system RAM with a hot-expert cache on the card that the GPU manages itself (admitted
    on a miss, copied inside the expert kernel), so every card runs both recipes: **Q2** (UD-Q2_K_XL, the fastest)
    and **Q4** (UD-Q4_K_XL, better quality; B580: 49 / 52 / 68 tok/s short / code / edit, ~1,040 tok/s prompts).
    96k context on the B580, 64k on the B570, up to 1M on the Pro cards (cards-qwen4.tsv). The B580 recipes are
    tested; the rest are sized from each card's memory.
  - A fused decode path (several layers' small steps in one kernel, token counts fixed at compile time, the LM head
    in a planar Q6_K layout), GPU argmax, and MTP plus copy drafting checked four tokens at a time.
  - 8-bit or 4-bit K/V cache (`--kv-bits`): 8-bit where the card can spare it, 4-bit where it cannot. Accuracy
    against llama.cpp (mean KL): Q2 0.013, Q4 0.009; the quantized caches within ~0.003.
  - Long prompts borrow the cache's last slots for their scratch while they run, so the cache is larger for decode;
    prompt chunks of 2048 tokens where the cache holds 64+ experts a layer; the indexer's scoring on oneMKL.
  - Needs 32 GB of system RAM for Q2 and 48 GB for Q4 (the 11.5 GB n-gram table shared by both wants to stay in the
    page cache). Lunar Lake has no Qwen4 recipe yet.
- **Inkling 2 Mini: prompt reading up to ~2,500 tok/s**, from ~1,000 in v1.1 (B580, an 8k prompt): the prompt path's
  matrix multiplies on the matrix units through oneMKL, experts grouped across chunks, a new attention kernel, and
  every prompt buffer planned at start-up. In the server's default setup (96k context with the DFlash2 drafter
  loaded) 4k prompts read at 1,616 tok/s (984 in v1.1) and 90k at 1,268 (705); with more VRAM free (a smaller
  context, no drafter, or a larger card) it reaches ~2,500. Details below.
- **Inkling 2 Mini: generation ~1.5x faster**: new code ~90 -> 135 tok/s, a file rewrite ~140 -> 272, new code
  after 90k of source 52 -> 78. Plain decode is ~20% faster (int8 dot products on the packed instruction) and
  speculative decoding gains more (a learned check policy, 16-token checks, attention and the LM head of checks on
  the matrix units). Details below.
- README, installer, server and the repository description describe the engine, not one model; the README lists each
  model with its performance and recipes.

Everything since v1.1.0, in detail:

- **Speculative decoding faster** (B580, UD-Q2_K_XL, server at temperature 0): edits 227 -> ~265 tok/s, code
  ~150 -> ~160, an 87k-token prompt 63-72 -> 73-86; replayed greedy traces: code 141 -> ~170, prose 131 -> ~154.
  - The DFlash2 check-size policy learns how often its confidence bins are accepted while serving (the fitted
    table is the prior), and its step / check costs are today's: the old defaults priced a check of 8 at 53 ms
    (now ~27), so it almost never drafted 7 tokens.
  - Checks of up to 16 tokens on the fast path (longer ones took the prompt path: 270+ ms for 12). A copy draft that
    was kept whole earns a 15-token draft next (`ink_max_check` tells the server the limit).
  - A check's full attention on the matrix units for checks of 8 and 16 (80k context: a check of 8 49 -> 39 ms),
    the 16-token checks also for the sliding-window layers, with chunks that grow with depth so their partials fit
    in the prompt pool. Sliding-window checks read V from local memory; the striped P.V no longer uses local float
    atomics.
  - Decode attention with the 4-bit cache reads each V row once for the three query heads (80k: 4.6 -> 3.4 ms a
    step).
  - The LM head of checks of 4 and 8, and of DFlash2 drafts, on the matrix units (check of 8: 1.23 -> 0.80 ms).
  - The check buffers are part of the start-up memory plan.
- **Prompt reading with the drafter loaded faster** (B580, UD-Q2_K_XL, 96k context, the server's setup; v1.1 read
  4k / 90k prompts at 984 / 705 tok/s): 8k 1,214 -> 1,873 tok/s, 32k 1,354 -> 1,743, 86k 784 -> 1,379 (110 -> 62 s).
  With a small context and no drafter 8k prompts still read at ~2,500 (1024-token chunks in groups of 8).
  - Prompt attention runs a new kernel where each sub-group owns its 8 query rows end to end: the softmax in registers
    on the matrix units' results, 40 query tokens per work-group instead of 16 (each key read and unpacked from the
    4-bit cache 2.5x less often), double-buffered K/V tiles. An 86k prompt's attention 41 -> 30 s. It no longer needs
    the packed fp16 key window (67 MB at 1024-token chunks: room for larger groups). `INK_FA2=1` uses it only past
    16k keys, `INK_FA2=0` not at all.
  - The automatic prompt chunk is chosen by a time-per-token model fitted to measurements; the previous score picked
    256-token chunks whenever a little more VRAM was free (1,214 tok/s at 8k against 1,546 for 512).
  - One VRAM safety margin, 384 MB (`INK_MARGIN_MB`), for the engine's plan and every load check: the engine kept
    512 MB and the drafter another 512 MB of its own, so the drafter's load could fail on a desktop's normal swings.
    The server reserves exactly the drafter's needs (360 MB) while the engine plans. Lowest free VRAM through a
    server run: 352 MB (was 453).
  - The drafter gets the features of the prompt's last 1,088 tokens (was 2,112, `INK_TAP_HORIZON`): the chunks
    before them read grouped. Drafting is as good (code after a 29k prompt, a file edit), an 8k prompt 9% faster.
  - The prompt's last chunks, which feed the drafter, are read grouped too (the drafter's features of a group
    collected side by side, the drafter fed once the group is done): an 8k prompt 1,692 -> 1,873 tok/s.
  - The memory plan's allowance for decode buffers is 16 MB (64 before; ~7 MB are allocated).
- **Long prompts with DFlash2 ~25% faster**: loading the drafter turned off the grouped (visit-major) prompt path for
  the whole prompt, though the drafter only needs the last ~2k tokens' features. The chunks before them now take the
  grouped path (B580, 96k context, an 86k prompt: 110 -> 83 s).
- Docker: apt retries downloads (a Launchpad PPA outage failed the nightly image build with exit code 100).

- Fix: on two cards, DFlash2 no longer fails to load at large contexts (192k on two B580s, issue #15). The
  speculative checks' command graphs, and the check buffers they need, were built when the engine loaded, before
  the drafter, in VRAM the start-up planning did not count. They are now built before the first check, after the
  drafter; if they no longer fit, checks are submitted directly (as `INK_TP_VGRAPH=0` does).
- Fix: the release image did not build since the int8 dot-product change (the SPIR-V extension flag needs a target
  per device when the build compiles for several).
- **Prompt reading ~2.5x faster** (B580, UD-Q2_K_XL, an 8k prompt in `bench-prefill`: ~1,000 -> ~2,500 tok/s; ~2,700
  with more free VRAM). The prompt path's matrix multiplies now go through oneMKL's SYCL BLAS: weights unpacked to
  fp16 and multiplied on the matrix units by the library, experts one at a time. Chunks of 2048 tokens run each
  layer's experts for a group of chunks together (twice the tokens per expert, weights unpacked once a group); the
  group size follows the free VRAM. On by default when oneMKL is found at build time: the installer offers to
  install it (`intel-oneapi-mkl-sycl` on Arch, `intel-oneapi-mkl-sycl-devel` from Intel's repository on
  Debian/Ubuntu/Fedora, ~2 GB on disk); without it ArcAngel builds as before. `-DINK_MKL=OFF` builds without it;
  `INK_DQ=0` / `INK_DQE=0` / `INK_VGROUP=1` turn its parts off at run time. The Docker image includes it (the
  four libraries ArcAngel loads, 176 MB): same prompt speed as a native build (B580, 8k prompt: 2,483 tok/s).
  Server defaults (96k context, 4-bit KV): 1,038 -> 2,048 tok/s.
- **Prompt memory planned at start-up**: every prompt buffer (including the attention bias table and packed K/V
  window, which were allocated on the first prompt and never counted) is sized and allocated when the engine
  starts, so a setup that loads runs every prompt at the same speed and cannot run out of VRAM mid-request. The
  automatic prompt chunk prefers a smaller chunk with oneMKL over a larger one without it; `INK_MEM=1` prints
  the plan. On two cards no visit-major memory is planned (it does not run there).
- **Offload: prompt reading ~3.3x faster** (B580, UD-Q4_K_XL with the single-pass layers' experts in system RAM,
  96k context: 8k prompt 653 -> 2,144 tok/s). The offloaded experts now go through the oneMKL path too, read by
  its unpack kernels straight from system RAM, once per group of chunks. The group's scratch shares the hot-expert
  cache's VRAM while a prompt is read (the cache is refilled after it, as before), so the cache keeps 13 experts a
  layer of the 16 it had (the rest goes to the prompt buffers every prompt needs).
- **Decode ~20% faster** (B580, UD-Q2_K_XL: 69.7 -> 84 tok/s at short context, 78.7 at 8k) and **speculative
  checks ~30% cheaper** (8 tokens 41 -> 29 ms): int8 dot products now compile to the packed instruction (the SYCL
  helper they used unpacked every operand byte by byte), the codebook tables are staged in local memory for the
  expert gate-up, the LM head and IQ3_XXS rows run on int8, the MXFP4 layer is converted exactly to NVFP4 at load,
  and the depth mix, top-k and a few small steps were rewritten or fused. Same results (llama.cpp reference KL
  unchanged).
- **Arc 130V (Lunar Lake)**, and Lunar Lake laptops with 16 GB: the 130V and 140V share a PCI ID and both come
  with 16 or 32 GB of memory, so the installer picks the recipe by memory (16 GB: UD-Q2_K_XL at 32k, or UD-IQ1_S at
  64k) and names the GPU from the CPU (Core Ultra 5 2xxV: 130V). Same build as the 140V (`lnl_m`); not yet run on
  a 130V or a 16 GB machine.
- **Decode no longer slows down with the context size you allocate**: attention launched work for every 256-key
  slice of the whole cache, not just the filled part (the command graph is recorded once), and the step that
  combines the slices read them all. Empty slices now write nothing and the combine stops at the last token.
  B580, 96k context: decode step 15.3 -> 14.8 ms and a check of 8 tokens 41.7 -> 39.6 ms, now the same as at 8k.
  Arc Pro B70 at 512k (issue #13): code 104.9 -> 119.5 tok/s on one card; two cards 132.1 -> 154.3 at 512k and
  119.7 -> 154.8 at 1M (1M was 9-10% slower than 512k; now the same).
- Two cards: speculative checks run as recorded command-graph segments between the exchanges, like decode
  (they were submitted kernel by kernel); `INK_TP_VGRAPH=0` goes back. `INK_TP_TIME=1` prints where a step's time
  goes (each card's GPU, waiting for the other card), and `INK_TP_SPIN=1` polls instead of sleeping. On two B70s
  (issue #13) the graphed checks halve the exchange cost (~1.75 us an exchange, 0.8% of a step); spinning gains
  nothing there and stays off.
- Prompt chunk 2048 by default on big chips (>= 32 Xe-cores, the Pro B70): +4.5% prompt reading on two B70s; the
  other cards keep 1024 (no gain on a B580). `ARCANGEL_CHUNK` in arcangel.env sets it (issue #13).
- Fix: `ARCANGEL_DEVICE` in arcangel.env was ignored (`server/run.sh` did not export it) (issue #13).
- Installer: with `--no-deps`, missing packages now come with the command that installs them (e.g. Ubuntu 26.04
  without `python3-venv`); Ninja is suggested when missing. Ubuntu 26.04 added to the tested list (issue #13).

## v1.1.0

Released 2026-12-01.

- **Two cards (experimental)**: `ARCANGEL_TP=2` splits the model across two Xe2 cards (tensor parallel), and the
  installer offers it with two of the same card (`--setup dual`; on two B580s, UD-Q4_K_XL with a 192k context).
  Run on two Arc Pro B70s (no peer-to-peer, exchanges through host memory): ~120-130 tok/s, an hour of live use
  with no faults. See docs/tensor_parallel.md.
- Two cards: the device pick no longer takes an integrated GPU (its memory is the system's RAM, so it outranked any
  card; this also hit single-card machines with an iGPU enabled) (thanks [prg3](https://github.com/prg3), PR #10).
- Two cards: one way to exchange, and no GPU waits on the other card any more (each card's host thread waits for
  its own copy). The GPU-side waits crashed on two Arc Pro B70s without
  peer-to-peer; `ARCANGEL_TP_MODE` (event / host) is gone.
- **Faster unpacking**: NVFP4 experts (most of every Q4 recipe) and IQ2_XXS / IQ2_XS: UD-Q2_K_XL +1.3%, the
  UD-Q4_K_XL offload recipe +2% on a B580; more on the full-VRAM Q4 cards (not measured here).
- **Speculative decoding with offloading**: copy drafting and DFlash2 now run in the offload setups too. A check runs
  the CPU's experts for all its tokens at once (each distinct expert read once; a new batched AVX2 kernel), next to the
  cached experts on the GPU; the GPU also takes the uncached experts most of a check's tokens share, reading them from
  RAM over PCIe (the split calibrates itself); checks run as command-graph segments; and they feed the hot-expert
  cache's counts. B580, UD-Q4_K_XL offload: +16% prose, +39% new code, +94% rewriting a file.
  `ARCANGEL_OFFLOAD_SPEC=0` turns it off.
- **Dense Q4_K / Q6_K layers on DP4A**: GGUFs that store the attention projections, wo or the LM head in Q4_K or
  Q6_K (some community quants; the Unsloth UD quants use Q8_0 there and are unchanged) run those matvecs on int8
  activations: 1.2-1.3x on those kernels, +4% decode on an Arc 140V. `INK_MVQ8` (bitmask: 1 proj, 2 wo, 4 head;
  default 3, 0 = off) (thanks [alpha2beta](https://github.com/alpha2beta), PR #12).
- **Longer answers**: the default output limit is 32768 tokens (was 8192), in the server and the installer's
  opencode settings.
- Releases: the nightly pre-release and stable releases are published only after their image builds; a quick CI
  build and the CPU-only tests run on every push and pull request (the server tests' mocks updated to pass again).
- Fix: with expert offloading and a small hot-expert cache (the offload recipes with a drafter, or cards with little
  VRAM to spare), the prompt path read the largest expert tensors straight from RAM because they did not fit its
  staging area; it now stages them in expert ranges. Prompt reading 25% faster there (B580 offload recipe with
  speculation: 55k tokens in 107 s, was 135 s).
- Fix: the prompt path saved part of the K/V convolution history from the wrong place whenever K and V were not
  contiguous (only with tensor parallel; single-card results were unaffected).

## v1.0.0

The first stable release: everything on `main` as of 2026-11-30.

**Engine.** A SYCL engine written for Inkling 2 Mini on Intel Xe2 (Arc B570, B580, Pro B50, Pro B60, Pro B70 and
Lunar Lake's Arc 140V), compiled ahead of time for each chip.
- Decode as one SYCL command graph per token, expert routing on the GPU, fused kernels for every weight format in
  Unsloth's UD quants (IQ1_S to Q8_0, NVFP4, MXFP4, BF16).
- Prompt reading on the XMX units (flash attention and expert GEMMs), up to 1,024-token chunks.
- 8-bit or 4-bit K/V cache; contexts up to 96k on a B580 and several hundred thousand tokens on the 24-32 GB cards.
- Expert offloading: the routed experts of chosen layers in pinned system RAM, computed by the CPU during decode,
  with a hot-expert cache in VRAM.
- Speculative decoding: copy drafting and the DFlash2 draft model (on by default in the full-VRAM setups), batched
  verification, GPU sampling; DSpark as an option.
- Checked against llama.cpp's CPU output layer by layer (`test-forward`).

**Server.** OpenAI-compatible API (`/v1/chat/completions` with streaming, reasoning as `reasoning_content`, tool
calls; `/v1/models`, `/health`, `/stats`, `/tokenize`), sandboxed and checksummed chat templates, the current
conversation kept on the GPU and two more stashed in system RAM.

**Install.** `install.sh` detects the card and offers two recipes per card (full VRAM, or offload), natively or in
Docker (`ghcr.io/itstxl/arcangel`, built by GitHub Actions with a build-provenance attestation), and can add the
model to opencode. An Omarchy bar widget lives in [omarchy-arcangel](https://github.com/itstxl/omarchy-arcangel).

**Speed on an Arc B580** (UD-Q2_K_XL, 96k context, default setup): 103 tok/s on short coding requests, 75 / 74 /
71 / 52 tok/s with 4k / 12k / 30k / 90k of context; prompt reading 984 tok/s at 4k, 705 tok/s at 90k. Other cards
and the measurements behind these numbers: README.md and PERF.md.

Thanks to [vvoland](https://github.com/vvoland) (Docker and Compose packaging, the template sandbox and checksums,
model info), [alpha2beta](https://github.com/alpha2beta) (Lunar Lake support, NVFP4 and Q5_K kernels, GPU argmax,
the incremental output parser, speculative decoding) and [marcellbaan](https://github.com/marcellbaan) (the first
Docker image, the Arc Pro B60 measurements).
