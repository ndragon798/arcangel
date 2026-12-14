#!/bin/bash
# Start the ArcAngel server (OpenAI-compatible API in front of build/libinkling.so).
# Settings come from ~/.config/arcangel/arcangel.env (written by install.sh). Extra arguments go to
# inkling_server.py and override them, e.g. `run.sh --port 9000 --n-ctx 65536`.
here=$(cd "$(dirname "$0")" && pwd)
conf=${ARCANGEL_CONFIG:-${XDG_CONFIG_HOME:-$HOME/.config}/arcangel/arcangel.env}
# shellcheck disable=SC1090
[ -f "$conf" ] && . "$conf"

oneapi=${ONEAPI_ROOT:-/opt/intel/oneapi}
# The full oneAPI environment: a systemd service does not inherit a login shell's, and with Intel's packages
# (e.g. Ubuntu, oneAPI 2026.2) the library path alone leaves the SYCL runtime without its Level Zero adapter
# ("no Level Zero GPU found"). Distribution packages (Arch) also work with just the library path below.
if [ -f "$oneapi/setvars.sh" ]; then
  # shellcheck disable=SC1091
  . "$oneapi/setvars.sh" --force >/dev/null 2>&1 || true
fi
export LD_LIBRARY_PATH=$oneapi/compiler/latest/lib:$oneapi/tbb/latest/lib:$oneapi/umf/latest/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

model=${ARCANGEL_MODEL:-$INK_MODEL}
if [ -z "$model" ]; then
  echo "run.sh: no model: run install.sh, or set ARCANGEL_MODEL=/path/to/Inkling-2-Mini-UD-*.gguf" >&2
  exit 1
fi
args=(--model "$model")
[ -n "$ARCANGEL_ASSETS" ] && args+=(--assets "$ARCANGEL_ASSETS")
[ -n "$ARCANGEL_CTX" ] && args+=(--n-ctx "$ARCANGEL_CTX")
[ -n "$ARCANGEL_KV_BITS" ] && args+=(--kv-bits "$ARCANGEL_KV_BITS")
[ -n "$ARCANGEL_CHUNK" ] && args+=(--chunk "$ARCANGEL_CHUNK")  # prompt chunk (default: automatic)
[ -n "$ARCANGEL_HOST" ] && args+=(--host "$ARCANGEL_HOST")
[ -n "$ARCANGEL_PORT" ] && args+=(--port "$ARCANGEL_PORT")
# Prometheus: a second listener serving only /metrics and /health (docs/usage.md, Monitoring)
[ -n "$ARCANGEL_METRICS_PORT" ] && args+=(--metrics-port "$ARCANGEL_METRICS_PORT")
[ -n "$ARCANGEL_METRICS_HOST" ] && args+=(--metrics-host "$ARCANGEL_METRICS_HOST")
[ -n "$ARCANGEL_REASONING" ] && args+=(--reasoning-effort "$ARCANGEL_REASONING")
# speculative decoding: "copy" (prompt-lookup drafting: no extra VRAM, ~1.5x on copy-heavy output, no loss on
# other text on a B580) or a DSpark draft GGUF path; ARCANGEL_SPEC_K guesses per step (default 3)
if [ "$ARCANGEL_SPEC" = copy ]; then args+=(--spec-copy); elif [ -n "$ARCANGEL_SPEC" ]; then args+=(--spec-dspark "$ARCANGEL_SPEC"); fi
[ -n "$ARCANGEL_SPEC_K" ] && args+=(--spec-draft-k "$ARCANGEL_SPEC_K")
# the DFlash2 draft model (a folder with incoai/Inkling-2-Mini-DFlash2's config.json + model.safetensors), used with
# copy drafting (copy matches first, DFlash2 otherwise). Unset: the installer's folder when it is there; "off": none.
d2=${ARCANGEL_DFLASH2:-${XDG_DATA_HOME:-$HOME/.local/share}/arcangel/dflash2}
case $d2 in
  off|none|0|no|false) ;;
  *) if [ -f "$d2/model.safetensors" ]; then args+=(--spec-dflash2 "$d2")
     elif [ -n "$ARCANGEL_DFLASH2" ]; then echo "run.sh: ARCANGEL_DFLASH2=$d2 has no model.safetensors: DFlash2 off" >&2; fi ;;
esac
# offload recipe: these layers' routed experts stay in pinned system RAM (see cards.tsv)
[ -n "$ARCANGEL_OFFLOAD" ] && export INK_OFFLOAD=$ARCANGEL_OFFLOAD
[ -n "$ARCANGEL_OFFLOAD_SPEC" ] && export ARCANGEL_OFFLOAD_SPEC  # 0: no speculative decoding with offloading
# tensor parallel across two cards (EXPERIMENTAL, docs/tensor_parallel.md): ARCANGEL_TP=2, ARCANGEL_TP_DEVS=0,1
for v in ARCANGEL_TP ARCANGEL_TP_DEVS ARCANGEL_TP_P2P; do [ -n "${!v}" ] && export "$v"; done
[ -n "$ARCANGEL_DEVICE" ] && export ARCANGEL_DEVICE  # one GPU, in Level Zero numbering (src/device.cpp)
[ -n "$ARCANGEL_STASH_RAM_GB" ] && args+=(--stash-ram-gb "$ARCANGEL_STASH_RAM_GB")
# Qwen4: save long conversations to this folder (docs/usage.md, Session cache)
[ -n "$ARCANGEL_SESSION_CACHE" ] && export ARCANGEL_SESSION_CACHE ARCANGEL_SESSION_CACHE_GB ARCANGEL_SESSION_CACHE_MIN_TOKENS ARCANGEL_SESSION_CHECKPOINT_TOKENS
# close the engines (VRAM back to the system) after this many idle seconds; the next request reloads the model
[ -n "$ARCANGEL_SLEEP_IDLE_SECONDS" ] && args+=(--sleep-idle-seconds "$ARCANGEL_SLEEP_IDLE_SECONDS")
exec "$here/.venv/bin/python" -u "$here/inkling_server.py" "${args[@]}" "$@"
