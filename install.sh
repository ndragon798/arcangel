#!/usr/bin/env bash
# ArcAngel installer: a model (Inkling 2 Mini or Qwen4-35B-A3B, asked for) on an Intel Arc card, as a local
# OpenAI-compatible server.
#
#   ./install.sh                  interactive: detects the card, asks before changing anything
#   ./install.sh --card b580 -y   non-interactive
#   ./install.sh --list-cards
#   ./install.sh --model qwen4    Qwen4-35B-A3B without asking (recipes in cards-qwen4.tsv); --model inkling,
#                                 or -y, Inkling 2 Mini
#
# What it does (each step skips itself when already done, so re-running is safe):
#   1. picks the card profile (cards.tsv) and the setup: "vram" (everything on the card: faster, smaller quant
#      or context), "offload" (part of the experts in system RAM: better quant or more context, slower) or, with
#      two of the same card, "dual" (EXPERIMENTAL: the model split across both cards); with --model qwen4 the
#      recipe "q2" or "q4" (cards-qwen4.tsv), on one card or (--dual, EXPERIMENTAL) split across two
#   2. checks the build tools and GPU runtime (on Arch-based systems it can install them with pacman)
#   3. downloads the model from Hugging Face (unsloth/Inkling-2-Mini-GGUF) and the tokenizer and chat
#      template (thinkingmachines/Inkling-2-Mini); Qwen4: both files of unsloth/Qwen4-35B-A3B-GGUF
#   4. builds the engine for the card's chip
#   5. writes ~/.config/arcangel/arcangel.env and a systemd user service, `arcangel`
#   6. optionally adds the model to opencode (~/.config/opencode/opencode.json, backed up first)
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DATA=${XDG_DATA_HOME:-$HOME/.local/share}/arcangel
CONF_DIR=${XDG_CONFIG_HOME:-$HOME/.config}/arcangel
UNIT_DIR=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user
OPENCODE_JSON=${XDG_CONFIG_HOME:-$HOME/.config}/opencode/opencode.json
ONEAPI_ROOT=${ONEAPI_ROOT:-/opt/intel/oneapi}
GGUF_REPO=unsloth/Inkling-2-Mini-GGUF
QWEN4_REPO=unsloth/Qwen4-35B-A3B-GGUF
BASE_REPO=thinkingmachines/Inkling-2-Mini
# sha256 of the assets the server was validated with (both Apache-2.0, from $BASE_REPO)
TOKENIZER_SHA=7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6
# the DFlash2 draft model (speculative decoding, full-VRAM setups; Apache-2.0), pinned to the revision it was measured with
DFLASH2_REPO=incoai/Inkling-2-Mini-DFlash2
DFLASH2_REV=4f9088ea66c21f2b99ed657d1941c306b03e84d2
DFLASH2_CONFIG_SHA=d094e435eb939e01fca6297f637c5af35e3da4b552f8e1ab0a181cd278a1cefa
DFLASH2_WEIGHTS_SHA=217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee
# the published Docker image (the Docker route pulls it; --build-image builds this checkout instead): the stable
# release from main, or the nightly image when this checkout is on the nightly branch (see CHANGELOG.md)
IMAGE=ghcr.io/itstxl/arcangel:latest
channel=stable
if [ "$(git -C "$REPO" rev-parse --abbrev-ref HEAD 2>/dev/null)" = nightly ]; then
  IMAGE=ghcr.io/itstxl/arcangel:nightly
  channel=nightly
fi
version=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$REPO/server/inkling_server.py" 2>/dev/null | head -1)

route="" setup="" card="" model="" port=8082 ctx="" kv="" yes=0 deps=1 build_only=0 build_image=0 service=1 opencode=1 start=1 models_dir="$DATA/models"
dflash2=1
tp=0  # 1: the model split across two cards (tensor parallel, EXPERIMENTAL): Inkling's --setup dual, Qwen4's --dual
family=inkling  # or qwen4 (--model qwen4, or picked from a menu when no --model is given)
model_set=0

usage() {
  sed -n '2,/^set -euo/p' "$0" | grep '^#' | sed 's/^# \{0,1\}//'
  cat <<EOF

Options:
  --card ID          card profile (see --list-cards); default: detected
  --setup vram|offload|dual  full-VRAM recipe (default), the offload recipe (needs ~32 GB of system RAM), or
                     the two-card recipe (EXPERIMENTAL: two of the same card, the model split across both)
                     with --model qwen4: q2 or q4 (UD-Q2_K_XL / UD-Q4_K_XL, see cards-qwen4.tsv)
  --dual             with --model qwen4: split the recipe across two of the same card (EXPERIMENTAL; each card holds
                     half of every layer and caches twice the experts: faster decoding and prompt reading)
  --docker           run the engine in a container (compose.yaml), nothing but Docker installed on the host
  --build-image      Docker route: build the image from this checkout instead of pulling the published one
  --native           build and run natively (the default when Docker is not chosen)
  --model FILE       use a GGUF you already have instead of downloading
  --model qwen4      install Qwen4-35B-A3B (unsloth/Qwen4-35B-A3B-GGUF) instead of Inkling 2 Mini; its experts
                     stay in system RAM (Q2: 12.8 GiB, Q4: 20.4 GiB) with a hot-expert cache on the card
  --models-dir DIR   where to download models (default: $DATA/models)
  --ctx N            context length (default: the card's profile)
  --kv-bits 4|8      K/V cache precision (default: the card's profile)
  --port N           server port (default: 8082)
  --no-dflash2       skip the DFlash2 draft model (speculative decoding; ~1 GB download, 0.3 GB of VRAM)
  --no-deps          do not install packages, only check
  --no-service       do not write the systemd service
  --no-start         write the service but do not start it
  --no-opencode      do not touch the opencode config
  -y, --yes          accept the defaults, ask nothing
  --build-only       install the build tools and build the engine, nothing else (no GPU needed)
  --list-cards       show the card profiles and exit
EOF
}

while [ $# -gt 0 ]; do
  case $1 in
    --card) card=$2; shift ;;
    --setup) setup=$2; shift ;;
    --dual) tp=1 ;;
    --docker) route=docker ;;
    --build-image) build_image=1 ;;
    --native) route=native ;;
    --model) model_set=1; case $2 in qwen4|Qwen4) family=qwen4 ;; inkling) family=inkling ;; *) model=$2 ;; esac; shift ;;
    --models-dir) models_dir=$2; shift ;;
    --ctx) ctx=$2; shift ;;
    --kv-bits) kv=$2; shift ;;
    --port) port=$2; shift ;;
    --no-dflash2) dflash2=0 ;;
    --no-deps) deps=0 ;;
    --no-service) service=0 ;;
    --no-start) start=0 ;;
    --no-opencode) opencode=0 ;;
    -y|--yes) yes=1 ;;
    --build-only) build_only=1 ;;
    --list-cards) list=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done

case ${model##*/} in Qwen4*|qwen4*) family=qwen4 ;; esac
# --setup names one model's recipes: q2 / q4 are Qwen4's, vram / offload / dual Inkling's
case $setup in q2|q4) [ $model_set = 1 ] || family=qwen4; model_set=1 ;; vram|offload|dual) model_set=1 ;; esac

# ------------------------------------------------------------------------------------------------------
# helpers

if [ -t 1 ]; then B=$'\e[1m' G=$'\e[32m' Y=$'\e[33m' R=$'\e[31m' N=$'\e[0m'; else B="" G="" Y="" R="" N=""; fi
step() { echo; echo "${B}==> $*${N}"; }
ok() { echo "  ${G}ok${N} $*"; }
warn() { echo "  ${Y}warning:${N} $*"; }
die() { echo "${R}error:${N} $*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }
get_dflash2() {  # DIR: the DFlash2 draft model (config.json + model.safetensors) in DIR, checked against the pinned
  # hashes; reuses a verified copy from the other route's folder (hard link, or a copy across filesystems)
  local dir=$1 f n sha o
  mkdir -p "$dir"
  for n in config.json:$DFLASH2_CONFIG_SHA model.safetensors:$DFLASH2_WEIGHTS_SHA; do
    sha=${n#*:} n=${n%%:*} f=$dir/$n
    if [ -f "$f" ] && echo "$sha  $f" | sha256sum -c --status; then continue; fi
    for o in "$DATA/dflash2/$n" "$models_dir/dflash2/$n"; do
      if [ "$o" != "$f" ] && [ -f "$o" ] && echo "$sha  $o" | sha256sum -c --status; then ln -f "$o" "$f" 2>/dev/null || cp "$o" "$f"; break; fi
    done
    [ -f "$f" ] && echo "$sha  $f" | sha256sum -c --status && continue
    echo "  downloading the DFlash2 draft model's $n ($DFLASH2_REPO; resumes if interrupted)"
    curl -fL --retry 5 -C - -o "$f.part" "https://huggingface.co/$DFLASH2_REPO/resolve/$DFLASH2_REV/$n" || return 1
    if ! echo "$sha  $f.part" | sha256sum -c --status; then rm -f "$f.part"; return 1; fi
    mv "$f.part" "$f"
  done
}
qwen4_size() {  # FILE: its size on Hugging Face (0 when offline)
  curl -fsSL "https://huggingface.co/api/models/$QWEN4_REPO/tree/main/UD-$quant" 2>/dev/null |
    python3 -c "import json,sys; print(next((f.get('size',0) for f in json.load(sys.stdin) if f['path'].endswith('/$1')),0))" 2>/dev/null || echo 0
}
qwen4_files() {  # DIR: both files of the Qwen4 quant in DIR (downloads what is missing; the second file, the n-gram
  # table, is the same for every quant: an existing copy is linked instead of downloaded)
  local dir=$1 f o sz
  mkdir -p "$dir"
  if [ ! -f "$dir/$gguf2_name" ]; then
    for o in "$dir"/Qwen4-35B-A3B-UD-*-00002-of-00002.gguf "$models_dir"/*/Qwen4-35B-A3B-UD-*-00002-of-00002.gguf \
             "$HOME"/.local/share/llama.cpp/models/*/Qwen4-35B-A3B-UD-*-00002-of-00002.gguf; do
      [ -f "$o" ] && [ "$(stat -c %s "$o")" = 11520258240 ] || continue
      cp --reflink=auto "$o" "$dir/$gguf2_name" 2>/dev/null || ln -f "$o" "$dir/$gguf2_name" 2>/dev/null || continue
      ok "n-gram table: reused $o"
      break
    done
  fi
  for f in "$gguf_name" "$gguf2_name"; do
    sz=$(qwen4_size "$f")
    if [ -f "$dir/$f" ] && { [ "$sz" = 0 ] || [ "$(stat -c %s "$dir/$f")" = "$sz" ]; }; then continue; fi
    echo "  downloading $f ($((sz >> 20)) MiB) to $dir (resumes if interrupted)"
    curl -fL --retry 5 -C - -o "$dir/$f.part" "https://huggingface.co/$QWEN4_REPO/resolve/main/UD-$quant/$f" ||
      die "download failed: run install.sh again to resume"
    mv "$dir/$f.part" "$dir/$f"
  done
}
ask() {  # ask "question" default(y/n) -> 0 for yes
  local a d=$2
  if [ $yes = 1 ]; then [ "$d" = y ]; return; fi
  read -r -p "  $1 [$( [ "$d" = y ] && echo Y/n || echo y/N )] " a
  a=${a:-$d}
  [[ $a =~ ^[Yy] ]]
}

profiles() { grep -v '^#' "$REPO/cards.tsv" | grep -v '^[[:space:]]*$'; }
field() {  # field ID COLUMN
  profiles | awk -F'\t' -v id="$1" -v c="$2" '$1 == id { print $c }'
}

q4profiles() { grep -v '^#' "$REPO/cards-qwen4.tsv" | grep -v '^[[:space:]]*$'; }
q4field() {  # q4field ID COLUMN (cards-qwen4.tsv)
  q4profiles | awk -F'\t' -v id="$1" -v c="$2" '$1 == id { print $c }'
}

if [ "${list:-0}" = 1 ] && [ $family = qwen4 ]; then
  printf '%-6s %-22s  %-26s  %s\n' card name "Q2 (--setup q2)" "Q4 (--setup q4)"
  while IFS=$'\t' read -r id q2c q2k q2s q4c q4k q4s _; do
    name=$(field "$id" 9)
    if [ "$q2c" = - ]; then printf '%-6s %-22s  none yet (integrated GPU: its memory is the system'"'"'s)\n' "$id" "$name"; continue; fi
    printf '%-6s %-22s  UD-Q2_K_XL %5dk %s-bit %-9s  UD-Q4_K_XL %5dk %s-bit %s\n' "$id" "$name" $((q2c / 1024)) "$q2k" "$q2s" \
      $((q4c / 1024)) "$q4k" "$q4s"
  done < <(q4profiles)
  echo "two of the same card: add --dual (EXPERIMENTAL: either recipe split across both cards, same context)"
  exit 0
fi
if [ "${list:-0}" = 1 ]; then
  printf '%-6s %-22s  %-34s  %s\n' card name "full VRAM (--setup vram)" "offload (--setup offload)"
  profiles | awk -F'\t' '{ where = $13 == "none" ? "nothing offloaded (shared memory)" : "experts of layers " $13 " in RAM"
    printf "%-6s %-22s  %-8s %5dk %s-bit %-10s  %-8s %5dk %s-bit, %s, %s\n",
    $1, $9, $4, $6 / 1024, $5, $7, $10, $12 / 1024, $11, where, $14
    if ($15 != "" && $15 != "-") printf "%-6s %-22s  two cards (--setup dual, EXPERIMENTAL): %s, %dk, %s-bit, %s\n", "", "", $15, $17 / 1024, $16, $18 }'
  exit 0
fi

[ "$(id -u)" = 0 ] && die "run this as your user, not root (it asks for sudo when it needs it)"

# ------------------------------------------------------------------------------------------------------
step "1/6 Card"

gpus=$(lspci -nn 2>/dev/null | grep -Ei 'vga|display|3d' | grep -i '8086:' || true)
detected="" ndetected=0
if [ -n "$gpus" ]; then
  while IFS=$'\t' read -r id _ _ _ _ _ _ match _; do
    if grep -Eqi "$match" <<<"$gpus"; then detected=$id; ndetected=$(grep -Eic "$match" <<<"$gpus"); break; fi
  done < <(profiles)
fi
[ -n "$gpus" ] && echo "$gpus" | sed 's/^/  found: /'
# Lunar Lake: the Arc 130V and 140V share a PCI ID (8086:64a0) and both come with 16 or 32 GB of memory, which is
# what decides the recipe (it is shared with the system): the row by memory, the GPU's name by the CPU
if [ -n "$detected" ] && [ "$(field "$detected" 2)" = lnl_m ]; then
  lnl_mem=$(awk '/MemTotal/ { printf "%d", $2 / 1048576 + 0.5 }' /proc/meminfo 2>/dev/null || echo 0)
  if [ "$lnl_mem" -lt 24 ]; then detected=lnl16
  elif grep -m1 '^model name' /proc/cpuinfo 2>/dev/null | grep -Eq 'Ultra 5 2[0-9]{2}V'; then detected=130v
  else detected=140v; fi
fi

[ $build_only = 1 ] && [ -z "$card" ] && card=${detected:-b580}
if [ -z "$card" ]; then
  if [ $yes = 1 ]; then
    [ -n "$detected" ] || die "could not detect the card: pass --card (see --list-cards)"
    card=$detected
  else
    echo
    i=0; ids=()
    while IFS=$'\t' read -r id chip vram quant kvb n status _ name _rest; do
      i=$((i + 1)); ids+=("$id")
      mark=""; [ "$id" = "$detected" ] && mark=" ${G}<- detected$([ "$ndetected" -ge 2 ] && echo " (x$ndetected)" || true)${N}"
      note=""; [ "$status" = untested ] && note=" (untested)"
      printf '  %d) %-22s %-8s %3sk context, %s-bit KV%s%s\n' $i "$name" "$quant" $((n / 1024)) "$kvb" "$note" "$mark"
    done < <(profiles)
    def=1
    for j in "${!ids[@]}"; do [ "${ids[$j]}" = "$detected" ] && def=$((j + 1)); done
    read -r -p "  Which card? [$def] " pick
    pick=${pick:-$def}
    [[ $pick =~ ^[0-9]+$ ]] && [ "$pick" -ge 1 ] && [ "$pick" -le ${#ids[@]} ] || die "no such choice: $pick"
    card=${ids[$((pick - 1))]}
  fi
fi
[ -n "$(field "$card" 1)" ] || die "unknown card '$card' (see --list-cards)"
chip=$(field "$card" 2); cname=$(field "$card" 9)
mem_gib=$(awk '/MemTotal/ { printf "%d", $2 / 1048576 + 0.5 }' /proc/meminfo 2>/dev/null || echo 0)
# the model, when no --model / --setup chose it: Inkling 2 Mini with -y, and where the card has no Qwen4 recipe
if [ $model_set = 0 ] && [ $yes = 0 ] && [ $build_only = 0 ] && [ "$(q4field "$card" 2)" != - ] && [ -n "$(q4field "$card" 2)" ]; then
  echo
  echo "  Models:"
  echo "    1) Inkling 2 Mini   (Thinking Machines Lab) all in VRAM; the fastest (B580: ~135 tok/s new code)"
  echo "    2) Qwen4-35B-A3B    (Qwen) experts in system RAM, needs 32 GB of RAM (B580: ~107 tok/s new code)"
  read -r -p "  Which model? [1] " pick
  case ${pick:-1} in 1) family=inkling ;; 2) family=qwen4 ;; *) die "no such choice: $pick" ;; esac
fi
# --dual: Inkling's two-card recipe is a setup of its own
if [ $family = inkling ] && [ $tp = 1 ]; then
  [ -z "$setup" ] || [ "$setup" = dual ] || die "--dual with Inkling: use --setup dual (its two-card recipe) instead of --setup $setup"
  setup=dual
fi
if [ $family = qwen4 ]; then
  if [ "$setup" = dual ]; then tp=1; setup=""; fi
  [ "$(q4field "$card" 2)" != - ] && [ -n "$(q4field "$card" 2)" ] ||
    die "no Qwen4 recipe for the $cname yet (an integrated GPU: its memory is the system's, the expert cache would hold the experts twice)"
  user_model=""
  if [ -n "$model" ]; then  # your own copy: its quant picks the recipe, nothing is downloaded
    user_model=$model
    case ${model##*/} in
      *Q2_K_XL*) [ -n "$setup" ] || setup=q2 ;;
      *Q4_K_XL*) [ -n "$setup" ] || setup=q4 ;;
    esac
    [[ ${model##*/} == *-00001-of-00002.gguf ]] || die "--model: give the first file of the Qwen4 GGUF (*-00001-of-00002.gguf)"
    [ -f "${model%-00001-of-00002.gguf}-00002-of-00002.gguf" ] || die "--model: the second file (${model##*/} with -00002-of-00002) must be next to it"
  fi
  if [ -z "$setup" ]; then
    setup=$(q4field "$card" 8)
    if [ $yes = 0 ] && [ $build_only = 0 ]; then
      echo
      echo "  Qwen4-35B-A3B recipes for the $cname (experts in system RAM, a hot-expert cache on the card):"
      printf '    1) Q2   UD-Q2_K_XL %5sk context, %s-bit cache   fastest; 12.8 GiB of experts in RAM, 32 GB of RAM recommended (%s)\n' \
        $(( $(q4field "$card" 2) / 1024 )) "$(q4field "$card" 3)" "$(q4field "$card" 4)"
      printf '    2) Q4   UD-Q4_K_XL %5sk context, %s-bit cache   better quality, slower; 20.4 GiB of experts in RAM, 48 GB recommended (%s)\n' \
        $(( $(q4field "$card" 5) / 1024 )) "$(q4field "$card" 6)" "$(q4field "$card" 7)"
      echo   "            (this machine has ${mem_gib} GB)"
      def=1; [ "$setup" = q4 ] && def=2
      read -r -p "  Which recipe? [$def] " pick
      case ${pick:-$def} in 1) setup=q2 ;; 2) setup=q4 ;; *) die "no such choice: $pick" ;; esac
    fi
  fi
  if [ $tp = 0 ] && [ $yes = 0 ] && [ $build_only = 0 ] && [ "$card" = "$detected" ] && [ "$ndetected" -ge 2 ]; then
    echo
    echo "  Found $ndetected ${cname}s. Split Qwen4 across two of them? (EXPERIMENTAL: each card holds half of every layer"
    echo "  and caches twice the experts; estimated ~1.3x decoding and ~1.5x prompt reading, not yet measured on real cards)"
    read -r -p "  Use two cards? [y/N] " pick
    case ${pick:-n} in y|Y|yes) tp=1 ;; esac
  fi
  case $setup in
    q2|vram) setup=q2; quant=Q2_K_XL; ctx=${ctx:-$(q4field "$card" 2)}; kv=${kv:-$(q4field "$card" 3)}; status=$(q4field "$card" 4); need_ram=20 ;;
    q4) quant=Q4_K_XL; ctx=${ctx:-$(q4field "$card" 5)}; kv=${kv:-$(q4field "$card" 6)}; status=$(q4field "$card" 7); need_ram=28 ;;
    *) die "with --model qwen4, --setup is q2 or q4" ;;
  esac
  [ "$mem_gib" -ge "$need_ram" ] || warn "the $setup recipe keeps its experts in pinned system RAM and wants >= $need_ram GB (this machine has ${mem_gib} GB)"
  offload="" dflash2=0
  [[ $kv =~ ^(4|8)$ ]] || die "--kv-bits must be 4 or 8"
  [[ $ctx =~ ^[0-9]+$ ]] && [ "$ctx" -ge 4096 ] || die "--ctx must be a number >= 4096"
  gguf_name=Qwen4-35B-A3B-UD-$quant-00001-of-00002.gguf
  gguf2_name=Qwen4-35B-A3B-UD-$quant-00002-of-00002.gguf
  if [ -n "$user_model" ]; then
    gguf_name=${user_model##*/}
    gguf2_name=${gguf_name%-00001-of-00002.gguf}-00002-of-00002.gguf
  fi
  ok "$([ $tp = 1 ] && echo "2x " || true)$cname, Qwen4-35B-A3B $setup recipe: UD-$quant, $((ctx / 1024))k context, $kv-bit K/V cache, chip $chip"
  if [ $tp = 1 ]; then
    if [ $build_only = 0 ] && [ "$ndetected" -lt 2 ]; then
      warn "--dual needs two ${cname}s; found ${ndetected} (the server will refuse to start with fewer than two GPUs)"
    fi
    warn "Qwen4 on two cards (tensor parallel) is EXPERIMENTAL: checked with both halves on one B580, not yet on two cards."
    warn "Please report how it runs (the server log's 'tensor parallel' line, tok/s, errors) in an issue."
  fi
  if [ "$status" = untested ]; then
    warn "this recipe has not been run on a real $cname yet; the context comes from its memory size."
    warn "If the server refuses to start or runs slowly, re-run with a smaller --ctx."
  fi
elif [ -z "$setup" ]; then
  if [ $yes = 1 ] || [ $build_only = 1 ]; then
    setup=vram
  else
    echo
    echo "  Setups for the $cname:"
    printf '    1) Full VRAM   %-8s %5sk context, %s-bit cache   everything on the card: fastest (%s)\n' \
      "$(field "$card" 4)" $(( $(field "$card" 6) / 1024 )) "$(field "$card" 5)" "$(field "$card" 7)"
    if [ "$(field "$card" 13)" = none ]; then  # integrated GPU (Lunar Lake): its memory is the system's
      printf '    2) Longer ctx  %-8s %5sk context, %s-bit cache   a smaller quant, longer conversations (%s)\n' \
        "$(field "$card" 10)" $(( $(field "$card" 12) / 1024 )) "$(field "$card" 11)" "$(field "$card" 14)"
    else
      printf '    2) Offload     %-8s %5sk context, %s-bit cache   better quant or more context, about half the\n' \
        "$(field "$card" 10)" $(( $(field "$card" 12) / 1024 )) "$(field "$card" 11)"
      printf '                   generation speed: part of the experts in system RAM, needs ~32 GB of RAM (%s)\n' "$(field "$card" 14)"
      echo   "                   (this machine has ${mem_gib} GB)"
    fi
    dual_ok=0
    if [ "$card" = "$detected" ] && [ "$ndetected" -ge 2 ] && [ "$(field "$card" 15)" != "-" ] && [ -n "$(field "$card" 15)" ]; then
      dual_ok=1
      printf '    3) Two cards   %-8s %5sk context, %s-bit cache   EXPERIMENTAL: the model split across both cards\n' \
        "$(field "$card" 15)" $(( $(field "$card" 17) / 1024 )) "$(field "$card" 16)"
      echo   "                   (found $ndetected); a better quant and more context, run on two Pro B70s"
    fi
    read -r -p "  Which setup? [1] " pick
    case ${pick:-1} in
      1) setup=vram ;; 2) setup=offload ;;
      3) [ $dual_ok = 1 ] || die "no such choice: $pick"; setup=dual ;;
      *) die "no such choice: $pick" ;;
    esac
  fi
fi
if [ $family = inkling ]; then
case $setup in
  vram)
    quant=$(field "$card" 4); status=$(field "$card" 7); offload=""
    ctx=${ctx:-$(field "$card" 6)}; kv=${kv:-$(field "$card" 5)} ;;
  offload)
    quant=$(field "$card" 10); status=$(field "$card" 14); offload=$(field "$card" 13)
    ctx=${ctx:-$(field "$card" 12)}; kv=${kv:-$(field "$card" 11)}
    [ "$offload" = none ] || [ "$mem_gib" -ge 28 ] || warn "the offload setup keeps ~8-9 GB of experts in RAM and wants ~32 GB in total; this machine has ${mem_gib} GB" ;;
  dual)
    tp=1
    quant=$(field "$card" 15); status=$(field "$card" 18); offload=""
    [ -n "$quant" ] && [ "$quant" != "-" ] || die "the $cname has no two-card recipe"
    ctx=${ctx:-$(field "$card" 17)}; kv=${kv:-$(field "$card" 16)}
    if [ $build_only = 0 ] && [ "$ndetected" -lt 2 ]; then
      warn "--setup dual needs two ${cname}s; found ${ndetected} (the server will refuse to start with fewer than two GPUs)"
    fi
    warn "two cards (tensor parallel) is EXPERIMENTAL: run on two Arc Pro B70s, not yet on other cards."
    warn "Please report how it runs (the server log's 'tensor parallel' line, tok/s, errors) in an issue." ;;
  *) die "--setup must be vram, offload or dual" ;;
esac
[[ $kv =~ ^(4|8)$ ]] || die "--kv-bits must be 4 or 8"
[[ $ctx =~ ^[0-9]+$ ]] && [ "$ctx" -ge 4096 ] || die "--ctx must be a number >= 4096"
gguf_name=Inkling-2-Mini-UD-$quant.gguf
ok "$([ "$setup" = dual ] && echo "2x " || true)$cname, $setup setup: $gguf_name, $((ctx / 1024))k context, $kv-bit K/V cache, chip $chip${offload:+, experts of layers $offload in RAM}"
if [ "$status" = untested ]; then
  warn "this profile has not been run on $([ "$setup" = dual ] && echo "two real ${cname}s" || echo "a real $cname") yet; the numbers come from its memory size."
  warn "If the server refuses to start for lack of VRAM, re-run with a smaller --ctx or --kv-bits 4."
fi
fi  # family inkling
if [ -n "$detected" ] && [ "$detected" != "$card" ]; then
  warn "the detected card is '$detected', not '$card'"
fi

# ------------------------------------------------------------------------------------------------------
# how to run it: natively (build here) or in Docker (compose.yaml: only Docker on the host). Docker is offered
# when it works without sudo, and recommended where the native route cannot work (Debian: no Intel GPU
# compute runtime packages; unknown distributions).
docker_ok=0
docker compose version >/dev/null 2>&1 && docker info >/dev/null 2>&1 && docker_ok=1
os_id=$( (. /etc/os-release 2>/dev/null; echo "${ID:-}") )
native_hard=0
case $os_id in arch|cachyos|endeavouros|manjaro|ubuntu|fedora|pop|linuxmint) ;; *) native_hard=1 ;; esac
grep -qsE '^ID_LIKE=.*(arch|ubuntu|fedora)' /etc/os-release && native_hard=0
[ "$os_id" = debian ] && native_hard=1
if [ $build_only = 1 ]; then
  route=native
elif [ -z "$route" ]; then
  if [ $docker_ok = 1 ] && [ $yes = 0 ]; then
    def=1; [ $native_hard = 1 ] && def=2
    echo
    echo "  How should ArcAngel run?"
    echo "    1) Natively   builds the engine here; installs Intel's compiler and GPU runtime (~8 GB)"
    echo "    2) In Docker  builds an image (compose.yaml); nothing but Docker on this machine, same speed"
    [ $native_hard = 1 ] && echo "                  (recommended here: this distribution has no Intel GPU runtime packages)"
    read -r -p "  Which? [$def] " pick
    case ${pick:-$def} in 1) route=native ;; 2) route=docker ;; *) die "no such choice: $pick" ;; esac
  else
    route=native
  fi
fi
if [ "$route" = docker ]; then
  [ $docker_ok = 1 ] || die "the Docker route needs Docker with the compose plugin, usable without sudo (add yourself to the 'docker' group, or use rootless Docker)"
  [ "$port" = 8082 ] || warn "the Docker route publishes port 8082 (set in compose.yaml); --port is ignored"
  port=8082
fi

# ------------------------------------------------------------------------------------------------------
# the plan: everything the installer will do, confirmed once (then no more questions)
if [ $yes = 0 ] && [ $build_only = 0 ]; then
  have_model=""
  if [ -n "$model" ]; then have_model=$model; else
    for d in "$models_dir" "$HOME/.local/share/llama.cpp/models" "$HOME/models" "$models_dir/Qwen4-35B-A3B" \
             "$HOME/.local/share/llama.cpp/models/Qwen4-35B-A3B"; do
      [ -f "$d/$gguf_name" ] && { have_model=$d/$gguf_name; break; }
    done
  fi
  echo
  echo "${B}==> Plan${N}"
  echo "  release:   ArcAngel ${version:-?}, $channel$([ "$channel" = nightly ] && echo " (new features, some experimental; 'git checkout main' for the stable release)" || true)"
  if [ $family = qwen4 ]; then
    echo "  setup:     $([ $tp = 1 ] && echo "2x " || true)$cname, Qwen4-35B-A3B $setup: UD-$quant, $((ctx / 1024))k context, $kv-bit K/V cache, experts in system RAM + a hot-expert cache$([ $tp = 1 ] && echo ", split across both cards (EXPERIMENTAL)" || true)"
  else
  echo "  setup:     $([ "$setup" = dual ] && echo "2x " || true)$cname, $setup: $quant, $((ctx / 1024))k context, $kv-bit K/V cache${offload:+, experts of layers $offload in RAM}$([ "$setup" = dual ] && echo ", split across both cards (EXPERIMENTAL)" || true)"
  fi
  echo "  runs:      $([ "$route" = docker ] && echo "in Docker (compose.yaml, settings in $REPO/.env)" || echo natively)"
  if [ -n "$have_model" ]; then
    echo "  model:     use $have_model"
  elif [ $family = qwen4 ]; then
    sz=$(qwen4_size "$gguf_name")
    echo "  model:     download $gguf_name ($(awk -v b="$sz" 'BEGIN { printf "%.1f", b / 1e9 }') GB) and the shared n-gram table"
    echo "             (11.5 GB, reused if another Qwen4 quant has it) to $models_dir/Qwen4-35B-A3B"
  else
    sz=$(curl -fsSL "https://huggingface.co/api/models/$GGUF_REPO/tree/main" 2>/dev/null |
         python3 -c "import json,sys; print(next((f.get('size',0) for f in json.load(sys.stdin) if f['path']=='$gguf_name'),0))" 2>/dev/null || echo 0)
    echo "  model:     download $gguf_name ($(awk -v b="$sz" 'BEGIN { printf "%.1f", b / 1e9 }') GB) to $models_dir"
  fi
  if [ $dflash2 = 1 ]; then
    d2plan=$DATA/dflash2
    [ "$route" = docker ] && d2plan="the model's folder (mounted in the container)"
    echo "  drafter:   DFlash2 for speculative decoding (1.0 GB, 0.3 GB of VRAM) in $d2plan (--no-dflash2 skips it)"
  fi
  if [ "$route" = docker ]; then
    if [ $build_image = 1 ]; then
      echo "  image:     build the arcangel image for $chip from this checkout (docker compose build, a few minutes)"
    else
      echo "  image:     pull $IMAGE (built and signed by GitHub Actions from the $([ "${IMAGE##*:}" = nightly ] && echo nightly || echo main) branch); if that fails, build it here"
    fi
  else
    echo "  packages:  install the compiler / GPU runtime if missing (your package manager, asks for your password)"
    echo "  build:     compile the engine for $chip (a few minutes)"
  fi
  if [ $service = 1 ] && command -v systemctl >/dev/null 2>&1; then
    echo "  service:   'arcangel' (systemd user service), API on http://127.0.0.1:$port/v1, started at the end"
  fi
  if [ $opencode = 1 ] && { [ -f "$OPENCODE_JSON" ] || command -v opencode >/dev/null 2>&1; }; then
    echo "  opencode:  add the model to $OPENCODE_JSON (a backup is kept)"
  fi
  echo
  if [ $service = 1 ] && command -v systemctl >/dev/null 2>&1; then
    if ask "Start ArcAngel automatically when you log in? (it holds most of the card's memory while running)" n; then
      autostart=1; else autostart=0; fi
  fi
  ask "Go ahead?" y || { echo "  nothing changed"; exit 0; }
  yes=1  # confirmed: no more questions from here on
fi

if [ "$route" = native ]; then
# ------------------------------------------------------------------------------------------------------
step "2/6 Build tools and GPU runtime"

# distribution family from /etc/os-release: arch, debian (Ubuntu, Debian, Mint, Pop!_OS...), fedora, or other
distro=other
if [ -r /etc/os-release ]; then
  ids=$(. /etc/os-release; echo "${ID:-} ${ID_LIKE:-}")
  case " $ids " in
    *" arch "*|*" archlinux "*) distro=arch ;;
    *" debian "*|*" ubuntu "*) distro=debian ;;
    *" fedora "*|*" rhel "*) distro=fedora ;;
  esac
fi

ldcache=$( { ldconfig -p || /sbin/ldconfig -p; } 2>/dev/null || true)
libfound() { [[ $ldcache == *"$1"* ]] || compgen -G "/usr/lib*/$1*" >/dev/null || compgen -G "/usr/lib/*/$1*" >/dev/null; }
missing_deps() {
  missing=()
  [ -x "$ONEAPI_ROOT/compiler/latest/bin/icpx" ] || have icpx || missing+=(oneapi-compiler)
  have ocloc || missing+=(ocloc)
  libfound libze_loader.so || missing+=(level-zero)
  libfound libze_intel_gpu.so || missing+=(gpu-compute-runtime)
  have cmake || missing+=(cmake)
  have python3 || missing+=(python3)
  have curl || missing+=(curl)
  have git || missing+=(git)
  have python3 && { python3 -c 'import venv, ensurepip' 2>/dev/null || missing+=(python3-venv); }
  return 0
}

# the package-manager command that installs what missing_deps found (for --no-deps, which installs nothing)
deps_cmd() {
  local m pk=()
  for m in "${missing[@]}"; do
    case $distro:$m in
      debian:oneapi-compiler) pk+=(intel-oneapi-compiler-dpcpp-cpp) ;;  # from Intel's oneAPI apt repository
      debian:ocloc) pk+=(intel-ocloc) ;;
      debian:level-zero) pk+=(libze1) ;;
      debian:gpu-compute-runtime) pk+=(libze-intel-gpu1) ;;
      fedora:oneapi-compiler) pk+=(intel-oneapi-compiler-dpcpp-cpp) ;;  # from Intel's oneAPI yum repository
      fedora:ocloc) pk+=(intel-ocloc) ;;
      fedora:level-zero) pk+=(oneapi-level-zero) ;;
      fedora:gpu-compute-runtime) pk+=(intel-compute-runtime) ;;
      fedora:python3-venv) pk+=(python3) ;;
      arch:oneapi-compiler) pk+=(intel-oneapi-dpcpp-cpp) ;;
      arch:ocloc|arch:gpu-compute-runtime) pk+=(intel-compute-runtime) ;;
      arch:level-zero) pk+=(level-zero-loader) ;;
      arch:python3|arch:python3-venv) pk+=(python) ;;
      *) pk+=("$m") ;;
    esac
  done
  have ninja || case $distro in arch) pk+=(ninja) ;; *) pk+=(ninja-build) ;; esac  # optional: faster builds
  # shellcheck disable=SC2046
  set -- $(printf '%s\n' "${pk[@]}" | awk '!seen[$0]++')
  case $distro in
    debian) echo "sudo apt-get install $*" ;;
    fedora) echo "sudo dnf install $*" ;;
    arch) echo "sudo pacman -S --needed $*" ;;
  esac
  [[ $distro != arch && " $* " == *" intel-oneapi-"* ]] &&
    echo "    (intel-oneapi-* comes from Intel's oneAPI repository: install.sh without --no-deps adds it)"
  return 0
}

install_deps() {
  case $distro in
    arch)
      sudo pacman -S --needed --noconfirm intel-oneapi-dpcpp-cpp intel-compute-runtime level-zero-loader \
        cmake ninja python curl git pciutils ;;
    debian)
      # oneAPI from Intel's apt repository; the GPU runtime (Level Zero, ocloc) from the distribution, which
      # has Battlemage support from Ubuntu 25.04 / Debian 13; on Ubuntu 24.04 from Intel's graphics PPA
      sudo apt-get update
      sudo apt-get install -y ca-certificates curl gpg git cmake ninja-build python3 python3-venv pciutils
      if [ ! -f /etc/apt/sources.list.d/oneAPI.list ]; then
        curl -fsSL https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB |
          gpg --dearmor | sudo tee /usr/share/keyrings/oneapi-archive-keyring.gpg >/dev/null
        echo "deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main" |
          sudo tee /etc/apt/sources.list.d/oneAPI.list >/dev/null
      fi
      local ver; ver=$(. /etc/os-release; echo "${ID:-}:${VERSION_ID:-}")
      if [ "$ver" = "ubuntu:24.04" ] && ! compgen -G "/etc/apt/sources.list.d/*kobuk*" >/dev/null; then
        sudo apt-get install -y software-properties-common
        sudo add-apt-repository -y ppa:kobuk-team/intel-graphics
      fi
      sudo apt-get update
      sudo apt-get install -y intel-oneapi-compiler-dpcpp-cpp
      # GPU runtime: Level Zero loader + Intel's driver + ocloc and the graphics compiler it loads (ocloc does
      # not depend on libigc2 on every release, so it is listed)
      local want=(libze1 libze-intel-gpu1 intel-ocloc libigc2 libigdfcl2) have_pkgs=() p
      for p in "${want[@]}"; do apt-cache show "$p" >/dev/null 2>&1 && have_pkgs+=("$p"); done
      if [[ " ${have_pkgs[*]} " != *" libze-intel-gpu1 "* ]] || [[ " ${have_pkgs[*]} " != *" intel-ocloc "* ]]; then
        die "this distribution has no packages for the Intel GPU compute runtime (libze-intel-gpu1, intel-ocloc).
  Debian 13 does not ship it: install Intel's release packages from https://github.com/intel/compute-runtime/releases
  (and the matching intel-graphics-compiler), then run install.sh again, or run it with --docker (only
  Docker needed on the host). Ubuntu 24.04+ works out of the box."
      fi
      sudo apt-get install -y "${have_pkgs[@]}" ;;
    fedora)
      if [ ! -f /etc/yum.repos.d/oneAPI.repo ]; then
        sudo tee /etc/yum.repos.d/oneAPI.repo >/dev/null <<'REPO'
[oneAPI]
name=Intel oneAPI repository
baseurl=https://yum.repos.intel.com/oneapi
enabled=1
gpgcheck=1
repo_gpgcheck=1
gpgkey=https://yum.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB
REPO
      fi
      sudo dnf install -y intel-oneapi-compiler-dpcpp-cpp intel-compute-runtime oneapi-level-zero intel-ocloc \
        cmake ninja-build python3 curl git pciutils ;;
  esac
}

missing_deps
if [ ${#missing[@]} -gt 0 ]; then
  warn "missing: ${missing[*]}"
  if [ $distro = other ]; then
    cat <<EOF
  Unknown distribution: install these yourself, then run install.sh again (or run install.sh --docker,
  which needs nothing but Docker on this machine):
    - Intel oneAPI DPC++/C++ compiler 2025.1 or newer (icpx):
      https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler-download.html
    - the Intel GPU compute runtime with Level Zero and ocloc
    - cmake, python3 with venv, curl, git
EOF
    exit 1
  fi
  [ $deps = 1 ] || die "install them and run install.sh again (--no-deps was given):
    $(deps_cmd)"
  echo "  ArcAngel can install them with your package manager ($distro; uses sudo, adds Intel's oneAPI repository"
  echo "  on Debian/Ubuntu/Fedora)."
  ask "Install them now?" y || die "install them and run install.sh again"
  install_deps
  ldcache=$( { ldconfig -p || /sbin/ldconfig -p; } 2>/dev/null || true)
  missing_deps
  [ ${#missing[@]} -eq 0 ] || die "still missing after installing: ${missing[*]}"
fi
[ -f "$ONEAPI_ROOT/setvars.sh" ] || die "no $ONEAPI_ROOT/setvars.sh: set ONEAPI_ROOT to your oneAPI install"
set +u
# shellcheck disable=SC1091
source "$ONEAPI_ROOT/setvars.sh" --force >/dev/null 2>&1 || true
set -u
have icpx || die "icpx not found after sourcing $ONEAPI_ROOT/setvars.sh"

# versions: oneAPI 2025.1+ (Battlemage AOT, the joint_matrix API used here), Linux 6.12+ (xe driver for Battlemage)
icpx_ver=$(icpx --version 2>/dev/null | sed -n 's/.*Compiler \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -1)
if [ -n "$icpx_ver" ] && ! printf '%s\n%s\n' 2025.1 "$icpx_ver" | sort -V -C; then
  die "oneAPI compiler $icpx_ver is too old: ArcAngel needs 2025.1 or newer"
fi
ok "oneAPI compiler ${icpx_ver:-?}, ocloc, Level Zero, cmake, python"

# oneMKL (installed by default): the prompt path's matrix multiplies through its SYCL BLAS read prompts ~2.5x faster;
# if it cannot be installed (or with --no-deps) ArcAngel builds with its own kernels
mkl_found() { compgen -G "$ONEAPI_ROOT/mkl/*/lib/libmkl_sycl_blas.so*" >/dev/null; }
if ! mkl_found; then
  mkl_pkg=""
  case $distro in
    arch) mkl_pkg=intel-oneapi-mkl-sycl ;;
    debian|fedora) mkl_pkg=intel-oneapi-mkl-sycl-devel ;;  # from Intel's oneAPI repository
  esac
  if [ -n "$mkl_pkg" ] && [ $deps = 1 ]; then
    echo "  installing oneMKL ($mkl_pkg, ~2 GB on disk): ~2.5x faster prompt reading"
    case $distro in
      arch) sudo pacman -S --needed --noconfirm "$mkl_pkg" ;;
      debian) sudo apt-get install -y "$mkl_pkg" ;;
      fedora) sudo dnf install -y "$mkl_pkg" ;;
    esac || warn "installing $mkl_pkg failed"
    set +u
    # shellcheck disable=SC1091
    source "$ONEAPI_ROOT/setvars.sh" --force >/dev/null 2>&1 || true
    set -u
  fi
fi
if mkl_found; then
  ok "oneMKL (fast prompt reading)"
else
  warn "no oneMKL: building without it (prompts read ~2.5x slower)${mkl_pkg:+; install $mkl_pkg and run install.sh again}"
fi

if [ $build_only = 0 ]; then
  kver=$(uname -r | sed 's/[^0-9.].*//')
  if ! printf '%s\n%s\n' 6.12 "$kver" | sort -V -C; then
    warn "Linux $kver: Battlemage needs 6.12 or newer for full support (xe driver); update the kernel if the GPU is not found"
  fi
  # the Intel GPU's kernel driver
  if have lspci; then
    for dev in $(lspci -Dn 2>/dev/null | awk '$2 ~ /^03/ && $3 ~ /^8086:/ {print $1}'); do
      drv=$(basename "$(readlink -f "/sys/bus/pci/devices/$dev/driver" 2>/dev/null)" 2>/dev/null || true)
      case $drv in
        xe|i915) ;;
        "") warn "no kernel driver bound to the Intel GPU at $dev: needs Linux 6.12+ with the xe driver and GPU firmware (linux-firmware)" ;;
        *) warn "the Intel GPU at $dev uses the '$drv' driver; ArcAngel needs xe (or i915)" ;;
      esac
    done
  fi
  rnode=$(ls /dev/dri/renderD* 2>/dev/null | head -1 || true)
  if [ -z "$rnode" ]; then
    die "no /dev/dri/renderD* device: the GPU driver is not loaded (needs Linux 6.12+ with the xe driver and linux-firmware)"
  elif ! [ -r "$rnode" ] || ! [ -w "$rnode" ]; then
    die "no access to $rnode: add yourself to the 'render' group (sudo usermod -aG render \$USER) and log in again"
  fi
  # the compute runtime must see the card before anything big is downloaded
  if have sycl-ls; then
    l0=$(sycl-ls 2>/dev/null | grep '^\[level_zero:gpu\]' || true)
    if [ -z "$l0" ]; then
      die "the GPU is not visible to Level Zero (sycl-ls lists no level_zero:gpu): the compute runtime (intel-compute-runtime / libze-intel-gpu1) is missing or too old for Battlemage"
    fi
    echo "$l0" | sed 's/^\[level_zero:gpu\]\[level_zero:[0-9]*\] Intel(R) oneAPI Unified Runtime over Level-Zero[^,]*, /  gpu: /'
  fi
fi

# ------------------------------------------------------------------------------------------------------
if [ $build_only = 0 ]; then
step "3/6 Python environment and model"

venv=$REPO/server/.venv
if [ ! -x "$venv/bin/python" ]; then
  python3 -m venv "$venv"
fi
# a venv made by another tool (uv) may have no pip: add it
if ! "$venv/bin/python" -m pip --version >/dev/null 2>&1 && ! "$venv/bin/python" -m ensurepip -q >/dev/null 2>&1; then
  rm -rf "$venv" && python3 -m venv "$venv"  # ArcAngel's own environment: rebuild it with pip
fi
"$venv/bin/python" -m pip install -q --disable-pip-version-check -r "$REPO/server/requirements.txt"
ok "server environment ($venv)"

assets=$DATA/assets
mkdir -p "$assets"
fetch_asset() {  # NAME SHA
  local f=$assets/$1
  if [ -f "$f" ] && echo "$2  $f" | sha256sum -c --status; then return; fi
  curl -fsSL --retry 3 -o "$f.part" "https://huggingface.co/$BASE_REPO/resolve/main/$1"
  if ! echo "$2  $f.part" | sha256sum -c --status; then
    die "SHA-256 checksum mismatch for $1; refusing to install it"
  fi
  mv "$f.part" "$f"
}
if [ $family = qwen4 ]; then
  assets=""  # the server builds Qwen4's tokenizer and chat template from the GGUF
  if [ -z "$model" ]; then
    for d in "$models_dir/Qwen4-35B-A3B" "$HOME/.local/share/llama.cpp/models/Qwen4-35B-A3B" "$models_dir" "$HOME/models"; do
      if [ -f "$d/$gguf_name" ]; then model=$d/$gguf_name; break; fi
    done
  fi
  [ -n "$model" ] || model=$models_dir/Qwen4-35B-A3B/$gguf_name
  if [ -n "$user_model" ]; then
    ok "using $model"
  else
    [ -f "$model" ] || ask "Download Qwen4-35B-A3B UD-$quant now?" y || die "nothing downloaded; pass --model FILE to use your own copy"
    qwen4_files "$(dirname "$model")"
    ok "$model"
  fi
else
fetch_asset tokenizer.json $TOKENIZER_SHA
fetch_asset chat_template.jinja "$(<"$REPO/server/chat_template.sha256")"
ok "tokenizer and chat template ($assets)"
fi

if [ $family = inkling ]; then
if [ -z "$model" ]; then
  # reuse a copy that is already on disk (llama.cpp's model folder, the Hugging Face cache, models_dir)
  for d in "$models_dir" "$HOME/.local/share/llama.cpp/models" "$HOME/models" "$HOME/.cache/llama.cpp"; do
    if [ -f "$d/$gguf_name" ]; then model=$d/$gguf_name; break; fi
  done
  hfc=$(ls -d "${HF_HOME:-$HOME/.cache/huggingface}"/hub/models--unsloth--Inkling-2-Mini-GGUF/snapshots/*/"$gguf_name" 2>/dev/null | head -1 || true)
  [ -z "$model" ] && [ -n "$hfc" ] && model=$hfc
fi
size=$(curl -fsSL "https://huggingface.co/api/models/$GGUF_REPO/tree/main" 2>/dev/null |
       python3 -c "import json,sys; print(next((f.get('size',0) for f in json.load(sys.stdin) if f['path']=='$gguf_name'),0))" 2>/dev/null || echo 0)
if [ -n "$model" ]; then
  [ -f "$model" ] || die "no such file: $model"
  if [ "$size" -gt 0 ] && [ "$(stat -c %s "$model")" != "$size" ]; then
    warn "$model is $(stat -c %s "$model") bytes, Hugging Face has $size: incomplete or a different version?"
  fi
  ok "using $model"
else
  mkdir -p "$models_dir"
  free_b=$(df -B1 --output=avail "$models_dir" | tail -1)
  [ "$size" -gt 0 ] && [ "$free_b" -lt $((size + (1 << 30))) ] &&
    die "$gguf_name needs $((size >> 30)) GiB, $models_dir has $((free_b >> 30)) GiB free (use --models-dir)"
  echo "  downloading $gguf_name ($((size >> 20)) MiB) to $models_dir (resumes if interrupted)"
  ask "Download it now?" y || die "nothing downloaded; pass --model FILE to use your own copy"
  "$venv/bin/python" -m pip install -q --disable-pip-version-check huggingface_hub
  "$venv/bin/hf" download "$GGUF_REPO" "$gguf_name" --local-dir "$models_dir" >/dev/null
  model=$models_dir/$gguf_name
  [ "$size" -gt 0 ] && [ "$(stat -c %s "$model")" != "$size" ] && die "download incomplete: run install.sh again to resume"
  ok "$model"
fi
fi  # inkling model

# the DFlash2 draft model, for speculative decoding
if [ $dflash2 = 1 ]; then
  if get_dflash2 "$DATA/dflash2"; then ok "DFlash2 draft model ($DATA/dflash2)"; else
    warn "could not download the DFlash2 draft model (checksum or network): continuing without it (run install.sh again to retry)"
    dflash2=0
  fi
fi

fi  # build_only

# ------------------------------------------------------------------------------------------------------
step "4/6 Build (kernels compiled ahead of time for $chip; takes a few minutes)"

gen=(); have ninja && gen=(-G Ninja)
build=$REPO/build
if [ -f "$build/CMakeCache.txt" ] && ! grep -q "^INK_AOT_TARGETS:STRING=$chip\$" "$build/CMakeCache.txt"; then
  rm -rf "$build"  # built for another chip
fi
cmake -S "$REPO" -B "$build" "${gen[@]}" -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release \
  -DINK_AOT_TARGETS="$chip" >/dev/null
cmake --build "$build" --target inkling ink-probe bench-decode bench-prefill test-forward -j"$(nproc)" |
  grep -Ev '^\[|^ninja: |^Build succeeded|^Compilation from IR|^$' || true
[ -f "$build/libinkling.so" ] || die "build failed (run: cmake --build $build)"
ok "$build/libinkling.so"
if [ $build_only = 1 ]; then
  echo; echo "${B}Built.${N} (--build-only: no model, service or opencode set up)"
  exit 0
fi

# check the formats and the card's memory against the model (reads the header, moves ~64 MiB through the GPU)
export LD_LIBRARY_PATH=$ONEAPI_ROOT/compiler/latest/lib:$ONEAPI_ROOT/tbb/latest/lib:$ONEAPI_ROOT/umf/latest/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
if [ $family = qwen4 ]; then
  python3 - "$quant" "$ctx" "$kv" <<'PY' || true
import sys
quant, ctx, bits = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
w, slot = (2.32, 0.0514) if quant == "Q2_K_XL" else (2.64, 0.0799)
kv = ctx * (13.9e3 if bits == 8 else 8.0e3) / 2**30
print(f"  in VRAM: weights {w:.1f} GiB, {bits}-bit K/V cache {kv:.1f} GiB, buffers and margin ~1 GiB; the rest holds the hot-expert")
print(f"  cache ({slot * 1024:.0f} MB a slot; the server log's 'hot-expert cache N of 256' line shows how many fit)")
PY
else
probe=$(INK_OFFLOAD=$offload "$build/ink-probe" "$model" 2>&1) || {
  echo "$probe" | tail -5 | sed 's/^/    /'
  die "ink-probe failed: unsupported model file or no usable GPU (see above)"
}
echo "$probe" | grep -E '^device:' | sed 's/^/  /'
# VRAM estimate: weights + K/V cache (8 full-attention slots; the sliding-window slots are small) + ~0.45 GiB
# of prompt buffers at 1024-token chunks + the engine's 0.5 GiB margin
python3 - "$probe" "$ctx" "$kv" "$dflash2" "$setup" <<'PY' || true
import re, sys
probe, ctx, kv, d2 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == "1"
dual = sys.argv[5] == "dual"
w = float(re.search(r"^weights: ([0-9.]+) GiB", probe, re.M).group(1))
off = re.search(r"^offloaded to system RAM: ([0-9.]+) GiB", probe, re.M)
if off:
    w -= float(off.group(1))
    print(f"  {float(off.group(1)):.1f} GiB of experts in system RAM (pinned)")
m = re.search(r"memory ([0-9.]+) GiB total, ([0-9.]+) GiB free", probe)
kvg = ctx * 8 * 2 * 1024 * (kv / 8 + 2 / 32) / 2**30
if dual:  # per card (card 0: half the weights plus the LM head, the drafter)
    w, kvg = w / 2 + 0.14, kvg / 2
need = w + kvg + 0.45 + 0.5 + (0.32 if d2 else 0)
print(f"  needs ~{need:.1f} GiB{' on each card' if dual else ''}: weights {w:.1f}, {kv}-bit K/V cache {kvg:.1f}, buffers and margin 0.95"
      + (", DFlash2 drafter 0.32" if d2 else ""))
if m:
    total, free = float(m.group(1)), float(m.group(2))
    print(f"  the card has {total:.1f} GiB, {free:.1f} GiB free right now")
    if need > free:
        print("  warning: that is more than is free right now. Fine if ArcAngel or another model server is running"
              " (it frees its memory when stopped); otherwise close other GPU programs, or re-run with a smaller"
              " --ctx or --kv-bits 4")
PY
fi  # probe

# ------------------------------------------------------------------------------------------------------
step "5/6 Configuration and service"

mkdir -p "$CONF_DIR"
cat > "$CONF_DIR/arcangel.env" <<EOF
# ArcAngel settings, read by $REPO/server/run.sh. Written by install.sh; edit freely.
ARCANGEL_CARD=$card
ARCANGEL_MODEL=$model
$([ $family = qwen4 ] && echo "# Qwen4-35B-A3B: tokenizer and chat template come from the GGUF (ARCANGEL_ASSETS stays unset); drafts from its MTP block" || echo "ARCANGEL_ASSETS=$assets")
ARCANGEL_CTX=$ctx
ARCANGEL_KV_BITS=$kv
ARCANGEL_SETUP=$setup
ARCANGEL_OFFLOAD=$offload
$([ $tp != 1 ] || printf '%s\n' "# EXPERIMENTAL: the model split across two cards (tensor parallel). ARCANGEL_TP_DEVS=0,1 picks the cards" \
  "# (Level Zero numbering, as ARCANGEL_DEVICE); unset: the two discrete cards with the most memory." "ARCANGEL_TP=2")
# speculative decoding: copy drafting (no extra VRAM; ~1.5x on copied code, no loss elsewhere on a B580). With
# offloading too (ARCANGEL_OFFLOAD_SPEC=0 turns it off there). Or a DSpark draft GGUF path (full VRAM only; slower than
# plain on discrete cards).
ARCANGEL_SPEC=copy
# the DFlash2 draft model: guesses new text too, checked only when its confidence says it pays (~+17% on top of copy
# drafting on a B580). "off" turns it off; the server also starts without it if it does not fit.
ARCANGEL_DFLASH2=$([ $dflash2 = 1 ] && echo "$DATA/dflash2" || echo off)
ARCANGEL_PORT=$port
ARCANGEL_REASONING=low
# ARCANGEL_STASH_RAM_GB=8   # host RAM for stashed conversations (default: a quarter of RAM)
# ARCANGEL_DEVICE=1          # pick another Level Zero GPU (default: the one with the most memory)
# ARCANGEL_CHUNK=2048        # prompt chunk in tokens (default: the largest that fits, 2048 on a Pro B70, else 1024)
# ARCANGEL_METRICS_PORT=9464 # Prometheus /metrics alone on this port (GET /metrics is on the API port too)
# ARCANGEL_METRICS_HOST=0.0.0.0 # its address (default: the API's, 127.0.0.1); the API itself stays local
# ARCANGEL_SESSION_CACHE=$HOME/.cache/arcangel/sessions # Qwen4: save long conversations, to continue after restarts
# ARCANGEL_SLEEP_IDLE_SECONDS=600 # free the card's VRAM after this long without requests; the next one reloads the model
EOF
ok "$CONF_DIR/arcangel.env"

if [ $service = 1 ] && have systemctl; then
  mkdir -p "$UNIT_DIR"
  cat > "$UNIT_DIR/arcangel.service" <<EOF
[Unit]
Description=ArcAngel: $([ $family = qwen4 ] && echo "Qwen4-35B-A3B" || echo "Inkling 2 Mini") on Intel Arc, OpenAI API on 127.0.0.1:$port
# Not started at login unless you enable it: it holds most of the card's memory while running.

[Service]
Type=simple
ExecStart=$REPO/server/run.sh
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF
  systemctl --user daemon-reload
  ok "systemd user service 'arcangel' (systemctl --user start|stop|status arcangel)"
  if [ "${autostart:-}" = 1 ] || { [ -z "${autostart:-}" ] && ask "Start ArcAngel automatically when you log in?" n; }; then
    systemctl --user enable arcangel >/dev/null 2>&1 && ok "enabled at login"
  fi
fi

fi  # native route

# ------------------------------------------------------------------------------------------------------
# the Docker route: model, .env for compose.yaml, the image, the service. compose.yaml, the Makefile and
# .env.example are used as they are; .env is created with `make .env`, and an existing one is backed up and
# only its recipe keys (MODELS_DIR, MODEL, N_CTX, KV_BITS, INK_OFFLOAD, INK_AOT_TARGETS, ARCANGEL_SPEC,
# ARCANGEL_DFLASH2) are set.
if [ "$route" = docker ]; then
step "2/6 Model"
if [ $family = qwen4 ]; then
  if [ -z "$model" ]; then
    for d in "$models_dir/Qwen4-35B-A3B" "$HOME/.local/share/llama.cpp/models/Qwen4-35B-A3B" "$models_dir" "$HOME/models"; do
      [ -f "$d/$gguf_name" ] && { model=$d/$gguf_name; break; }
    done
  fi
  [ -n "$model" ] || model=$models_dir/Qwen4-35B-A3B/$gguf_name
  [ -n "$user_model" ] || qwen4_files "$(dirname "$model")"
  ok "$model"
elif [ -z "$model" ]; then
  for d in "$models_dir" "$HOME/.local/share/llama.cpp/models" "$HOME/models"; do
    [ -f "$d/$gguf_name" ] && { model=$d/$gguf_name; break; }
  done
fi
if [ $family = qwen4 ]; then :
elif [ -n "$model" ]; then
  [ -f "$model" ] || die "no such file: $model"
  ok "using $model"
else
  mkdir -p "$models_dir"
  model=$models_dir/$gguf_name
  echo "  downloading $gguf_name to $models_dir (resumes if interrupted)"
  curl -fL --retry 5 -C - -o "$model.part" "https://huggingface.co/$GGUF_REPO/resolve/main/$gguf_name" ||
    die "download failed: run install.sh again to resume"
  mv "$model.part" "$model"
  ok "$model"
fi
model=$(realpath "$model")
# the DFlash2 draft model next to the model, inside the folder compose.yaml mounts at /models
if [ $dflash2 = 1 ]; then
  if get_dflash2 "$(dirname "$model")/dflash2"; then ok "DFlash2 draft model ($(dirname "$model")/dflash2)"; else
    warn "could not download the DFlash2 draft model (checksum or network): continuing without it (run install.sh again to retry)"
    dflash2=0
  fi
fi

step "3/6 Settings for compose.yaml ($REPO/.env)"
# the render node of the Intel GPU (the first Intel one; set RENDER_NODE in .env on multi-GPU hosts)
node=""
for r in /dev/dri/renderD*; do
  [ "$(cat "/sys/class/drm/$(basename "$r")/device/vendor" 2>/dev/null)" = 0x8086 ] && { node=$r; break; }
done
[ -n "$node" ] || die "no Intel GPU render node in /dev/dri: is the xe driver loaded (Linux 6.12+)?"
if [ -e "$REPO/.env" ]; then
  cp "$REPO/.env" "$REPO/.env.bak-arcangel"
  ok "kept your .env (backup: .env.bak-arcangel); setting only this recipe's keys"
else
  make -s -C "$REPO" .env RENDER_NODE="$node" || die "make .env failed (see above)"
  ok "created .env with make .env (your user and group, the render node $node)"
fi
set_env() {  # KEY VALUE: replace KEY=..., or uncomment "# KEY=...", or append
  local k=$1 v=$2 f=$REPO/.env
  if grep -q "^$k=" "$f"; then sed -i "s|^$k=.*|$k=$v|" "$f"
  elif grep -q "^# $k=" "$f"; then sed -i "0,/^# $k=.*/s||$k=$v|" "$f"
  else printf '%s=%s\n' "$k" "$v" >> "$f"; fi
}
unset_env() {  # KEY: comment it out
  sed -i "s|^$1=|# $1=|" "$REPO/.env"
}
set_env MODELS_DIR "$(dirname "$model")"
set_env MODEL "$(basename "$model")"
set_env N_CTX "$ctx"
set_env KV_BITS "$kv"
if [ -n "$offload" ]; then set_env INK_OFFLOAD "$offload"; else unset_env INK_OFFLOAD; fi
if [ "$chip" = bmg_g21 ]; then unset_env INK_AOT_TARGETS; else set_env INK_AOT_TARGETS "$chip"; fi
# speculative decoding: the server reads these from the container's environment
set_env ARCANGEL_SPEC copy
set_env ARCANGEL_DFLASH2 "$([ $dflash2 = 1 ] && echo /models/dflash2 || echo off)"
if [ $tp = 1 ]; then set_env ARCANGEL_TP 2; else unset_env ARCANGEL_TP; fi
# Qwen4: the server writes the tokenizer and chat template it builds from the GGUF to $XDG_CACHE_HOME/arcangel
[ $family = qwen4 ] && set_env XDG_CACHE_HOME /tmp
grep -E '^(MODELS_DIR|MODEL|N_CTX|KV_BITS|INK_OFFLOAD|INK_AOT_TARGETS|ARCANGEL_SPEC|ARCANGEL_DFLASH2|ARCANGEL_TP)=' "$REPO/.env" | sed 's/^/    /'

step "4/6 Image"
# The published image (.github/workflows/release-image.yml) is this Dockerfile built for every chip in cards.tsv;
# compose.yaml runs whatever is tagged "arcangel", so a pulled image is tagged that way. Building here is the
# fallback (offline, image not published or not public yet) and what --build-image asks for (a modified checkout).
pulled=0
if [ $build_image = 0 ]; then
  echo "  pulling $IMAGE"
  if docker pull -q "$IMAGE" >/dev/null 2>&1 && docker tag "$IMAGE" arcangel; then
    pulled=1
    ok "image arcangel ($IMAGE, $(docker image inspect -f '{{index .RepoDigests 0}}' "$IMAGE" 2>/dev/null | sed 's/.*@//' | cut -c1-19))"
  else
    warn "could not pull $IMAGE: building the image here instead (a few minutes)"
  fi
fi
if [ $pulled = 0 ]; then
  docker compose --project-directory "$REPO" build 2>&1 | grep -E '^ *(Image|#[0-9]+ ERROR|ERROR)|failed' || true
  docker image inspect arcangel >/dev/null 2>&1 || die "the image did not build (run: docker compose --project-directory $REPO build)"
  ok "image arcangel (built here for $chip)"
fi

step "5/6 Service"
mkdir -p "$CONF_DIR"
cat > "$CONF_DIR/arcangel.env" <<EOF
# ArcAngel runs in Docker: its settings are in $REPO/.env (compose.yaml). Written by install.sh.
ARCANGEL_ROUTE=docker
ARCANGEL_CARD=$card
ARCANGEL_SETUP=$setup
EOF
if [ $service = 1 ] && have systemctl; then
  mkdir -p "$UNIT_DIR"
  cat > "$UNIT_DIR/arcangel.service" <<EOF
[Unit]
Description=ArcAngel in Docker (compose.yaml in $REPO), OpenAI API on 127.0.0.1:8082
# Not started at login unless you enable it: it holds most of the card's memory while running.

[Service]
Type=simple
ExecStart=/usr/bin/env docker compose --project-directory $REPO up --no-build
ExecStop=/usr/bin/env docker compose --project-directory $REPO down
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF
  systemctl --user daemon-reload
  ok "systemd user service 'arcangel' (runs docker compose up)"
  if [ "${autostart:-}" = 1 ] || { [ -z "${autostart:-}" ] && ask "Start ArcAngel automatically when you log in?" n; }; then
    systemctl --user enable arcangel >/dev/null 2>&1 && ok "enabled at login"
  fi
else
  echo "  start it with: docker compose --project-directory $REPO up"
fi
fi  # docker route

# ------------------------------------------------------------------------------------------------------
step "6/6 opencode"

if [ $opencode = 1 ] && { [ -f "$OPENCODE_JSON" ] || have opencode; }; then
  if ask "Add ArcAngel to opencode ($OPENCODE_JSON)?" y; then
    mkdir -p "$(dirname "$OPENCODE_JSON")"
    [ -f "$OPENCODE_JSON" ] && cp "$OPENCODE_JSON" "$OPENCODE_JSON.bak-arcangel"
    if python3 - "$OPENCODE_JSON" "$port" "$ctx" "$cname" "$quant" "$family" <<'EOF'
import json, sys
path, port, ctx, card, quant, family = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6]
mid, mname = ("qwen4-35b-a3b", "Qwen4-35B-A3B") if family == "qwen4" else ("inkling-2-mini", "Inkling 2 Mini")
try:
    cfg = json.load(open(path))
except FileNotFoundError:
    cfg = {"$schema": "https://opencode.ai/config.json"}
cfg.setdefault("provider", {})["arcangel"] = {
    "npm": "@ai-sdk/openai-compatible",
    "name": "ArcAngel",
    "options": {"baseURL": f"http://127.0.0.1:{port}/v1"},
    "models": {mid: {
        "name": f"{mname} (ArcAngel, {quant}, {ctx // 1024}k)",
        "tool_call": True, "reasoning": True,
        "limit": {"context": ctx, "output": min(32768, ctx // 3)}}},
}
json.dump(cfg, open(path, "w"), indent=2)
EOF
    then
      ok "provider 'arcangel', model arcangel/$([ $family = qwen4 ] && echo qwen4-35b-a3b || echo inkling-2-mini) (backup: $OPENCODE_JSON.bak-arcangel)"
    else
      warn "could not edit $OPENCODE_JSON (comments in it?): add the provider by hand, see README.md"
    fi
  fi
else
  echo "  skipped; any OpenAI-compatible client can use http://127.0.0.1:$port/v1"
fi

# ------------------------------------------------------------------------------------------------------
if [ $service = 1 ] && [ $start = 1 ] && have systemctl; then
  step "Starting"
  if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
    warn "something already listens on port $port: stop it, or re-run with --port N"
  else
    systemctl --user restart arcangel
    echo "  loading the model (up to a minute)..."
    for _ in $(seq 1 120); do
      curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break
      systemctl --user -q is-active arcangel || break
      sleep 1
    done
    if curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
      journalctl --user -u arcangel -n 20 --no-pager -o cat | grep 'engine ready' | tail -1 | sed 's/^/  /'
      reply=$(curl -sf "http://127.0.0.1:$port/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"messages":[{"role":"user","content":"Reply with just the word: ready"}],"max_tokens":300}' |
        python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"].strip())' 2>/dev/null || true)
      ok "server answers on http://127.0.0.1:$port/v1 (test reply: ${reply:-?})"
    else
      warn "the server did not come up; last log lines:"
      journalctl --user -u arcangel -n 15 --no-pager -o cat | sed 's/^/    /'
      exit 1
    fi
  fi
fi

echo
echo "${B}Done.${N} ArcAngel: $cname, $setup setup, $gguf_name, $((ctx / 1024))k context."
if [ $family = qwen4 ]; then
  echo "  switch:      ./install.sh --model qwen4 --card $card --setup $([ $setup = q2 ] && echo q4 || echo q2)$([ $tp = 1 ] && echo " --dual")$([ "$route" = docker ] && echo " --docker")"
else
echo "  switch:      ./install.sh --card $card --setup $([ $setup = vram ] && echo offload || echo vram)$([ "$route" = docker ] && echo " --docker")"
fi
[ $tp != 1 ] || echo "  two cards:   EXPERIMENTAL; please report how it runs (journalctl --user -u arcangel: the 'tensor parallel' line, tok/s)"
if [ "$route" = docker ]; then
  echo "  docker:      settings in $REPO/.env (compose.yaml); logs: docker compose --project-directory $REPO logs -f"
fi
if [ $service = 1 ]; then
  echo "  start/stop:  systemctl --user start arcangel / systemctl --user stop arcangel"
  echo "  logs:        journalctl --user -u arcangel -f"
elif [ "$route" = docker ]; then
  echo "  start:       docker compose --project-directory $REPO up"
else
  echo "  start:       $REPO/server/run.sh"
fi
echo "  API:         http://127.0.0.1:$port/v1 (model name: $([ $family = qwen4 ] && echo qwen4-35b-a3b || echo inkling-2-mini))"
echo "  settings:    $CONF_DIR/arcangel.env"
