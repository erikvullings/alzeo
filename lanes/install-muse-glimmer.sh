#!/usr/bin/env bash
# Install the Muse Glimmer 1.5 30B NVFP4 + DFlash-2 lane on an ARM64 DGX Spark.
#   MUSE_GLIMMER_TARGET=muse-glimmer-derisked   serve Blackfrost-Research's Muse-Glimmer-1.5-30B-DERISKED instead of
#     Meta's NVFP4: a fine-tune of the same base with its refusals reduced upstream, meant for security and defense
#     research. Blackfrost publishes it in BF16 only, so this box packs it into Meta's NVFP4 layout itself
#     (muse-glimmer-derisked-quant.py, in the lane's pinned image), checks the result against a pinned manifest and
#     only then removes the BF16 download. The same DFlash-2 draft and flags; Meta's checkpoint stays the default.
#   --build   that packing alone (a no-op for Meta's checkpoint): switch-model.sh runs it before it moves the boot
# NO_COLOR set (no-color.org: any value but empty): plain text for a screen reader or a log, no color, no drawn mark,
# and no progress drawn again in place (docker pull --quiet on a terminal, Hugging Face's bars off). The same block in
# every script, which uses some of its colors only:
# shellcheck disable=SC2034
if [ -n "${NO_COLOR:-}" ]; then C_OFF='' C_STEP='' C_FAIL='' C_ERR='' C_DONE='' C_OK='' C_WARN='' C_MARK='' C_ARROW='' C_CHECK='' C_PULL=''
  export HF_HUB_DISABLE_PROGRESS_BARS=1
  if [ -t 1 ]; then C_PULL=1; fi   # docker draws its progress again in place on a terminal only
else C_OFF=$'\033[0m' C_STEP=$'\033[1;36m' C_FAIL=$'\033[0;31m' C_ERR=$'\033[1;31m' C_DONE=$'\033[1;32m' C_OK=$'\033[0;32m' C_WARN=$'\033[1;33m' C_MARK='── ' C_ARROW='▶ ' C_CHECK='✅ ' C_PULL=; fi
set -euo pipefail
while [ -n "${HOME:-}" ] && [ "$HOME" != / ] && [ "${HOME%/}" != "$HOME" ]; do HOME="${HOME%/}"; done; export HOME
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UNIT=qwen38-muse-glimmer.service
INSTALLED="${LANES_UNIT_DIR:-/etc/systemd/system}/$UNIT"
CONTAINER=qwen38-muse-glimmer
die(){ printf '\nERROR: %s\n' "$*" >&2; exit 1; }
step(){ printf '\n%s%s%s%s\n' "$C_STEP" "$C_MARK" "$*" "$C_OFF"; }

[ "$(id -u)" != 0 ] || [ "${ALLOW_ROOT:-0}" = 1 ] || die "run this as the user who will use the box, not as root."

SMOKE=1; ACTION=install; MODE=full
for a in "$@"; do case "$a" in
  --no-smoke) SMOKE=0 ;;
  --uninstall) ACTION=uninstall ;;
  --units-only) [ "$MODE" = full ] || die "--units-only and --prepare are the two halves of an install"; MODE=units ;;
  --prepare) [ "$MODE" = full ] || die "--units-only and --prepare are the two halves of an install"; MODE=prepare ;;
  --stage) [ "$MODE" = full ] || die "--stage is a mode of its own"; MODE=stage ;;
  --build) [ "$MODE" = full ] || die "--build is a mode of its own"; MODE=build ;;
  -h|--help) awk 'NR > 1 && !/^#/ { exit } NR > 1' "$0"; exit 0 ;;
  *) if [ "$MODE" = stage ] && [ -z "${STAGE_OUT:-}" ]; then STAGE_OUT="$a"; else die "unknown option: $a"; fi ;;
esac; done
[ "$MODE" != stage ] || [ -n "${STAGE_OUT:-}" ] || die "--stage takes the file to write the unit to"

CONFIG_DIR="$HOME/.config/qwen38"
. "$HERE/lanes/lanes.sh"
# The checkpoint: MUSE_GLIMMER_TARGET when set, else the installed unit's (an update keeps what the box serves), else
# Meta's. An uninstall serves no checkpoint, so an unrelated selector must not prevent it.
[ "$ACTION" != uninstall ] || MUSE_GLIMMER_TARGET=""
case "${MUSE_GLIMMER_TARGET:-}" in
  "") TARGET=muse-glimmer
      [ "$ACTION" = uninstall ] || [ "$MODE" = stage ] \
        || TARGET="$(muse_glimmer_target "$INSTALLED" "$HERE/lanes/install-muse-glimmer.sh")"
      TARGET="${TARGET:-muse-glimmer}" ;;
  muse-glimmer|muse-glimmer-derisked) TARGET="$MUSE_GLIMMER_TARGET" ;;
  *) die "MUSE_GLIMMER_TARGET takes muse-glimmer or muse-glimmer-derisked, got: $MUSE_GLIMMER_TARGET" ;;
esac
# A 64 GB DGX Spark cannot hold this lane.

[ "$ACTION" = uninstall ] || [ "$(box_mem_class)" != 64 ] || lane_fits muse-glimmer || die "The Muse Glimmer 1.5 30B lane needs a 128 GB DGX Spark, and this box is a 64 GB one."
docker_session bash "$HERE/lanes/${BASH_SOURCE[0]##*/}" "$@"
. "$HERE/lanes/sglang-lane.sh"
VLANE=muse-glimmer; VLANE_SHORT="Muse Glimmer 1.5 30B"

MUSE_IMAGE="lmsysorg/sglang@sha256:cb274be032b4430ab38383ef7ae80b16ef3e9db783088dc5e64b0aef79ff6b7c"
MUSE_REPO="meta-models/Muse-Glimmer-1.5-30B-NVFP4"
MUSE_REV="10be8b0abc62ea899ac715f7d9ad29517b203604"
MUSE_DRAFT_REPO="meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
MUSE_DRAFT_REV="29586efd3008f8df8f0c6fd573ec283e3cd85e43"
MUSE_GB=21
# Blackfrost's BF16 source, downloaded for the packing and removed once its output is verified, and that output, kept in
# the Hugging Face cache beside the hub (the unit mounts the cache whole); its files' digests are pinned in
# muse-glimmer-derisked.sha256. Meta's checkpoint stays: the packing takes its activation scales, vision encoder and
# configs (muse-glimmer-derisked-quant.py says why).
MUSE_DERISKED_REPO="Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED"
MUSE_DERISKED_REV="6161a64cebc788f653c3f2f06a8d487b6c1af7b7"
MUSE_DERISKED_SRC_GB=62
MUSE_DERISKED_GB=17
MUSE_DERISKED_DIR="alzeo/muse-glimmer-derisked-nvfp4-6161a64cebc7"
# The packing's peak beside a serving lane, measured on a 128 GB DGX Spark: 15.1 GiB of GPU memory and a 24 GiB cap on
# the container's own (most of it the shards' page cache).
MUSE_DERISKED_MEM_GB=32
LOCAL_IMAGE="$MUSE_IMAGE"
IMAGE_GB=60
vlane_engine_env "${MUSE_PORT:-}"
MUSE_DERISKED_OUT="$HF_CACHE/$MUSE_DERISKED_DIR"
case "$TARGET" in
  muse-glimmer)
    MODEL="$MUSE_REPO"; MODEL_REV="$MUSE_REV"; WEIGHTS_GB="$MUSE_GB"
    ;;
  muse-glimmer-derisked)
    # in the container, under the cache the unit mounts; no revision: a folder of this box's own making
    MODEL="/root/.cache/huggingface/$MUSE_DERISKED_DIR"; MODEL_REV=""
    # the room at the packing's peak (Meta's checkpoint, the BF16 source and the output); once built, Meta's alone
    # beside it
    WEIGHTS_GB=$((MUSE_GB + MUSE_DERISKED_SRC_GB + MUSE_DERISKED_GB))
    [ ! -f "$MUSE_DERISKED_OUT/alzeo-quant-receipt.json" ] || WEIGHTS_GB="$MUSE_GB"
    ;;
esac
DRAFT_REPO="$MUSE_DRAFT_REPO"; DRAFT_REV="$MUSE_DRAFT_REV"
DRAFT_PATH="/root/.cache/huggingface/hub/models--${DRAFT_REPO//\//--}/snapshots/$DRAFT_REV"

if [ "$ACTION" = uninstall ]; then
  step "Removing the Muse Glimmer 1.5 30B lane"
  vlane_uninstall_unit
  vlane_uninstall_clients
  slane_uninstall_runtime "$MUSE_REPO" "$MUSE_DRAFT_REPO"
  # what this box made for Blackfrost's checkpoint, every revision of it, and a BF16 source a failed packing left
  for d in "$HF_CACHE"/alzeo/muse-glimmer-derisked-nvfp4-* "$HF_CACHE/hub/models--${MUSE_DERISKED_REPO//\//--}"; do
    [ -e "$d" ] || continue
    rm -rf "$d" 2>/dev/null || sudo rm -rf --one-file-system "$d"
    echo "removed $d"
  done
  rmdir "$HF_CACHE/alzeo" 2>/dev/null || true
  step "Done: the Muse Glimmer 1.5 30B lane was removed"
  exit 0
fi

render_unit(){
  local model_args=(-e "s|__MODEL__|$MODEL|g")
  # a folder of this box's own making has no revision to name
  [ -n "$MODEL_REV" ] || model_args=(-e "s|--model-path __MODEL__ --revision __REV__|--model-path $MODEL|")
  sed "${model_args[@]}" -e "s|__USER__|$(id -un)|g" -e "s|__GROUP__|$(id -gn "$(id -un)")|g" -e "s|__HOME__|$HOME|g" \
      -e "s|__IMAGE__|$MUSE_IMAGE|g" -e "s|__HF_CACHE__|$HF_CACHE|g" \
      -e "s|__REV__|$MODEL_REV|g" \
      -e "s|__DRAFT_MODEL__|$DRAFT_PATH|g" \
      -e "s|__ENGINE_BIND__|$ENGINE_BIND|g" -e "s|__PORT__|$PORT|g" \
      "$HERE/systemd/$UNIT.template" > "$1"
  if grep -q '__[A-Z][A-Z0-9_]*__' "$1"; then die "the unit template still has an unsubstituted placeholder."; fi
}

MUSE_CACHES=("$CONFIG_DIR/muse-glimmer-cache" "$CONFIG_DIR/muse-glimmer-cache/sglang")
install_service(){
  step "4/5 Service"
  slane_service_files "${MUSE_CACHES[@]}"
  RENDER="$(mktemp)"; trap 'rm -f "$RENDER"' EXIT
  render_unit "$RENDER"
  vlane_put_unit "$RENDER"
  echo "installed as a separate lane; switch with ./switch-model.sh muse-glimmer"
}
fetch_files(){
  vlane_fetch "$MUSE_REPO" "$MUSE_REV" pin
  vlane_fetch "$DRAFT_REPO" "$DRAFT_REV" pin
  derisked_build
}
# muse-glimmer-derisked-quant.py with its arguments, in the lane's pinned image, as the user, offline; $1 --gpus for the
# packing, - for a check of files alone.
muse_quant(){
  local gpu=()
  [ "$1" = - ] || gpu=(--gpus all --memory 24g --memory-swap 24g)
  shift
  docker run --rm --init --network none --user "$(ckpt_fetch_user)" -e HOME=/tmp "${gpu[@]}" \
    -v "$HF_CACHE":/hf \
    -v "$HERE/lanes/muse-glimmer-derisked-quant.py:/opt/qwen38/muse-glimmer-derisked-quant.py:ro" \
    -v "$HERE/lanes/muse-glimmer-derisked.sha256:/opt/qwen38/muse-glimmer-derisked.sha256:ro" \
    --entrypoint python3 "$MUSE_IMAGE" /opt/qwen38/muse-glimmer-derisked-quant.py "$@"
}
# Blackfrost's checkpoint packed into NVFP4 on this box: skipped when a verified output is there; else the BF16 source
# fetched (resumable), packed, the output checked file by file against the pinned manifest and only then put in place;
# and the source's revision removed from the cache once the output is verified, never before, and no other.
derisked_build(){
  [ "$TARGET" = muse-glimmer-derisked ] || return 0
  local manifest=/opt/qwen38/muse-glimmer-derisked.sha256 out="/hf/$MUSE_DERISKED_DIR" avail free need t0
  local src="/hf/hub/models--${MUSE_DERISKED_REPO//\//--}/snapshots/$MUSE_DERISKED_REV"
  local ref="/hf/hub/models--${MUSE_REPO//\//--}/snapshots/$MUSE_REV"
  if [ -f "$MUSE_DERISKED_OUT/alzeo-quant-receipt.json" ] && muse_quant - verify --out "$out" --manifest "$manifest" >/dev/null 2>&1; then
    echo "already packed and verified: $MUSE_DERISKED_OUT"
  else
    step "Packing $MUSE_DERISKED_REPO @ ${MUSE_DERISKED_REV:0:12} into NVFP4 on this box (about 10 minutes, and its download)"
    avail="$(awk '/^MemAvailable:/ { print int($2 / 1048576) }' /proc/meminfo)"
    [ "${avail:-0}" -ge "$MUSE_DERISKED_MEM_GB" ] || die "packing the checkpoint needs about $MUSE_DERISKED_MEM_GB GiB of free memory, and this box has ${avail:-0} GiB beside what it serves. Stop the lane it serves (sudo systemctl stop <its unit>; the cockpit's Lanes view names it), run this again, then start the lane you want."
    need=$((MUSE_DERISKED_GB + 2))
    [ -d "$HF_CACHE/hub/models--${MUSE_DERISKED_REPO//\//--}/snapshots/$MUSE_DERISKED_REV" ] || need=$((need + MUSE_DERISKED_SRC_GB))
    mkdir -p "$HF_CACHE/alzeo"
    free="$({ df -BG --output=avail "$HF_CACHE/alzeo" 2>/dev/null || true; } | tail -1 | tr -dc '0-9')"
    [ "${free:-0}" -ge "$need" ] || die "packing the checkpoint needs about $need GB free in $HF_CACHE (the BF16 source, $MUSE_DERISKED_SRC_GB GB, until the output, $MUSE_DERISKED_GB GB, is verified), and it has ${free:-0} GB"
    vlane_fetch "$MUSE_DERISKED_REPO" "$MUSE_DERISKED_REV"
    t0=$SECONDS
    muse_quant --gpus build --source "$src" --reference "$ref" --out "$out" --manifest "$manifest" \
      || die "packing $MUSE_DERISKED_REPO failed (the lines above say why); its source is kept, so a re-run starts from it"
    echo "packed and verified in $(( (SECONDS - t0) / 60 )) min: $MUSE_DERISKED_OUT"
  fi
  muse_quant - delete-source --hf-cache /hf --repo "$MUSE_DERISKED_REPO" --revision "$MUSE_DERISKED_REV" \
      --out "$out" --manifest "$manifest" \
    || die "the BF16 source was not removed from $HF_CACHE (the line above says why)"
}

if [ "$MODE" = stage ]; then
  mkdir -p "${MUSE_CACHES[@]}"
  render_unit "$STAGE_OUT"
  exit 0
fi
if [ "$MODE" = build ]; then
  docker image inspect "$MUSE_IMAGE" >/dev/null 2>&1 \
    || die "the Muse Glimmer 1.5 30B lane's image is missing: ./lanes/prepare-lane.sh muse-glimmer pulls it"
  derisked_build
  exit 0
fi

if [ "$TARGET" = muse-glimmer-derisked ]; then MUSE_WHAT="$MUSE_DERISKED_REPO @ ${MUSE_DERISKED_REV:0:12}, packed here"
else MUSE_WHAT="$MODEL @ ${MODEL_REV:0:12}"; fi
step "1/5 Preflight (Muse Glimmer 1.5 30B: $MUSE_WHAT, DFlash-2 @ ${DRAFT_REV:0:12})"
vlane_preflight lanes/engine-preflight.sh lanes/engine-secrets.sh lanes/ckpt-fetch.py
if [ "$TARGET" = muse-glimmer-derisked ]; then vlane_room "$MUSE_IMAGE" "$MUSE_REPO" "$MUSE_DERISKED_REPO" "$DRAFT_REPO"
else vlane_room "$MUSE_IMAGE" "$MODEL" "$DRAFT_REPO"; fi
if [ "$MODE" = units ]; then
  install_service
  step "Done: the Muse Glimmer 1.5 30B lane is installed; its first Load prepares the image and checkpoint"
  exit 0
fi

step "2/5 Image (${MUSE_IMAGE:0:40}...)"
if docker image inspect "$MUSE_IMAGE" >/dev/null 2>&1; then
  echo "already here"
else
  docker pull ${C_PULL:+--quiet} "$MUSE_IMAGE" \
    || die "docker pull of $MUSE_IMAGE failed. Check connectivity, Docker Hub access, and the pinned digest."
fi
pin_tag muse-glimmer "$MUSE_IMAGE"
unpin_stale muse-glimmer "$MUSE_IMAGE" || true
if [ "$MODE" = prepare ]; then
  step "Done: the Muse Glimmer 1.5 30B lane's image is ready; its first Load fetches the checkpoint and starts it"
  exit 0
fi

step "3/5 Checkpoints ($MUSE_WHAT, $DRAFT_REPO @ ${DRAFT_REV:0:12}, resumable)"
fetch_files
install_service
if [ "$SMOKE" -eq 0 ]; then step "Done (proof skipped)"; exit 0; fi

step "5/5 Proving the text and tool-call APIs"
VLANE_SERVED=muse-glimmer-1.5-30b
VLANE_KWARGS='{"reasoning_effort":"low"}'
VLANE_REPLY_TOKENS=2048
VLANE_PARSERS="SGLang's Muse reasoning and tool-call parsers"
VLANE_BOOT="unmeasured on DGX Spark"; VLANE_WAIT_MIN=30
vlane_prove

step "Done: the Muse Glimmer 1.5 30B lane is responding on $ENGINE_BIND:$PORT"
echo "  switch to it : ./switch-model.sh muse-glimmer"
echo "  served model : muse-glimmer-1.5-30b"
