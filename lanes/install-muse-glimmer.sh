#!/usr/bin/env bash
# Install the Muse Glimmer 1.5 30B NVFP4 + DFlash-2 lane on an ARM64 DGX Spark.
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
  -h|--help) awk 'NR > 1 && !/^#/ { exit } NR > 1' "$0"; exit 0 ;;
  *) if [ "$MODE" = stage ] && [ -z "${STAGE_OUT:-}" ]; then STAGE_OUT="$a"; else die "unknown option: $a"; fi ;;
esac; done
[ "$MODE" != stage ] || [ -n "${STAGE_OUT:-}" ] || die "--stage takes the file to write the unit to"

# An uninstall serves no checkpoint, so an unrelated selector must not prevent it.
[ "$ACTION" != uninstall ] || MUSE_GLIMMER_TARGET=""
case "${MUSE_GLIMMER_TARGET:-}" in
  ""|muse-glimmer) TARGET=muse-glimmer ;;
  *) die "MUSE_GLIMMER_TARGET takes muse-glimmer, got: $MUSE_GLIMMER_TARGET" ;;
esac

CONFIG_DIR="$HOME/.config/qwen38"
. "$HERE/lanes/lanes.sh"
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
LOCAL_IMAGE="$MUSE_IMAGE"
case "$TARGET" in
  muse-glimmer)
    MODEL="$MUSE_REPO"; MODEL_REV="$MUSE_REV"; WEIGHTS_GB="$MUSE_GB"
    DRAFT_REPO="$MUSE_DRAFT_REPO"; DRAFT_REV="$MUSE_DRAFT_REV"
    ;;
esac
DRAFT_PATH="/root/.cache/huggingface/hub/models--${DRAFT_REPO//\//--}/snapshots/$DRAFT_REV"
IMAGE_GB=60
vlane_engine_env "${MUSE_PORT:-}"

if [ "$ACTION" = uninstall ]; then
  step "Removing the Muse Glimmer 1.5 30B lane"
  vlane_uninstall_unit
  vlane_uninstall_clients
  slane_uninstall_runtime "$MUSE_REPO" "$MUSE_DRAFT_REPO"
  step "Done: the Muse Glimmer 1.5 30B lane was removed"
  exit 0
fi

render_unit(){
  sed -e "s|__USER__|$(id -un)|g" -e "s|__GROUP__|$(id -gn "$(id -un)")|g" -e "s|__HOME__|$HOME|g" \
      -e "s|__IMAGE__|$MUSE_IMAGE|g" -e "s|__HF_CACHE__|$HF_CACHE|g" \
      -e "s|__MODEL__|$MODEL|g" -e "s|__REV__|$MODEL_REV|g" \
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
  vlane_fetch "$MODEL" "$MODEL_REV" pin
  vlane_fetch "$DRAFT_REPO" "$DRAFT_REV" pin
}

if [ "$MODE" = stage ]; then
  mkdir -p "${MUSE_CACHES[@]}"
  render_unit "$STAGE_OUT"
  exit 0
fi

step "1/5 Preflight (Muse Glimmer 1.5 30B: $MODEL @ ${MODEL_REV:0:12}, DFlash-2 @ ${DRAFT_REV:0:12})"
vlane_preflight lanes/engine-preflight.sh lanes/engine-secrets.sh lanes/ckpt-fetch.py
vlane_room "$MUSE_IMAGE" "$MODEL" "$DRAFT_REPO"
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

step "3/5 Checkpoints ($MODEL @ ${MODEL_REV:0:12}, $DRAFT_REPO @ ${DRAFT_REV:0:12}, resumable)"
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
