#!/usr/bin/env bash
# Install Mistral 5 Nano on a 128 GB DGX Spark. A normal install checks a reply
# and a tool call, then restores the lane which was running.
# The arm64 runtime uses b12x for linear layers and Humming for the experts.
#
#   --units-only   install the service for preparation on first Load
#   --prepare      assemble the pinned engine and its runtime
#   --fetch        fetch and verify the checkpoint, leaving the service alone
#   --stage FILE   render the service without changing the installed unit
#   --no-smoke     keep the serving lane running during a full install
#   --uninstall    remove this lane and its build cache, keeping the checkpoint
# NO_COLOR set (no-color.org: any value but empty): plain text for a screen reader or a log, no color, no drawn mark,
# and no progress drawn again in place (docker pull --quiet on a terminal, Hugging Face's bars off). The same block in
# every script, which uses some of its colors only:
# shellcheck disable=SC2034
if [ -n "${NO_COLOR:-}" ]; then C_OFF='' C_STEP='' C_FAIL='' C_ERR='' C_DONE='' C_OK='' C_WARN='' C_MARK='' C_ARROW='' C_CHECK='' C_PULL=''
  export HF_HUB_DISABLE_PROGRESS_BARS=1
  if [ -t 1 ]; then C_PULL=1; fi   # docker draws its progress again in place on a terminal only
else C_OFF=$'\033[0m' C_STEP=$'\033[1;36m' C_FAIL=$'\033[0;31m' C_ERR=$'\033[1;31m' C_DONE=$'\033[1;32m' C_OK=$'\033[0;32m' C_WARN=$'\033[1;33m' C_MARK='── ' C_ARROW='▶ ' C_CHECK='✅ ' C_PULL=; fi
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UNIT=qwen38-mistral-5-nano.service
# These settings are read by lanes/vllm-lane.sh.
# shellcheck disable=SC2034
{
VLANE=mistral-5-nano; VLANE_SHORT="Mistral 5 Nano"
CONTAINER=qwen38-mistral-5-nano
IMAGE_GB=32
}
MISTRAL_5_NANO_REPO="mistralai/NemoChonk-Nano-95B-A7B-Preview"
MISTRAL_5_NANO_REV="8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07"
MISTRAL_5_NANO_IMAGE="ghcr.io/hasso5703/nano-gb10@sha256:0dda15b22bbdbfdefc7ce8cee96b8b2cc6b6a09584e755714fb01e09070f73bb"
MISTRAL_5_NANO_GB="64"
MISTRAL_5_NANO_SEQS="32"
MISTRAL_5_NANO_MEMORY="110"
die(){ printf '\n'"${C_ERR-}"'ERROR:'"${C_OFF-}"' %s\n' "$*" >&2; exit 1; }
step(){ printf '\n'"${C_STEP-}${C_MARK-}"'%s'"${C_OFF-}"'\n' "$*"; }

MODE=full; ACTION=install; SMOKE=1; STAGE_OUT=""
original_args=("$@")
settings=()
while (( $# )); do
  a=$1; shift
  case "$a" in
    --no-smoke) SMOKE=0 ;;
    --profile)
      [[ $# -ge 2 && ${#settings[@]} -eq 0 ]] || die "--profile needs one context and one memory setting"
      settings=(--profile "$1" "$2"); shift 2 ;;
    --uninstall|--units-only|--prepare|--fetch|--stage|--switch-stage)
      [ "$MODE" = full ] || die "choose a single mode"
      case "$a" in
        --uninstall) ACTION=uninstall; MODE=uninstall ;;
        --units-only) MODE=units ;;
        *) MODE="${a#--}" ;;
      esac ;;
    -h|--help) awk 'NR > 1 && !/^#/ { exit } NR > 1' "$0"; exit 0 ;;
    *) if [[ $MODE == stage && -z $STAGE_OUT && $a != -* ]]; then STAGE_OUT="$a"; else die "unknown option: $a"; fi ;;
  esac
done
[[ $MODE != stage || -n $STAGE_OUT ]] || die "--stage requires an output file"
if (( ${#settings[@]} )) && [[ $MODE != stage && $MODE != switch-stage ]]; then
  die "use --profile with --stage or --switch-stage"
fi
[[ $(id -u) != 0 || ${ALLOW_ROOT:-0} == 1 ]] || die "run this as the account using Alzeo"
while [[ $HOME != / && $HOME == */ ]]; do HOME="${HOME%/}"; done
export HOME
CONFIG_DIR="$HOME/.config/qwen38"
INSTALLED="${LANES_UNIT_DIR:-/etc/systemd/system}/$UNIT"
# shellcheck source=lanes/lanes.sh
. "$HERE/lanes/lanes.sh"
# A 64 GB DGX Spark cannot hold this lane with its runtime and KV cache.
# Keep uninstall available for migrations and recovery.
[ "$ACTION" = uninstall ] || [ "$(box_mem_class)" != 64 ] || lane_fits mistral-5-nano || die "The Mistral 5 Nano lane needs a 128 GB DGX Spark, and this box is a 64 GB one."
# Rendering alone is also used for checks on non-Spark hosts. Anything else needs a box that says it is a 128 GB one:
# one whose memory class cannot be read is not taken for one (review of the Nano lane, R52). The guard above is the
# lane's 64 GB one (tests/test_lane_registry.py reads it); this is a second condition, not a copy of it.
case "$MODE" in
  stage|uninstall) ;;
  *) if ! lane_fits mistral-5-nano; then die "Mistral 5 Nano requires a confirmed 128 GB DGX Spark. Check the memory class."; fi ;;
esac
# shellcheck source=lanes/vllm-lane.sh
. "$HERE/lanes/vllm-lane.sh"
# Rendering and staging a service only use local files.
if [[ $MODE != stage && $MODE != switch-stage ]]; then
  docker_session bash "$HERE/lanes/${BASH_SOURCE[0]##*/}" "${original_args[@]}"
fi
MODEL="$MISTRAL_5_NANO_REPO"; MODEL_REV="$MISTRAL_5_NANO_REV"
WEIGHTS_GB="$MISTRAL_5_NANO_GB"
# A deferred install can move only the checkpoint. Read its cache for both
# fetch and render, but never undo a switch made after the unit was staged.
source_unit="$INSTALLED"
pending="$CONFIG_DIR/pending/$UNIT"
if [[ $ACTION != uninstall && -z ${MISTRAL_5_NANO_HF_CACHE:-} && -f $pending && -f $INSTALLED ]]; then
  if [[ ! -f $pending.base ]] || { read -r base _ < "$pending.base" && [[ $base == "$(sha256sum "$INSTALLED" | cut -d' ' -f1)" ]]; }; then
    source_unit="$pending"
  fi
fi
VLANE_CACHE="${MISTRAL_5_NANO_HF_CACHE:-$(unit_hf_cache "$source_unit")}"
[ -z "$VLANE_CACHE" ] || HF_CACHE="$VLANE_CACHE"
if [ "$ACTION" = uninstall ]; then
  vlane_engine_env 30000  # only the cache path is needed for removal
else
  vlane_engine_env "${MISTRAL_5_NANO_PORT:-}"
fi
HF_CACHE="$(tr -s / <<< "$HF_CACHE")"
[[ $HF_CACHE == / ]] || HF_CACHE="${HF_CACHE%/}"

if [ "$ACTION" = uninstall ]; then
  step "Removing the Mistral 5 Nano lane"
  vlane_uninstall_unit
  unit_pending_clear "$INSTALLED"
  rm -f -- "$CONFIG_DIR/$UNIT.switch-stage" "$CONFIG_DIR/nano-client-on-start" "$CONFIG_DIR/.nano-web-restart"
  vlane_uninstall_clients
  vlane_uninstall_runtime qwen38-mistral-5-nano "$MISTRAL_5_NANO_IMAGE" "$MODEL"
  pin_untag mistral-5-nano
  rm -f "$CONFIG_DIR/nano-preflight.sh" "$CONFIG_DIR/nano-warmup.py" "$CONFIG_DIR/nano-prefix.py" "$CONFIG_DIR/nano-claude-local.py"
  exit 0
fi
for path in "$HOME" "$HF_CACHE"; do
  [[ $path =~ ^/[a-zA-Z0-9_./+-]+$ ]] || die "use absolute home and cache paths without shell metacharacters"
  # A later sed substitution must never match text inserted by an earlier one.
  [[ ! $path =~ __[A-Z][A-Z0-9_]*__ ]] || die "home and cache paths cannot include unit template fields"
done
# install.sh and all local probes rely on IPv4 loopback.
case "$ENGINE_BIND" in
  127.0.0.1|0.0.0.0) ;;
  *) die "set ENGINE_BIND to 127.0.0.1 or 0.0.0.0 so Nano remains reachable via loopback" ;;
esac
[[ $PORT =~ ^[1-9][0-9]{0,4}$ && $PORT -le 65535 ]] || die "set an engine port from 1 through 65535"
if [[ -n $UPSTREAM_PORT && $PORT != "$UPSTREAM_PORT" ]]; then
  die "Nano port $PORT differs from the proxy upstream. Use $UPSTREAM_PORT."
fi
recipe="$HERE/images/nano-gb10/Dockerfile"
[[ -s $recipe ]] || die "missing the Nano runtime recipe"
build_id="$({ echo "$MISTRAL_5_NANO_IMAGE"; cat "$recipe"; } | sha256sum | cut -d' ' -f1)"
LOCAL_IMAGE="qwen38-mistral-5-nano:${build_id:0:24}"
cache="$CONFIG_DIR/mistral-5-nano-cache"
warm="$CONFIG_DIR/nano-warmup.py"
render_unit(){
  local values MISTRAL_5_NANO_MAXLEN MISTRAL_5_NANO_GMU
  if (( ! ${#settings[@]} )); then settings=(--installed "$INSTALLED"); fi
  values="$(python3 -IB "$HERE/clients/oc-mistral-5-nano.py" "${settings[@]}")" || die "cannot resolve Nano settings"
  read -r MISTRAL_5_NANO_MAXLEN MISTRAL_5_NANO_GMU <<< "$values"
  sed -e "s|__USER__|$(id -un)|g" -e "s|__GROUP__|$(id -gn "$(id -un)")|g" \
      -e "s|__HOME__|$HOME|g" -e "s|__HF_CACHE__|$HF_CACHE|g" \
      -e "s|__IMAGE__|$LOCAL_IMAGE|g" -e "s|__BUILD__|$build_id|g" -e "s|__REV__|$MODEL_REV|g" \
      -e "s|__GMU__|$MISTRAL_5_NANO_GMU|g" -e "s|__SEQS__|$MISTRAL_5_NANO_SEQS|g" \
      -e "s|__MEMORY__|$MISTRAL_5_NANO_MEMORY|g" -e "s|__MAXLEN__|$MISTRAL_5_NANO_MAXLEN|g" \
      -e "s|__ENGINE_BIND__|$ENGINE_BIND|g" -e "s|__PORT__|$PORT|g" \
      "$HERE/systemd/$UNIT.template" > "$1"
  if grep -q '__[A-Z][A-Z0-9_]*__' "$1"; then die "unresolved field in Nano service"; fi
}
install_files(){
  vlane_service_files "$cache"
  local f
  for f in nano-preflight.sh nano-warmup.py nano-prefix.py; do
    cmp -s "$HERE/servers/$f" "$CONFIG_DIR/$f" || install -m 644 "$HERE/servers/$f" "$CONFIG_DIR/$f"
  done
  cmp -s "$HERE/clients/claude-local.py" "$CONFIG_DIR/nano-claude-local.py" \
    || install -m 644 "$HERE/clients/claude-local.py" "$CONFIG_DIR/nano-claude-local.py"
}
install_service(){
  install_files
  RENDER="$(mktemp)"; trap 'rm -f "$RENDER"' EXIT
  render_unit "$RENDER"
  vlane_put_unit "$RENDER" "$CONFIG_DIR/nano-preflight.sh" "$warm" "$CONFIG_DIR/nano-prefix.py" "$CONFIG_DIR/nano-claude-local.py"
}

if [ "$MODE" = switch-stage ]; then
  # The cockpit can install only this staging path. A plain --stage stays read-only.
  install_files
  STAGE_OUT="$CONFIG_DIR/$UNIT.switch-stage"
  rm -f -- "$STAGE_OUT"
  (umask 077; set -C; render_unit "$STAGE_OUT")
  exit 0
fi
if [ "$MODE" = stage ]; then
  render_unit "$STAGE_OUT"
  exit 0
fi
# Match the Hub download reserve even when the Hub cannot return file sizes.
# The package is small. Its presence says nothing about space for the CUDA build.
nano_disk_room(){
  local need="$1" image="$2" hf="$3" engine="$4" reserve free
  [ "$MODE" != prepare ] || need=0
  reserve=$((need / 20))
  (( reserve <= 1000000000 )) || reserve=1000000000
  need=$((need + reserve))
  if [ "$(stat -Lc %d -- "$hf")" = "$(stat -Lc %d -- "$engine")" ]; then
    need=$((need + image))
    image=0
  fi
  if (( need )); then
    free="$(df -B1 --output=avail -- "$hf" | tail -1 | tr -d '[:space:]')"
    [[ $free =~ ^[0-9]+$ && $free -ge $need ]] || die "Nano needs $need bytes free on $hf for missing files, the reserve and any build on this disk"
  fi
  if (( image )); then
    free="$(df -B1 --output=avail -- "$engine" | tail -1 | tr -d '[:space:]')"
    [[ $free =~ ^[0-9]+$ && $free -ge $image ]] || die "Nano needs $image bytes free for the build on $engine"
  fi
}
step "Checking Mistral 5 Nano on GB10"
vlane_preflight lanes/engine-preflight.sh lanes/engine-secrets.sh servers/vllm_engine_auth.py \
  servers/nano-preflight.sh servers/nano-warmup.py servers/nano-prefix.py clients/claude-local.py lanes/ckpt-fetch.py lanes/mistral-5-nano.sha256 images/nano-gb10/Dockerfile
# Byte counts follow the pinned manifest. Do not count blobs belonging to another revision.
sizes=(3010 19998636842 19978548978 19998712196 3314684526 5169469 3908 33528416)
pins=(); files=(); expected=()
while read -r sha name; do
  [[ $sha =~ ^[0-9a-f]{64}$ && $name =~ ^[a-zA-Z0-9_.-]+$ && $name != .* ]] || die "invalid checkpoint manifest"
  [[ ${#files[@]} -lt ${#sizes[@]} ]] || die "unexpected checkpoint file"
  expected+=("$name=${sizes[${#files[@]}]}")
  files+=("$name"); pins+=(--sha256 "$name=$sha")
done < "$HERE/lanes/mistral-5-nano.sha256"
[[ ${#files[@]} -eq ${#sizes[@]} ]] || die "incomplete checkpoint manifest"
vlane_room "$LOCAL_IMAGE" --snapshot "$HF_CACHE/hub/models--${MODEL//\//--}/snapshots/$MODEL_REV" "${expected[@]}"
if [ "$MODE" = units ]; then
  install_service
  step "Done: the Mistral 5 Nano lane is available in Lanes. The first Load prepares the engine and checkpoint."
  exit 0
fi

if ! docker image inspect "$LOCAL_IMAGE" >/dev/null 2>&1; then
  [[ $MODE != fetch ]] || die "prepare the engine first with ./lanes/install-mistral-5-nano.sh --prepare"
  step "Assembling the Nano engine with the pinned NVIDIA runtime"
  docker image inspect "$MISTRAL_5_NANO_IMAGE" >/dev/null 2>&1 || docker pull ${C_PULL:+--quiet} "$MISTRAL_5_NANO_IMAGE"
  # The recipe copies only from the pinned package. Send just the Dockerfile as the empty context.
  docker build --platform linux/arm64 --build-arg "ALZ_NANO_PACKAGE=$MISTRAL_5_NANO_IMAGE" \
    --label "io.alzeo.nano.build=$build_id" -t "$LOCAL_IMAGE" - < "$recipe"
fi
[[ $(docker image inspect --format '{{index .Config.Labels "io.alzeo.nano.build"}}' "$LOCAL_IMAGE") == "$build_id" ]] \
  || die "unexpected local Nano build, inspect $LOCAL_IMAGE before preparing the lane"
if [ "$MODE" != fetch ]; then pin_tag mistral-5-nano "$MISTRAL_5_NANO_IMAGE"; fi
# Only recognizable past builds of this lane. Keep every revision while a
# move is pending, the unit still names an older build or Library has holds.
nano_retire_builds(){
  local old label using tags busy=0
  [[ ! -e $pending && ! -e $CONFIG_DIR/library-keep && -r $INSTALLED ]] || return 0
  grep -qFw -- "$LOCAL_IMAGE" "$INSTALLED" || return 0
  tags="$(docker images --format '{{.Repository}}:{{.Tag}}' qwen38-mistral-5-nano 2>/dev/null)" || return 0
  while read -r old; do
    [[ $old =~ ^qwen38-mistral-5-nano:([0-9a-f]{24})$ && $old != "$LOCAL_IMAGE" ]] || continue
    label="$(docker image inspect --format '{{index .Config.Labels "io.alzeo.nano.build"}}' "$old" 2>/dev/null)" || continue
    [[ $label =~ ^[0-9a-f]{64}$ && $old == "qwen38-mistral-5-nano:${label:0:24}" ]] || continue
    using="$(docker ps -aq --filter "ancestor=$old" 2>/dev/null)" || return 0
    if [[ -n $using ]] || grep -qsFw -- "$old" "$LANES_UNIT_DIR"/qwen38-*.service "$CONFIG_DIR"/pending/qwen38-*.service; then
      busy=1
    elif docker rmi "$old" >/dev/null 2>&1; then
      echo "Retired previous Nano build $old"
    else
      busy=1
    fi
  done <<< "$tags"
  if (( ! busy )); then unpin_stale mistral-5-nano "$MISTRAL_5_NANO_IMAGE" || true; fi
}
if [ "$MODE" = prepare ]; then
  nano_retire_builds
  step "Done: the Mistral 5 Nano lane has a local engine image."
  exit 0
fi

step "Verifying $MODEL at $MODEL_REV"
# A nonempty partial file with its final name can be a shared blob. The
# Hub resumes .incomplete files but reuses finished names without checking.
for i in "${!files[@]}"; do
  item="$HF_CACHE/hub/models--${MODEL//\//--}/snapshots/$MODEL_REV/${files[i]}"
  if [[ -f $item && $(stat -Lc %s -- "$item") != "${sizes[i]}" ]]; then
    die "damaged Nano snapshot, unexpected length for ${files[i]}. Check the blob or set MISTRAL_5_NANO_HF_CACHE to a fresh cache. Do not remove a shared blob."
  fi
done
vlane_fetch "$MODEL" "$MODEL_REV" "" --allow "${files[*]}" --need-gb "$WEIGHTS_GB" "${pins[@]}"
if [ "$MODE" = fetch ]; then exit 0; fi
install_service
if [ "$SMOKE" = 0 ]; then nano_retire_builds; exit 0; fi
bash "$CONFIG_DIR/nano-preflight.sh" "$LOCAL_IMAGE" "$build_id" || die "Nano checks stopped before switching lanes"
# Options consumed by vlane_prove.
# shellcheck disable=SC2034
{
# Mistral rejects chat_template_kwargs even when the object is empty.
VLANE_SERVED=mistral-5-nano; VLANE_KWARGS=''
VLANE_TOP=',"reasoning_effort":"low","temperature":1.0,"top_p":1.0,"min_p":0.005'
VLANE_REPLY_TOKENS=1024; VLANE_TOOL_TOKENS=4096; VLANE_ASK_S=240
VLANE_PARSERS="the Mistral parser is"; VLANE_BOOT="the first load includes GPU compilation"; VLANE_WAIT_MIN=60
}
vlane_prove
nano_retire_builds
step "Done: the Mistral 5 Nano lane passed its reply and tool checks. Select Load in Lanes or run ./switch-model.sh mistral-5-nano."
