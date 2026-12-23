# shellcheck shell=bash
# vllm-lane.sh: what the six vLLM lanes' installers share (install-kolibri.sh, install-nemotron.sh,
# install-nemotron-super.sh, install-flash-local.sh, install-ornith-122b.sh, install-lfm3.sh), and through llamacpp-lane.sh and
# sglang-lane.sh what is no vLLM's here, the llama.cpp lanes' and the SGLang lanes' (install-lfm25.sh's,
# install-inkling.sh's). Sourced after lanes.sh, never run. Each installer keeps what is its own (its pins, its image,
# its unit's placeholders, its words) and names itself first:
#
#   VLANE        the lane (kolibri, nemotron, nemotron-super, flash-local, ornith-122b, lfm3): its opencode provider, the
#                record of the text lane it took the boot from (lanes.sh), its --no-<lane>, its cache folder
#   VLANE_SHORT  the lane in a sentence, by its official name (Kolibri-1, Nemotron 3.5 Bolt, Nemotron 3.5 Super VL,
#                Qwen3.8 Flash-Next FP4-Local, Ornith 1.5 122B, Liquid AI LFM3)
#   UNIT, INSTALLED, CONTAINER, CONFIG_DIR, HERE; and, for each part below, what it says it reads.
#
# Until v1.35 each installer carried its own copy of all of it, one renamed from the other: a fix
# made in one was missing from the next (the shared image's builds were pruned in one of them only,
# found in review, 2026-10-16). The llama.cpp lanes' llamacpp-lane.sh sources it too (v1.48), for what
# is no vLLM's here: the engine's cache and port, the uninstall of the unit and of the clients, the
# preflight, the room, the putting in place of a unit, the proof.

# ── The engine's cache, port and bind ─────────────────────────────────────────────────────────
# The text lanes' cache and port: a vLLM lane is one of them for the proxy, so it answers where the
# proxy sends (its UPSTREAM), on the bind the other lanes use, from the same cache.
vlane_text_cache(){
  # shellcheck disable=SC2086  # a list of paths
  unit_hf_cache $INSTALLED $TEXT_UNITS
}
vlane_text_flag(){  # $1 the flag (--port, --host)
  # shellcheck disable=SC2086  # a list of paths
  { grep -hoE -- "$1 [^ \\\\']+" $INSTALLED $TEXT_UNITS 2>/dev/null || true; } | head -1 | awk '{print $2}'
}
# The bind the text lanes use, theirs first and this lane's own unit only on a box with no text
# lane installed (2026-10-17). Read the other way round, a vLLM lane kept the 0.0.0.0 an older
# release's default had given the text lane it copied, after an update moved that text lane to
# 127.0.0.1 (v1.36.0): a lane left out that day, brought back later, read its own unit first.
vlane_bind(){
  # shellcheck disable=SC2086  # a list of paths
  { grep -hoE -- "--host [^ \\']+" $TEXT_UNITS $INSTALLED 2>/dev/null || true; } | head -1 | awk '{print $2}'
}
vlane_engine_env(){  # $1 the lane's own port (KOLIBRI_PORT and the like), empty when not set
  TEXT_UNITS="${TEXT_UNITS:-$LANES_UNIT_DIR/qwen38-sglang.service $CONFIG_DIR/launch-flash.sh}"
  HF_CACHE="${HF_CACHE:-$(vlane_text_cache)}"; HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
  UPSTREAM_PORT="$({ grep -m1 -oE 'UPSTREAM=http://[^:]+:[0-9]+' "$LANES_UNIT_DIR/qwen38-keepalive.service" 2>/dev/null || true; } | awk -F: '{print $NF}')"
  PORT="${1:-${UPSTREAM_PORT:-$(vlane_text_flag --port)}}"; PORT="${PORT:-30000}"
  ENGINE_BIND="${ENGINE_BIND:-$(vlane_bind)}"; ENGINE_BIND="${ENGINE_BIND:-127.0.0.1}"
  case "$PORT" in ''|*[!0-9]*) die "the engine port must be a number, got: $PORT" ;; esac
}

# ── --uninstall ──────────────────────────────────────────────────────────────────────────────
# The unit goes, and the boot with it goes back to the text lane this one took it from: removing
# the lane at boot would leave no engine at the next boot.
vlane_uninstall_unit(){
  # what a box switched before v1.30 has in its links becomes the record first (lanes.sh)
  text_lane_migrate
  [ -f "$INSTALLED" ] || return 0
  local was_boot=0
  systemctl is-enabled --quiet "$UNIT" 2>/dev/null && was_boot=1
  sudo systemctl disable --now "$UNIT" 2>/dev/null || true
  sudo rm -f "$INSTALLED"; sudo systemctl daemon-reload
  echo "unit removed"
  [ "$was_boot" -eq 1 ] || return 0
  # The text lane noted (lanes.sh), or the one installed: a side lane's own link, followed past a
  # side lane removed since, was v1.29's way (found in review, 2026-10-14), and one record needs none.
  text_lane_give_back "$VLANE" "$VLANE_SHORT"
}

# opencode and pi: the lane's provider goes, and a default that named it follows the text lane this
# box comes back to (lanes.sh; oc-point-default.py with no target: no name changes). Left as they
# were, opencode offered and defaulted to a model nothing served, and its small-model calls sent
# Kolibri's level "none" to the Qwen template, which refused it (found in review, 2026-10-14).
vlane_uninstall_clients(){
  # Removing a single lane keeps the API key. A user who opted out may
  # manage a provider with the same name in their own OpenCode files.
  if [ -f "$CONFIG_DIR/opencode.off" ]; then
    echo "OpenCode integration is off. Check any personal $VLANE provider if it used this lane."
    return 0
  fi
  local oc_lane oc_json was_default oc_sum_before oc_def_ctx oc_def_keep back
  # Restore each file's own default before considering its sibling.
  local -x OC_ONE_FILE=1
  # the lane given the boot, or, with none that can start, the one the box comes back to all the same
  back="$(text_lane_back "$VLANE")"; [ -n "$back" ] || back="$(text_lane_home "$VLANE")"
  case "$back" in
    qwen38-flash.service) oc_lane=flash ;;
    # the Qwen4 35B-A3B lane a new 128 GB box serves (lanes.sh, text lanes): its default followed the 27B, a lane such a
    # box never downloaded (code review of v1.63.1)
    qwen38-qwen4-35b.service) oc_lane=qwen4-35b ;;
    # Bolt, a 64 GB box's lane, given the boot back after a side lane (lanes.sh, text lanes, v1.63.4)
    qwen38-nemotron.service) oc_lane=nemotron ;;
    *) oc_lane=27b ;;
  esac
  oc_sum_before="$({ cat "$CONFIG_DIR/opencode.json" "$HOME/.config/opencode/opencode.json" "$HOME/.config/opencode/opencode.jsonc" 2>/dev/null || true; } | sha256sum)"
  for oc_json in "$CONFIG_DIR/opencode.json" "$HOME/.config/opencode/opencode.json" "$HOME/.config/opencode/opencode.jsonc"; do
    [ -f "$oc_json" ] || continue
    # the root "model" as opencode reads it, and only with this file's own provider of the lane: a grep took an
    # agent's model or a commented line for it, and the removal of nothing for a removal (review of the Nano lane, R16)
    was_default=0; oc_def_rc=0
    python3 "$HERE/clients/oc-merge-limits.py" "$oc_json" --names-default "$VLANE" >/dev/null || oc_def_rc=$?
    [ "$oc_def_rc" -eq 0 ] && was_default=1
    [ "$oc_def_rc" -eq 4 ] && echo "NOTE: $oc_json names $VLANE as its default model, a choice of yours left as it is: point its \"model\" at a model this box serves"
    python3 "$HERE/clients/oc-merge-limits.py" "$oc_json" --remove-provider "$VLANE" || {
      # A personal provider with the same ID still owns its model and compaction.
      [ "$?" -eq 3 ] || echo "NOTE: could not remove $VLANE from $oc_json. Keeping the current default."
      continue
    }
    [ "$was_default" -eq 1 ] || continue
    python3 "$HERE/clients/oc-point-default.py" "$oc_json" "$oc_lane" "" "" \
      || echo "NOTE: could not point $oc_json at the $oc_lane lane; set its \"model\" field yourself"
    # The compaction with it, from the window of the model put back: sized from Kolibri's, it kept
    # 46,000 tokens verbatim where a 27B at 1M keeps 132,000 (found in review, 2026-10-14).
    # Under OpenCode 2's shape (limit.context the window, limit.input the compaction's) it is sized from oc-fit-limits.py's
    # safe_prompt, as install.sh and switch-model.sh size it from the lane's pair: 200,000 kept on the Qwen4 lane, where
    # its limit.context, the window, would keep 254,000 (code reviews of v1.63.0 and v1.63.1).
    oc_def_ctx="$(python3 - "$HERE/clients/oc-merge-limits.py" "$oc_json" "$HERE/clients/oc-fit-limits.py" <<'PYCTX' || true
import importlib.util, sys
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
ocm, fit = load("ocm", sys.argv[1]), load("ocfit", sys.argv[3])
j = ocm.load(open(sys.argv[2], encoding="utf-8").read())
prov, _, mid = str(j.get("model") or "").partition("/")
entry = ((j.get("provider") or {}).get(prov) or {}).get("models", {}).get(mid) or {}
lim = (entry.get("limit") or {}) if isinstance(entry, dict) else {}
ctx, inp, out = lim.get("context"), lim.get("input"), lim.get("output")
if isinstance(ctx, int) and ctx > 0 and isinstance(out, int) and fit.v2_shape(ctx, inp):
    ctx = fit.safe_prompt(ctx, inp, out)
print(ctx if isinstance(ctx, int) and ctx > 0 else "")
PYCTX
)"
    oc_def_keep=""
    [ -n "$oc_def_ctx" ] && oc_def_keep="$("$HERE/clients/oc-limits.sh" --preserve "$oc_def_ctx" 2>/dev/null || true)"
    if [ -n "$oc_def_keep" ]; then
      # OC_MAJOR from the marker, as install.sh exports it: on a box that chose OpenCode 2
      # the compaction block is written in the v2 shape (keep.tokens + background)
      OC_MAJOR="$(head -1 "$CONFIG_DIR/opencode.major" 2>/dev/null || echo 1)" \
        python3 "$HERE/clients/oc-merge-limits.py" "$oc_json" --compaction "$oc_def_keep" \
        || echo "NOTE: could not size the compaction of $oc_json for the $oc_lane lane ($oc_def_keep tokens); set it yourself"
    fi
  done
  if [ -d "$CONFIG_DIR/pi" ] || [ -d "$CONFIG_DIR/omp" ]; then
    python3 "$HERE/clients/pi-gen.py" --config "$CONFIG_DIR/opencode.json" --out "$CONFIG_DIR" \
      || echo "NOTE: could not regenerate the pi/omp artifacts; run ./clients/pi-gen.py by hand"
  fi
  # A restart that fails (no ticket, no terminal) is said: the uninstall goes on. As this function's
  # last line it was its return code, and set -e stopped the installer half done (found in review,
  # 2026-10-16).
  if [ "$oc_sum_before" != "$({ cat "$CONFIG_DIR/opencode.json" "$HOME/.config/opencode/opencode.json" "$HOME/.config/opencode/opencode.jsonc" 2>/dev/null || true; } | sha256sum)" ] \
     && systemctl is-active --quiet opencode-web.service 2>/dev/null; then
    if sudo systemctl restart opencode-web.service; then
      echo "opencode-web.service restarted so it reads the change"
    else
      echo "NOTE: opencode-web.service could not restart; it reads the change at its next start: sudo systemctl restart opencode-web.service"
    fi
  fi
  return 0
}

# Its container, the builds of its image no other installed unit names (lanes.sh), its own caches
# and the key's middleware unless another vLLM lane runs it; the checkpoints stay, said.
vlane_uninstall_runtime(){  # $1 the image's repository, $2 the base image, $3... the checkpoints' repos
  local image_repo="$1" base="$2" u r d keep=""; shift 2
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  lane_prune_images "$image_repo" ""
  echo "the base image $base stays (docker rmi it yourself if nothing else uses it)"
  # vLLM writes its caches as root inside the container: what the user cannot remove, sudo does
  rm -rf "$CONFIG_DIR/$VLANE-cache" 2>/dev/null || sudo rm -rf --one-file-system "$CONFIG_DIR/$VLANE-cache"
  # The key's middleware is every vLLM lane's (the unit mounts it, read-only, at every start): it
  # stays while another one is installed. Removed by either, it left the other's engine without it.
  for u in qwen38-kolibri.service qwen38-nemotron.service qwen38-nemotron-super.service qwen38-flash-local.service qwen38-ornith-122b.service qwen38-lfm3.service qwen38-mistral-5-nano.service; do
    [ "$u" != "$UNIT" ] && [ -f "$LANES_UNIT_DIR/$u" ] && keep=1
  done
  if [ -n "$keep" ]; then
    echo "vllm-auth kept: another vLLM lane uses it too"
  else
    rm -rf "$CONFIG_DIR/vllm-auth"
  fi
  for r in "$@"; do
    d="$HF_CACHE/hub/models--${r//\//--}"
    [ -d "$d" ] && echo "checkpoint kept, delete it yourself for the space: rm -rf $d"
  done
  return 0
}

# ── The service: the one part that needs root ────────────────────────────────────────────────
# The start scripts the unit runs before every start, and the middleware that asks the key on every
# route of the engine (see vllm_engine_auth.py), in a folder of its own the unit mounts read-only on
# the module path; and the lane's caches, made here as this user so that docker does not make them
# as root when it mounts them.
vlane_service_files(){  # $1... the lane's cache folders
  mkdir -p "$CONFIG_DIR" "$@"
  cmp -s "$HERE/lanes/engine-preflight.sh" "$CONFIG_DIR/engine-preflight.sh" \
    || install -m 755 "$HERE/lanes/engine-preflight.sh" "$CONFIG_DIR/engine-preflight.sh"
  cmp -s "$HERE/lanes/engine-secrets.sh" "$CONFIG_DIR/engine-secrets.sh" \
    || install -m 755 "$HERE/lanes/engine-secrets.sh" "$CONFIG_DIR/engine-secrets.sh"
  mkdir -p "$CONFIG_DIR/vllm-auth"
  cmp -s "$HERE/servers/vllm_engine_auth.py" "$CONFIG_DIR/vllm-auth/vllm_engine_auth.py" \
    || install -m 644 "$HERE/servers/vllm_engine_auth.py" "$CONFIG_DIR/vllm-auth/vllm_engine_auth.py"
}

# The checkpoint's own chat template with this lane's fixes (patch-template.py), written to $1: again at
# every install and every switch, and left as it is, mtime included, when nothing changed. The rest is
# the lane's TEMPLATE_FIXES: VAR=value for patch-template.py's environment, --options for its command
# line. One function for the vLLM lanes that patch their template (Qwen3.8 Flash-Next FP4-Local, Ornith), which had
# the same lines each (code review, 2026-10-24).
vlane_template(){  # $1 the file, then the lane's TEMPLATE_FIXES
  local out="$1" a envs=() opts=()
  shift
  for a in "$@"; do
    case "$a" in --*) opts+=("$a") ;; *=*) envs+=("$a") ;; *) die "vlane_template: $a is neither VAR=value nor --option" ;; esac
  done
  env ${envs[@]+"${envs[@]}"} python3 "$HERE/lanes/patch-template.py" ${opts[@]+"${opts[@]}"} "$HF_CACHE" "$out" "$MODEL_REV" "$MODEL" \
    || die "the chat template could not be patched (the lines above say why)"
}

# The same when the units alone are installed (--units-only), if the pinned checkpoint is in the cache
# already: the unit mounts the template, and an update that took this path on a box that had served the
# lane (its image pruned since) put a unit whose start docker refuses (code review, 2026-10-24). Without
# the checkpoint, the lane's first Load writes it before starting it.
vlane_template_if_cached(){  # $1 the file, then the lane's TEMPLATE_FIXES
  [ -f "$HF_CACHE/hub/models--${MODEL//\//--}/snapshots/$MODEL_REV/chat_template.jinja" ] || return 0
  vlane_template "$@"
}

# The rendered unit put in place (lanes.sh's unit_put), and what that means for a lane that serves:
# it goes on serving the unit, the runtime and the start scripts it started with, said here when no
# proof follows to restart it, whether this run or an earlier update changed them (an update leaves
# a serving lane serving, and said nothing for the image and video lanes: found in review,
# 2026-10-14). LANE_FILES is what the proof's restart decision reads too.
vlane_put_unit(){  # $1 the rendered unit, $2... what else the lane's start reads (its own files)
  grep -q '__[A-Z][A-Z0-9_]*__' "$1" \
    && die "the unit template still holds an unsubstituted placeholder: $(grep -o '__[A-Z][A-Z0-9_]*__' "$1" | sort -u | tr '\n' ' ')"
  # A lane that starts at boot keeps the unit it has when the new one mounts a file not written yet:
  # an update that found the lane's checkpoint out of reach (its cache on a disk absent then) runs its
  # installer --units-only, which writes no chat template, and docker refuses an absent source, so the
  # lane would not have come back at the next boot (found in review, 2026-10-24). A lane that does not
  # start at boot takes the new unit: its next Load writes what it mounts before it starts.
  if ! cmp -s "$1" "$INSTALLED" && systemctl is-enabled --quiet "$UNIT" 2>/dev/null; then
    local src missing=""
    # line by line: a source with a space (a HOME with one) is one path, and a for over $(...) cut it in two,
    # both halves read missing (fifth review of v1.52.0, 2026-11-19, GLM 5.3)
    while IFS= read -r src; do
      [ -e "$src" ] || missing="$missing $src"
    done < <(grep -o 'type=bind,source=[^,]*' "$1" | cut -d= -f3)
    if [ -n "$missing" ]; then
      echo "NOTE: $VLANE_SHORT starts at boot, and its new unit mounts what is not there yet:$missing. The unit it has is kept; a Load, or ./install.sh once its checkpoint is in reach, brings the new one."
      # an update (PENDING_PUT=1) says so as for every unit that waits: the new unit and what it lacks wait for
      # the lane's Load, which writes them. unit_pending_put writes the .needs from unit_needs, which already
      # says each mount it lacks as a path line (lanes.sh), so nothing is appended here again (sixth review of
      # v1.52.0, 2026-11-19, GLM 5.3: every file came out twice on the card). Nothing waited, a wait of an earlier
      # run stayed, and install.sh went on to update the lane whole (Vibe's blind review of v1.52.0, Mistral Large 4).
      # Not an update: the boot lane keeps the unit it has (the note above says why).
      if [ "${PENDING_PUT:-0}" != 1 ]; then
        return 0
      fi
      # An update: the wait is posed only when the unit in place has all it reads, the very decision
      # lanes.sh's unit_put makes (unit_put_waits), not a second copy that diverges (seventh pass of the
      # v1.52.0 reviews, 2026-11-19: a lane that cannot serve as it is got its new unit waiting, where
      # unit_put puts it in place and its Load prepares it).
      if unit_put_waits "$1" "$INSTALLED"; then
        unit_pending_put "$1" "$INSTALLED" || return 1
        return 0
      fi
      # the unit in place lacks what it reads too: it has nothing to keep, the new unit goes in place below
      # (unit_put), and the lane's Load prepares what it reads
    fi
  fi
  local put
  put="$(unit_put "$1" "$INSTALLED")"
  shift
  case "$put" in
    same) echo "unit unchanged" ;;
    pending) echo "its new unit waits for its Load, the one in place kept: it lacks $(unit_pending_says "$INSTALLED")" ;;
    deps) sudo systemctl daemon-reload
          echo "unit updated: only its comments or the lines naming the other lanes changed, which the lane does not read" ;;
    *)    sudo systemctl daemon-reload
          echo "unit installed at $INSTALLED" ;;
  esac
  LANE_FILES=("$INSTALLED" "$CONFIG_DIR/vllm-auth/vllm_engine_auth.py" "$CONFIG_DIR/engine-preflight.sh" "$CONFIG_DIR/engine-secrets.sh")
  # A unit that runs no engine-secrets.sh does not read it (the Qwen3.8 Flash-Next FP4-Local lane's), and the files a
  # lane's own start reads come before the note: added after it, a change of them alone said nothing
  # (found in review, 2026-10-20). One that mounts no vllm-auth does not read the key's middleware either (a
  # llama.cpp lane's, whose server asks the key itself): a new middleware said it ran older files.
  grep -q 'engine-secrets\.sh' "$INSTALLED" 2>/dev/null || unset 'LANE_FILES[3]'
  grep -q 'vllm-auth' "$INSTALLED" 2>/dev/null || unset 'LANE_FILES[1]'
  LANE_FILES+=("$@")
  if [ "$SMOKE" -eq 0 ] && lane_serves_older "$UNIT" "${LANE_FILES[@]}"; then
    echo "NOTE: $VLANE_SHORT runs older files than the ones installed now (its unit, its runtime or its start scripts); it runs these after: sudo systemctl restart $UNIT   (or Load it again from the cockpit)"
  fi
}

# ── The preflight and the room ───────────────────────────────────────────────────────────────
vlane_preflight(){  # $1... the files of the repository this needs beside it
  local f
  case "$(uname -m)" in aarch64|arm64) : ;; *) die "this lane is verified on the DGX Spark's ARM64 GB10 only (this box is $(uname -m))." ;; esac
  command -v nvidia-smi >/dev/null || die "nvidia-smi not found: this needs the NVIDIA driver."
  command -v docker >/dev/null || die "docker is required (stock on DGX OS)."
  docker info >/dev/null 2>&1 || die "docker does not answer for $(id -un). Is it running, and is $(id -un) in the docker group?"
  [ -s "$CONFIG_DIR/api-key" ] || die "no API key at $CONFIG_DIR/api-key. Run ./install.sh first: this lane serves behind the proxy with that key."
  for f in "$@"; do
    [ -f "$HERE/$f" ] || die "$f is missing in this clone: run it from the repository."
  done
}

# Measured where each part lands: the weights go to HF_CACHE, the image to Docker's own disk. What
# the cache already holds of the checkpoints comes off their share, by bytes; an image built, or
# its base pulled, needs no room. -L: a cache moved to another disk behind a symlink
# (~/.cache/huggingface on an SSD) is on that disk; the link's own device is the home directory's,
# which skipped Docker's check. Reads WEIGHTS_GB, IMAGE_GB, LOCAL_IMAGE and MODE; sets WEIGHTS_NEED,
# IMAGE_NEED and DOCKER_ROOT, and refuses when a disk is short, before anything is downloaded.
vlane_room(){  # $1 the base image, then checkpoint repos or --snapshot DIR name=bytes ...
  local base="$1" r b have=0 what free_w free_d hf_dev docker_dev dl_gb need dir entry name size
  shift
  what="checkpoint"
  if [ "${1:-}" = --snapshot ]; then
    # Count the selected revision only. Sizes estimate room. Fetch still verifies every digest.
    dir="$2"; shift 2
    [ "$#" -gt 0 ] || die "empty file list for $VLANE"
    need=0
    for entry in "$@"; do
      name=${entry%=*}; size=${entry##*=}
      [[ $entry == *=* && $name =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ && $size =~ ^[1-9][0-9]*$ ]] \
        || die "invalid file size for $VLANE"
      if [ ! -f "$dir/$name" ] || [ "$(stat -Lc %s -- "$dir/$name" 2>/dev/null || true)" != "$size" ]; then
        need=$((need + size))
      fi
    done
  else
    [ "$#" -eq 1 ] || what="checkpoints"
    for r in "$@"; do
      b="$({ du -s --apparent-size -B1 -L "$HF_CACHE/hub/models--${r//\//--}/blobs" 2>/dev/null || true; } | cut -f1)"
      have=$(( have + ${b:-0} ))
    done
    need=$((WEIGHTS_GB * 1000000000 - have))
    [ "$need" -ge 0 ] || need=0
  fi
  # df -BG and the Docker estimate count GiB. Download estimates are in decimal GB.
  WEIGHTS_NEED=$(( (need + 1073741823) / 1073741824 ))
  dl_gb=$(( (need + 999999999) / 1000000000 ))
  # --prepare: the checkpoints are the Load's switch's to fetch, and to measure
  [ "$MODE" = prepare ] && WEIGHTS_NEED=0
  DOCKER_ROOT="$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)"
  IMAGE_NEED="$IMAGE_GB"
  docker image inspect "$LOCAL_IMAGE" >/dev/null 2>&1 && IMAGE_NEED=0
  if [[ $VLANE != mistral-5-nano ]] && docker image inspect "$base" >/dev/null 2>&1; then IMAGE_NEED=0; fi
  [ "$MODE" = units ] && return 0
  hf_dev="$(existing "$HF_CACHE")"; docker_dev="$(existing "$DOCKER_ROOT")"
  if [[ $VLANE == mistral-5-nano ]]; then
    nano_disk_room "$need" "$((IMAGE_NEED * 1073741824))" "$hf_dev" "$docker_dev"
  else
    free_w="$(free_gb_at "$HF_CACHE")"; free_d="$(free_gb_at "$DOCKER_ROOT")"
    if [ "$(stat -L -c %d "$hf_dev")" = "$(stat -L -c %d "$docker_dev")" ]; then
      [ "${free_w:-0}" -ge "$((WEIGHTS_NEED + IMAGE_NEED))" ] \
        || die "${free_w:-?} GiB free on the disk of $HF_CACHE and $DOCKER_ROOT, this needs about $((WEIGHTS_NEED + IMAGE_NEED)) GiB ($WEIGHTS_NEED for the $what, $IMAGE_NEED for the image). Free some space, or ./install.sh --no-$VLANE to leave this lane out."
    else
      [ "${free_w:-0}" -ge "$WEIGHTS_NEED" ] \
        || die "${free_w:-?} GiB free under HF_CACHE=$HF_CACHE, the $what need$([ "$what" = checkpoint ] && echo s) about $WEIGHTS_NEED GiB more. Free some space, or ./install.sh --no-$VLANE."
      [ "${free_d:-0}" -ge "$IMAGE_NEED" ] \
        || die "${free_d:-?} GiB free under $DOCKER_ROOT, the image needs about $IMAGE_NEED GiB. Free some space, or ./install.sh --no-$VLANE."
    fi
  fi
  echo "OK: $(uname -m), key present, $what $([ "$MODE" = prepare ] && echo "left to the Load's switch" || { [ "$WEIGHTS_NEED" -eq 0 ] && echo 'already cached'; } || echo "about $dl_gb GB to download") into $HF_CACHE, engine on $ENGINE_BIND:$PORT"
}

# ── The checkpoints ──────────────────────────────────────────────────────────────────────────
# In the lane's own image, with its huggingface_hub, as install.sh does for the other text lanes,
# with the same Xet ban (the classic CDN path measured 89 MB/s where Xet stalled at 0 to 8), through
# ckpt-fetch.py, the one fetch of every lane's checkpoint: --offline-first takes a snapshot the cache
# holds only when every shard its index names is there (huggingface_hub's own check sees a missing
# file only with its tree cache). The token by name: docker takes the value from its own
# environment, so it is in no argv. The byte count when the script is there: a mount of a missing
# file makes a root-owned directory.
vlane_fetch(){  # $1 the repo, $2 the revision, $3 optional: pin or fill, passed to ckpt-fetch.py's --refs-main,
                # $4... ckpt-fetch.py's own options (--allow "..." for a part of the revision only, --sha256 PATH=SHA256)
  local token_args=() progress_args=() refs_args=() extra=()
  [ -n "${3:-}" ] && refs_args=(--refs-main "$3")
  [ $# -gt 3 ] && extra=("${@:4}")
  mkdir -p "$HF_CACHE"
  [ -f "$HERE/lanes/hf-progress.py" ] && progress_args=(-v "$HERE/lanes/hf-progress.py:/opt/qwen38/hf-progress.py:ro")
  local net=host binds=(-v "$HF_CACHE":/hf) files pull=()
  if [[ ${VLANE:-} == mistral-5-nano ]]; then pull=(--init --pull=never); fi
  if [[ ${VLANE:-} == mistral-5-nano && ${WEIGHTS_NEED:-1} == 0 ]]; then
    files="$(bash "$HERE/servers/nano-preflight.sh" --mounts "$HF_CACHE" "$2" "/hf/hub/models--${1//\//--}")" \
      || die "Nano checkpoint links unavailable"
    read -r -a binds <<< "$files"
    [ "${#binds[@]}" -eq 8 ] || die "incomplete Nano checkpoint"
    net=none
    extra+=(--cached-only)
  elif [ -n "${HF_TOKEN:-}" ]; then
    export HF_TOKEN
    token_args=(-e HF_TOKEN)
  fi
  docker run --rm "${pull[@]}" --network "$net" --user "$(ckpt_fetch_user)" --entrypoint python3 \
    -e HF_HOME=/hf -e HF_HUB_DOWNLOAD_TIMEOUT=30 -e HF_HUB_DISABLE_XET=1 -e HF_HUB_DISABLE_PROGRESS_BARS "${token_args[@]}" \
    -v "$HERE/lanes/ckpt-fetch.py:/opt/qwen38/ckpt-fetch.py:ro" "${progress_args[@]}" \
    "${binds[@]}" "$LOCAL_IMAGE" /opt/qwen38/ckpt-fetch.py "$1" "$2" --offline-first "${refs_args[@]}" "${extra[@]}" \
    || die "download of $1 failed. Causes: no internet, HuggingFace throttling an unauthenticated download (set HF_TOKEN=<your token>), a pinned revision removed upstream, or a permission error in $HF_CACHE. Re-running resumes."
}

# ── The proof ────────────────────────────────────────────────────────────────────────────────
# A reply and a tool call, then the box goes back to the lane it was serving; the key in none of the
# lane's journal lines. Reads VLANE_SERVED (the model name it serves), VLANE_KWARGS (the
# chat_template_kwargs for this model, empty to omit the field), VLANE_PARSERS (what to suspect when no tool call
# comes back: "the qwen3_coder parser is"), VLANE_BOOT (its boot on the reference box, said while it
# loads), VLANE_WAIT_MIN (how long it is given, in minutes), and VLANE_REPLY_TOKENS when the first reply needs more
# than 64 tokens (a lane whose template reasons before every answer and has no switch to turn it off: the Liquid AI
# LFM2.5 24B-A2B lane's). A lane proved with its reasoning on (the DeepSeek V4.1 Flash 1214 lane's, which reasons before
# it calls a tool, in the call's budget) sets VLANE_TOOL_TOKENS, the tool call's budget past its 2,048, and VLANE_ASK_S,
# the seconds each request is given past its 300: 8,192 tokens at its 32 a second take 260 s (ds4-dfm-rs, the GPU clock
# capped at 2,000 MHz, 2026-12-17). VLANE_TOP adds fields at the top of both requests, after
# their chat_template_kwargs: the DeepSeek lane's engine, ds4-dfm-rs, reads the reasoning effort there alone, and V4.1
# reasons only when asked. VLANE_READY_PATH is the route that answers once the engine serves, /health by default:
# ds4-dfm-rs's server (the DeepSeek lane's) has none, and opens its port only once its model is loaded, so its
# /v1/models answering says it serves.
vlane_prove(){
  local u r0 ready=0 i code journal_copy template_field=""
  if [ -n "${VLANE_KWARGS:-}" ]; then
    template_field=',"chat_template_kwargs":'"$VLANE_KWARGS"
  fi
  # The proof restarts a lane serving older files than the service step put in place (LANE_FILES):
  # run before that step, it would find none and prove the engine that ran (found in review,
  # 2026-10-16: "${LANE_FILES[@]}" of an array never set expands to nothing, even under set -u).
  { [ -n "${LANE_FILES+x}" ] && [ "${#LANE_FILES[@]}" -gt 0 ]; } \
    || die "the proof runs before the service step (repo bug: please open an issue)"
  VLANE_WAS=""
  for u in qwen38-sglang.service qwen38-flash.service qwen38-image.service qwen38-video.service qwen38-kolibri.service qwen38-nemotron.service qwen38-nemotron-super.service qwen38-flash-local.service qwen38-ornith-122b.service qwen38-flash-unsloth.service qwen38-image-h3.service qwen38-transcribe.service qwen38-lfm25.service qwen38-lfm3.service qwen38-inkling.service qwen38-muse-glimmer.service qwen38-qwen4-35b.service qwen38-qwen4-35b-fp8.service qwen38-cyber-frost-35b.service qwen38-deepseek-v41.service qwen38-mistral-5-nano.service; do
    [ "$u" = "$UNIT" ] && continue
    systemctl is-active --quiet "$u" 2>/dev/null && VLANE_WAS="$u"
  done
  VLANE_WAS_SELF=0
  systemctl is-active --quiet "$UNIT" 2>/dev/null && VLANE_WAS_SELF=1
  [ -n "$VLANE_WAS" ] && echo "note: $VLANE_WAS is serving and will be stopped for this test, then started again."
  # From here on the serving lane is down: putting it back cannot live on the happy path.
  trap vlane_restore_lane EXIT
  KEY="$(head -1 "$CONFIG_DIR/api-key")"
  SINCE="$(date '+%Y-%m-%d %H:%M:%S')"
  # A lane that runs older files than the ones installed now restarts for the proof: the engine that
  # runs proved nothing about what this run installed (found in review, 2026-10-14).
  if [ "$VLANE_WAS_SELF" -eq 1 ] && lane_serves_older "$UNIT" "${LANE_FILES[@]}"; then
    echo "$VLANE_SHORT runs older files than the ones installed now (its unit, its runtime or its start scripts): it restarts to prove these"
    sudo systemctl restart "$UNIT"
  elif [ "$VLANE_WAS_SELF" -eq 0 ]; then
    sudo systemctl start "$UNIT"
  fi
  # read after the start: a start or a restart resets the count, and one read before it, from a
  # unit that had restarted on its own before, let as many crashes of the new one go unseen (found
  # in review, 2026-10-14)
  r0="$(systemctl show -p NRestarts --value "$UNIT" 2>/dev/null | tr -dc '0-9')"
  for i in $(seq 1 $((VLANE_WAIT_MIN * 60 / 8))); do
    curl -fsS -m 3 "http://127.0.0.1:$PORT${VLANE_READY_PATH:-/health}" >/dev/null 2>&1 && { ready=1; break; }
    if [ "$(systemctl is-active "$UNIT" || true)" = failed ] \
       || [ "$(systemctl show -p NRestarts --value "$UNIT" 2>/dev/null | tr -dc '0-9')" -gt "${r0:-0}" ]; then
      { sudo journalctl -u "$UNIT" --since "$SINCE" --no-pager || true; } | tail -40
      die "the lane died while starting; the journal above says why."
    fi
    [ $((i % 15)) -eq 0 ] && echo "  still loading... ($((i * 8)) s; $VLANE_BOOT on the reference box)"
    sleep 8
  done
  # a journal that cannot be read (sudo without a ticket) must not end this before the reason:
  # under pipefail it did, with only sudo's own line printed (found in review, 2026-10-14)
  [ "$ready" -eq 1 ] || { { sudo journalctl -u "$UNIT" --since "$SINCE" --no-pager || true; } | tail -40; die "the lane did not answer ${VLANE_READY_PATH:-/health} within $VLANE_WAIT_MIN min. The journal above says why."; }
  echo "up after ~$(( (i - 1) * 8 )) s"
  if [[ $VLANE_SERVED == mistral-5-nano ]]; then
    systemctl is-active --quiet "$UNIT" || die "Nano is not active. Check which service owns its port."
  fi
  OUT="$(mktemp)"
  code="$(vlane_ask '{"model":"'"$VLANE_SERVED"'","messages":[{"role":"user","content":"Reply with exactly: READY"}],"max_tokens":'"${VLANE_REPLY_TOKENS:-64}""$template_field""${VLANE_TOP:-}"'}')"
  [ "$code" = 200 ] || { echo "HTTP ${code:-000}: $(head -c 300 "$OUT")"; die "the lane came up and its first generation failed (HTTP ${code:-000})."; }
  python3 - "$OUT" "$VLANE_SERVED" <<'PY' || die "the lane answered 200 without the expected reply."
import json, sys
choice = json.load(open(sys.argv[1]))["choices"][0]
m = choice["message"]
text = (m.get("content") or "").strip()
if sys.argv[2] == "mistral-5-nano" and (text != "READY" or choice.get("finish_reason") != "stop" or m.get("tool_calls")):
    raise SystemExit("Nano did not complete the exact reply")
if "READY" not in text:
    raise SystemExit(f"reply: {text[:200]!r}")
print(f"   reply: {text[:40]!r}")
PY
  code="$(vlane_ask '{"model":"'"$VLANE_SERVED"'","messages":[{"role":"user","content":"What is the weather in Berlin? Use celsius."}],"max_tokens":'"${VLANE_TOOL_TOKENS:-2048}""$template_field""${VLANE_TOP:-}"',"tools":[{"type":"function","function":{"name":"get_weather","description":"Get the current weather for a city.","parameters":{"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city"]}}}]}')"
  [ "$code" = 200 ] || { echo "HTTP ${code:-000}: $(head -c 300 "$OUT")"; die "the tool-call request failed (HTTP ${code:-000})."; }
  python3 - "$OUT" "$VLANE_SERVED" <<'PY' || die "the lane did not return a parsed tool call ($VLANE_PARSERS not in effect?)."
import json, sys
choice = json.load(open(sys.argv[1]))["choices"][0]
m = choice["message"]
calls = m.get("tool_calls") or []
if not calls or calls[0]["function"]["name"] != "get_weather":
    raise SystemExit(f"no get_weather call: {json.dumps(m)[:300]}")
args = json.loads(calls[0]["function"]["arguments"])
if sys.argv[2] == "mistral-5-nano":
    if (choice.get("finish_reason") != "tool_calls" or len(calls) != 1
            or calls[0].get("type") != "function" or args != {"city": "Berlin", "unit": "celsius"}):
        raise SystemExit("Nano did not complete the requested Berlin weather call in celsius")
print(f"   tool call: get_weather({args})")
PY
  # The key must not be in the lane's journal (vLLM masks api_key in its argument log line).
  # Read whole first, then searched: piped into grep -q under pipefail, a journal long enough
  # to fill the pipe died of SIGPIPE at the first match, and the check read "not found".
  journal_copy="$(mktemp)"
  # shellcheck disable=SC2024  # the copy is this user's own temporary file, written by this shell
  if ! sudo journalctl -u "$UNIT" --since "$SINCE" --no-pager > "$journal_copy" 2>/dev/null; then
    rm -f "$journal_copy"; die "the lane's journal could not be read to check the key is not in it."
  fi
  if grep -q -F -f <(head -1 "$CONFIG_DIR/api-key") "$journal_copy"; then
    rm -f "$journal_copy"; die "the API key appears in the lane's journal: rotate it, and report this."
  fi
  echo "   the key is in none of the lane's $(wc -l < "$journal_copy") journal lines"
  rm -f "$journal_copy"
  # the trap stops the lane and brings the serving lane back, whichever way this ends
}
vlane_restore_lane(){
  [ "$VLANE_WAS_SELF" -eq 1 ] || sudo systemctl stop "$UNIT" 2>/dev/null || true
  if [ -n "$VLANE_WAS" ]; then
    echo "starting $VLANE_WAS again"
    sudo systemctl start "$VLANE_WAS" || echo "WARNING: could not restart $VLANE_WAS. Do it by hand: sudo systemctl start $VLANE_WAS"
  fi
  rm -f "${RENDER:-}" "${OUT:-}"
}
vlane_ask(){  # $1: the request's body; the reply lands in $OUT, the HTTP code is printed
  if [[ $VLANE_SERVED == mistral-5-nano ]]; then
    # A successful /health on a busy port cannot authenticate the service.
    # Local verifies both the model and each socket before sending a key.
    if python3 -IB - "$CONFIG_DIR" "$PORT" "$VLANE_ASK_S" "$1" > "$OUT" <<'PY'
import json, runpy, sys
from pathlib import Path
root = Path(sys.argv[1])
client = runpy.run_path(str(root / "nano-warmup.py"))["Local"](
    int(sys.argv[2]), (root / "api-key").read_text().splitlines()[0])
if not client.ready():
    raise SystemExit("Could not verify the local Nano server and model")
body = json.loads(sys.argv[4])
if body.get("tools"):
    body["tools"][0]["function"]["parameters"]["required"] = ["city", "unit"]
reply = client.request("/v1/chat/completions", body, timeout=int(sys.argv[3]))
json.dump(reply, sys.stdout)
PY
    then printf 200
    else printf 000
    fi
    return
  fi
  curl -sS -o "$OUT" -w '%{http_code}' -m "${VLANE_ASK_S:-300}" "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H @<(printf 'Authorization: Bearer %s\n' "$KEY") -H 'Content-Type: application/json' -d "$1" || true
}
