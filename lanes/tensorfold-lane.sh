# shellcheck shell=bash
# tensorfold-lane.sh: what the TensorFold lanes' installers share (install-qwen4-35b-fp8.sh, install-cyber-frost-35b.sh).
# Sourced after lanes.sh, never run. Each installer keeps what is its own (its pins, its words) and names itself first,
# as a vLLM or llama.cpp lane's does:
#
#   VLANE        the lane (qwen4-35b-fp8, cyber-frost-35b): its opencode provider, the record of the text lane it took
#                the boot from (lanes.sh), its --no-<lane>, the folder of its view
#   VLANE_SHORT  the lane in a sentence, by its official name (Qwen4 35B-A3B FP8, Cyber-Frost 35B FP8)
#   UNIT, INSTALLED, CONTAINER, CONFIG_DIR, HERE; and, for each part below, what it says it reads.
#
# TensorFold (Zig and CUDA, Apache-2.0) is served from the image MiaAI-Lab's recipe builds (TENSORFOLD_IMAGE below),
# with that recipe's engine settings but two (the sampling and the images, the units say why), by this repository's own
# unit: on 127.0.0.1 behind the proxy and the box's key, the Hugging Face cache read-only, the recipe's start.sh never
# run. What vllm-lane.sh holds that is no vLLM's (the engine's port and bind, the uninstall of the unit and of the
# clients' entries, the preflight, the room, the proof, and the way a rendered unit is put in place) is every text
# lane's on an engine of its own: it is sourced from there, not copied, as llamacpp-lane.sh does. What is the TensorFold
# lanes' own is here: the image and the refusal to pull it while this release pins no digest of it, the checkpoints'
# files fetched with Python's standard library (gguf-fetch.py: the image has no Python, its runtime stage being CUDA's
# base image and the engine), the view of those files the engine reads, the check of that view at the unit's start
# (tensorfold-files.sh), and the engine's uninstall. No key middleware: TensorFold asks the key itself on every route
# but /health, read from a file (--api-key-file) it opens without following a link, a regular file no other user can
# read (its server/auth.zig).

# shellcheck source=lanes/vllm-lane.sh
. "$HERE/lanes/vllm-lane.sh"

# ── The image ────────────────────────────────────────────────────────────────────────────────
# The one place the image is pinned, at column 0 like the other pins: switch-model.sh, check-pins.sh and the cockpit read
# it here. TensorFold as MiaAI-Lab's recipe builds it: their repository github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark at
# TENSORFOLD_RECIPE_COMMIT (Apache-2.0), its TensorFold/Dockerfile.source (TensorFold's source as the recipe vendors it,
# built for sm_121 with CUDA 13.0, its vision decoders and its grammar library), built once and published by this project
# as ghcr.io/hasso5703/tensorfold-miaai (2026-12-10), pulled by its digest: the recipe's image unchanged, with TensorFold's
# and the recipe's licences, notices and credit added in /usr/share/doc/tensorfold-miaai. docs/tensorfold-lanes.md says how
# to build the same image from their source.
TENSORFOLD_IMAGE="ghcr.io/hasso5703/tensorfold-miaai@sha256:8239a5702aed8df406eae51b2043484c0d7257064a6b22f9fbdeffe7e7715cd5"
TENSORFOLD_RECIPE_REPO="MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark"
TENSORFOLD_RECIPE_COMMIT="9d5ad0d9143afea23876a37e557eddc2b4670fc4"

# True when TENSORFOLD_IMAGE names an image by its full digest, the only form this pulls.
tlane_image_published(){
  [[ "$TENSORFOLD_IMAGE" =~ ^[a-z0-9.-]+(/[a-z0-9._-]+)+@sha256:[0-9a-f]{64}$ ]]
}
# The refusal, before anything is pulled, while the image is the placeholder.
tlane_image_or_die(){
  tlane_image_published && return 0
  die "the TensorFold image is not published yet: this release pins no digest of ${TENSORFOLD_IMAGE%@*} (TENSORFOLD_IMAGE in lanes/tensorfold-lane.sh), so there is nothing to pull and the $VLANE_SHORT lane cannot be prepared on this box. Its unit is in place; a release that pins the image's digest makes its Load work. The image is MiaAI-Lab's recipe built as it stands (github.com/$TENSORFOLD_RECIPE_REPO at ${TENSORFOLD_RECIPE_COMMIT:0:12}, its TensorFold/Dockerfile.source): docs/tensorfold-lanes.md says how to build it yourself."
}

# ── The pinned files ─────────────────────────────────────────────────────────────────────────
# A file of a checkpoint, pinned by its installer as PATH=DIGEST:SIZE (gguf-fetch.py's form: an LFS file by its sha256,
# a small one by its git blob id, as the Hub's API gives them): its blob and its link in the cache.
tlane_blob(){  # $1 the repo, $2 PATH=DIGEST:SIZE
  local rest="${2##*=}"
  printf '%s\n' "$HF_CACHE/hub/models--${1//\//--}/blobs/${rest%%:*}"
}
tlane_path(){  # $1 the repo, $2 the revision, $3 PATH=DIGEST:SIZE: where the snapshot links it, on the host
  printf '%s\n' "$HF_CACHE/hub/models--${1//\//--}/snapshots/$2/${3%=*}"
}
# The GB (10^9 bytes, as the Hub states sizes) of these files that are not whole in the cache yet, rounded up: what
# the fetch is checked against before a byte comes. The repository's blobs folder may hold files of other revisions, which
# vlane_room's count of a repo's blobs would take off the need.
tlane_missing_gb(){  # $1 the repo, $2... PATH=DIGEST:SIZE
  local repo="$1" f blob size need=0
  shift
  for f in "$@"; do
    blob="$(tlane_blob "$repo" "$f")"; size="${f##*:}"
    if [ ! -f "$blob" ] || [ "$(stat -c %s "$blob" 2>/dev/null || echo 0)" != "$size" ]; then
      need=$(( need + size ))
    fi
  done
  echo $(( (need + 999999999) / 1000000000 ))
}

# ── The fetch ────────────────────────────────────────────────────────────────────────────────
# The pinned files of one repository, at its pinned revision, into the cache (gguf-fetch.py says how): the cache
# first, so a Load on a box that holds them needs no network; resumed; each checked against its digest and its size as
# it comes. A file huggingface_hub fetched before is the same blob here, not one byte downloaded again. The token by
# name only: gguf-fetch.py reads HF_TOKEN from its environment, so it is in no argv.
tlane_fetch(){  # $1 the repo, $2 the revision, $3... PATH=DIGEST:SIZE
  mkdir -p "$HF_CACHE"
  [ -z "${HF_TOKEN:-}" ] || export HF_TOKEN
  HF_HUB_DOWNLOAD_TIMEOUT=30 python3 -I "$HERE/lanes/gguf-fetch.py" "$HF_CACHE" "$@" \
    || die "the files of $1 could not be fetched (the line above says why). Causes: no internet, Hugging Face throttling an unauthenticated download (set HF_TOKEN=<your token>), a pinned revision removed upstream, or a permission error in $HF_CACHE. Re-running resumes."
}

# ── The view ─────────────────────────────────────────────────────────────────────────────────
# What the engine reads is a folder of links made outside the cache, the lane's view: one link per pinned file, to the
# blob it resolves to (readlink -f, the real path, through any link of the cache to another disk), and the files of
# another repository it needs at the names it reads them by (Qwen's tokenizer.json and chat_template.jinja, which
# Qwen4-35B-A3B-FP8 keeps in tokenizer-compat/ and Cyber-Frost-35B-FP8 does not have: TensorFold reads them at the root).
# The recipe's start.sh copies those two files into the checkpoint's snapshot of the shared cache; nothing is ever written
# there from here. The unit mounts the view read-only, and each folder of blobs its links point into read-only at its own
# path, so a link resolves in the container as on the host. Made again at every install and every Load's staging, a new
# folder put in place whole (an engine that runs keeps the folder it mounted); a file not whole in the cache is a refusal,
# never a dangling link.
#
# tlane_view_add <view> <name> <repo> <revision> PATH=DIGEST:SIZE: one link, <name> in the view, to that file's blob.
tlane_view_add(){
  local view="$1" name="$2" src real
  src="$(tlane_path "$3" "$4" "$5")"
  real="$(readlink -f -- "$src" 2>/dev/null || true)"
  [ -n "$real" ] && [ -f "$real" ] && [ "$(stat -c %s -- "$real" 2>/dev/null || echo 0)" = "${5##*:}" ] \
    || die "${5%=*} of $3 @ ${4:0:12} is not whole in the cache ($src): ./switch-model.sh $TARGET fetches it"
  mkdir -p "$view/$(dirname -- "$name")"
  ln -sfn -- "$real" "$view/$name"
}
# tlane_view_put <dir> <new>: the view made in <new> takes the place of <dir>, whole.
tlane_view_put(){
  rm -rf -- "$1.old"
  [ ! -e "$1" ] || mv -T -- "$1" "$1.old"
  mv -T -- "$2" "$1"
  rm -rf -- "$1.old"
}
# The folders of blobs a view's links point into, one per line, each once: what the unit mounts read-only.
tlane_view_blobs(){  # $1... views
  find "$@" -type l -exec readlink -- {} + 2>/dev/null | sed 's|/[^/]*$||' | sort -u
}

# The lane's view, made from what its installer pins: MODEL, MODEL_REV and MODEL_FILES in model/, DRAFT, DRAFT_REV and
# DRAFT_FILES in drafter/, and TOKENIZER_JSON and TOKENIZER_TEMPLATE, files of TOKENIZER at TOKENIZER_REV, at the root of
# model/ under the names TensorFold reads.
tlane_make_view(){
  local view="$CONFIG_DIR/$VLANE-view" new f
  new="$view.new"
  rm -rf -- "$new"
  mkdir -p "$new/model" "$new/drafter"
  for f in "${MODEL_FILES[@]}"; do tlane_view_add "$new/model" "${f%=*}" "$MODEL" "$MODEL_REV" "$f"; done
  tlane_view_add "$new/model" tokenizer.json "$TOKENIZER" "$TOKENIZER_REV" "$TOKENIZER_JSON"
  tlane_view_add "$new/model" chat_template.jinja "$TOKENIZER" "$TOKENIZER_REV" "$TOKENIZER_TEMPLATE"
  for f in "${DRAFT_FILES[@]}"; do tlane_view_add "$new/drafter" "${f%=*}" "$DRAFT" "$DRAFT_REV" "$f"; done
  tlane_view_put "$view" "$new"
}

# The folders of blobs the unit mounts: those the view's links point into, or before its first Load made a view, the
# blobs folder of each repository it reads, where the cache resolves it (readlink -m: the folder may not be there yet).
tlane_blob_dirs(){
  local view="$CONFIG_DIR/$VLANE-view" r
  if [ -d "$view/model" ] && [ -d "$view/drafter" ]; then
    tlane_view_blobs "$view/model" "$view/drafter"
    return 0
  fi
  for r in "$MODEL" "$DRAFT" "$TOKENIZER"; do
    readlink -m -- "$HF_CACHE/hub/models--${r//\//--}/blobs"
  done | sort -u
}

# The unit, rendered for this box: written to $1. Each folder of blobs is mounted read-only at its own path; a path
# with a comma or a space cannot be said in a --mount, and is refused.
tlane_render_unit(){
  local mounts="" d
  while IFS= read -r d; do
    [ -n "$d" ] || continue
    case "$d" in *,*|*" "*) die "the Hugging Face cache's folder $d holds a comma or a space, which docker's --mount cannot name: move the cache (HF_CACHE) to a path without one" ;; esac
    mounts="$mounts --mount type=bind,source=$d,target=$d,readonly"
  done < <(tlane_blob_dirs)
  [ -n "$mounts" ] || die "no folder of the cache to mount for the $VLANE_SHORT lane (repo bug: please open an issue)"
  # the engine's user in its container: the key file's owner, as every docker run of this repo that passes a --user
  # asks it (lanes.sh's ckpt_fetch_user: root inside under rootless Docker, which is this user)
  local run_as
  run_as="$(ckpt_fetch_user)"
  sed -e "s|__USER__|$(id -un)|g" -e "s|__GROUP__|$(id -gn "$(id -un)")|g" -e "s|__HOME__|$HOME|g" \
      -e "s|__CKPT_USER__|$run_as|g" \
      -e "s|__IMAGE__|$TENSORFOLD_IMAGE|g" -e "s|__HF_CACHE__|$HF_CACHE|g" -e "s|__VIEW__|$CONFIG_DIR/$VLANE-view|g" \
      -e "s|__MODEL_DIR__|/model/models--${MODEL//\//--}/snapshots/$MODEL_REV|g" \
      -e "s|__DRAFT_DIR__|/drafter/models--${DRAFT//\//--}/snapshots/$DRAFT_REV|g" \
      -e "s|__BLOB_MOUNTS__|${mounts# }|g" \
      -e "s|__ENGINE_BIND__|$ENGINE_BIND|g" -e "s|__PORT__|$PORT|g" \
      "$HERE/systemd/$UNIT.template" > "$1"
  if grep -q '__[A-Z][A-Z0-9_]*__' "$1"; then die "the unit template still holds an unsubstituted placeholder: $(grep -o '__[A-Z][A-Z0-9_]*__' "$1" | sort -u | tr '\n' ' ')"; fi
}

# The room the files still missing need on the cache's disk, said before a byte is downloaded, and their fetch: the
# checkpoint, the draft and the tokenizer's two files together, so that none finds the disk full after the others came.
tlane_missing_all_gb(){
  local tok=0
  # the tokenizer's files counted once: the checkpoint's own when it carries them (the FP8 lane), as tlane_fetch_all
  # fetches them once (a review of v1.65.0: each count rounds up, so the second asked a GB more)
  [ "$TOKENIZER" = "$MODEL" ] || tok=$(tlane_missing_gb "$TOKENIZER" "$TOKENIZER_JSON" "$TOKENIZER_TEMPLATE")
  echo $(( $(tlane_missing_gb "$MODEL" "${MODEL_FILES[@]}") + $(tlane_missing_gb "$DRAFT" "${DRAFT_FILES[@]}") + tok ))
}
tlane_fetch_all(){
  tlane_fetch "$MODEL" "$MODEL_REV" "${MODEL_FILES[@]}"
  tlane_fetch "$DRAFT" "$DRAFT_REV" "${DRAFT_FILES[@]}"
  [ "$TOKENIZER" = "$MODEL" ] || tlane_fetch "$TOKENIZER" "$TOKENIZER_REV" "$TOKENIZER_JSON" "$TOKENIZER_TEMPLATE"
}

# ── The service: the one part that needs root ────────────────────────────────────────────────
# The start scripts the unit runs before every start: the memory guard every lane runs, and the check of the view the
# engine reads (tensorfold-files.sh). No key middleware: TensorFold asks the key itself.
tlane_service_files(){
  mkdir -p "$CONFIG_DIR"
  cmp -s "$HERE/lanes/engine-preflight.sh" "$CONFIG_DIR/engine-preflight.sh" \
    || install -m 755 "$HERE/lanes/engine-preflight.sh" "$CONFIG_DIR/engine-preflight.sh"
  cmp -s "$HERE/lanes/tensorfold-files.sh" "$CONFIG_DIR/tensorfold-files.sh" \
    || install -m 755 "$HERE/lanes/tensorfold-files.sh" "$CONFIG_DIR/tensorfold-files.sh"
}

# ── --uninstall ──────────────────────────────────────────────────────────────────────────────
# Its container, its image's local tag (lanes.sh: the image then merely dangling, which a prune reclaims, unless the
# other TensorFold lane's tag still names it), its view, and the check of its view unless the other TensorFold lane's
# unit runs it too; the checkpoints stay, said.
tlane_uninstall_runtime(){  # $1... the checkpoints' repos
  local r d other
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  pin_untag "$VLANE"
  rm -rf -- "$CONFIG_DIR/$VLANE-view"
  other="$(grep -lsF 'tensorfold-files.sh' "$LANES_UNIT_DIR"/qwen38-*.service 2>/dev/null | grep -vxF "$INSTALLED" | head -1 || true)"
  if [ -n "$other" ]; then
    echo "tensorfold-files.sh kept: ${other##*/} runs it too"
  else
    rm -f "$CONFIG_DIR/tensorfold-files.sh"
  fi
  for r in "$@"; do
    d="$HF_CACHE/hub/models--${r//\//--}"
    [ -d "$d" ] && echo "checkpoint kept, delete it yourself for the space: rm -rf $d"
  done
  return 0
}
