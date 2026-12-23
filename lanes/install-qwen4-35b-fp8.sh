#!/usr/bin/env bash
# Install the Qwen4 35B-A3B FP8 lane: Qwen's official FP8 of Qwen4-35B-A3B (a mixture of experts, 35B with 3B active per
# token; text and images in, text out) with RadixArk's DFlash2 draft for it, served by TensorFold as MiaAI-Lab's recipe
# builds and sets it, all but two settings (its unit says why; github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark), on the
# text lanes' port behind the proxy and its key. Idempotent, and safe to run alone.
#
#   ./lanes/install-qwen4-35b-fp8.sh                 first install, or update in place
#   ./lanes/install-qwen4-35b-fp8.sh --no-smoke      skip the proof at the end
#   ./lanes/install-qwen4-35b-fp8.sh --uninstall     remove the unit (the checkpoint and the image kept, said)
#   ./lanes/install-qwen4-35b-fp8.sh --units-only    the unit alone: no image, no checkpoint (install.sh, on demand)
#   ./lanes/install-qwen4-35b-fp8.sh --prepare       its image, pulled with no sudo: the cockpit's first Load
#                                              runs it (./lanes/prepare-lane.sh qwen4-35b-fp8)
#   ./lanes/install-qwen4-35b-fp8.sh --fetch         its checkpoint and its draft, into the cache, with no sudo:
#                                              switch-model.sh qwen4-35b-fp8 runs it before --stage
#   ./lanes/install-qwen4-35b-fp8.sh --stage FILE    the unit for the files in the cache, written to FILE with no
#                                              sudo, its view made first: switch-model.sh qwen4-35b-fp8 installs FILE
#
# install.sh puts this lane's unit in on every plain install, like the other lanes, and its first Load from the cockpit
# pulls its image and fetches its files; ./install.sh --no-qwen4-35b-fp8 leaves it out of the run that passes it. It takes
# 61 GB of files (the checkpoint, 60.2 GB, Qwen's tokenizer inside it, and the draft, 0.8 GB) and the TensorFold image:
# when the disk does not have the room, this refuses before downloading anything. It is never a box's default lane.
#
# WHY A LANE OF ITS OWN, AND THIS ENGINE. The Qwen4 35B-A3B lane serves the same model on SGLang, in RadixArk's NVFP4. This
# one is Qwen's own FP8 on TensorFold, an engine written in Zig and CUDA with kernels of its own for the GB10, in the build
# and with the settings, all but two, of MiaAI-Lab's recipe for the DGX Spark: on the reference box it decoded faster at one request and
# twice as fast at 16, read an agent's turns back from its prompt cache whole, and left the box some 61 to 69 GiB of
# memory where SGLang's pool takes it (2026-12-07, docs/tensorfold-lanes.md has every number with its conditions). The
# recipe's start.sh is not run: its settings are this unit's (tensorfold-lane.sh says what is done otherwise, and why).
#
# ONE ENGINE AT A TIME. The unit says so with Conflicts=: starting it stops whichever lane serves, and starting
# another lane stops it.
# NO_COLOR set (no-color.org: any value but empty): plain text for a screen reader or a log, no color, no drawn mark,
# and no progress drawn again in place (docker pull --quiet on a terminal, Hugging Face's bars off). The same block in
# every script, which uses some of its colors only:
# shellcheck disable=SC2034
if [ -n "${NO_COLOR:-}" ]; then C_OFF='' C_STEP='' C_FAIL='' C_ERR='' C_DONE='' C_OK='' C_WARN='' C_MARK='' C_ARROW='' C_CHECK='' C_PULL=''
  export HF_HUB_DISABLE_PROGRESS_BARS=1
  if [ -t 1 ]; then C_PULL=1; fi   # docker draws its progress again in place on a terminal only
else C_OFF=$'\033[0m' C_STEP=$'\033[1;36m' C_FAIL=$'\033[0;31m' C_ERR=$'\033[1;31m' C_DONE=$'\033[1;32m' C_OK=$'\033[0;32m' C_WARN=$'\033[1;33m' C_MARK='── ' C_ARROW='▶ ' C_CHECK='✅ ' C_PULL=; fi
set -euo pipefail
# One spelling of the home, without a trailing slash, as install.sh says why: the cockpit's
# exact-argv sudoers is rendered from it and has to match the cockpit's own calls (2026-10-22).
while [ -n "${HOME:-}" ] && [ "$HOME" != / ] && [ "${HOME%/}" != "$HOME" ]; do HOME="${HOME%/}"; done; export HOME
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UNIT=qwen38-qwen4-35b-fp8.service
# where systemd reads the units, the one variable lanes.sh and tensorfold-lane.sh read the other units by
INSTALLED="${LANES_UNIT_DIR:-/etc/systemd/system}/$UNIT"
CONTAINER=qwen38-qwen4-35b-fp8
die(){ printf '\n'"${C_ERR-}"'ERROR:'"${C_OFF-}"' %s\n' "$*" >&2; exit 1; }
step(){ printf '\n'"${C_STEP-}${C_MARK-}"'%s'"${C_OFF-}"'\n' "$*"; }

# Under sudo every path below moves to /root: the cache, the config and the key the unit
# reads. install.sh refuses the same way, for the same reason.
if [ "$(id -u)" = "0" ] && [ "${ALLOW_ROOT:-0}" != "1" ]; then
  die "run this as the user who will use the box, not as root (everything it installs is addressed from \$HOME)."
fi

SMOKE=1; ACTION=install; MODE=full
for a in "$@"; do case "$a" in
  --no-smoke) SMOKE=0 ;;
  --uninstall) ACTION=uninstall ;;
  # The two halves of a lane installed on demand, as for the other lanes: --units-only puts in what needs root (the
  # unit, its start scripts) and nothing heavy, and --prepare pulls the lane's image as the user, with no sudo, when
  # the cockpit first loads the lane. The checkpoint comes with that Load's switch (--fetch), as for any Load.
  --units-only) [ "$MODE" = full ] || die "--units-only and --prepare are the two halves of an install: one at a time"; MODE=units ;;
  --prepare) [ "$MODE" = full ] || die "--units-only and --prepare are the two halves of an install: one at a time"; MODE=prepare ;;
  --fetch) [ "$MODE" = full ] || die "--fetch is a mode of its own"; MODE=fetch ;;
  --stage) [ "$MODE" = full ] || die "--stage is a mode of its own"; MODE=stage ;;
  -h|--help) awk 'NR > 1 && !/^#/ { exit } NR > 1' "$0"; exit 0 ;;
  *) if [ "$MODE" = stage ] && [ -z "${STAGE_OUT:-}" ]; then STAGE_OUT="$a"; else die "unknown option: $a"; fi ;;
esac; done
if [ "$MODE" = stage ] && [ -z "${STAGE_OUT:-}" ]; then die "--stage takes the file to write the unit to"; fi

CONFIG_DIR="$HOME/.config/qwen38"
# the text lane the box comes back to, one record shared with switch-model.sh (lanes.sh)
# shellcheck source=lanes/lanes.sh
. "$HERE/lanes/lanes.sh"
# A 64 GB DGX Spark cannot hold this lane (boxmem.py): its weights take 38.2 GiB once loaded, its 16 windows a pool of
# 49 GiB, and no 64 GB run was made. Refused there before anything is fetched; --uninstall still takes away what was put.
[ "$ACTION" = uninstall ] || [ "$(box_mem_class)" != 64 ] || lane_fits qwen4-35b-fp8 || die "The Qwen4 35B-A3B FP8 lane needs a 128 GB DGX Spark, and this box is a 64 GB one."
# A terminal opened before the account joined the docker group: the run goes on with it (lanes.sh).
docker_session bash "$HERE/lanes/${BASH_SOURCE[0]##*/}" "$@"
# what the TensorFold lanes' installers share: the image, the fetch of the pinned files, the view, the service and the
# uninstall (and through it vllm-lane.sh's: the engine's port, the preflight and the room, the proof)
# shellcheck source=lanes/tensorfold-lane.sh
. "$HERE/lanes/tensorfold-lane.sh"
VLANE=qwen4-35b-fp8; VLANE_SHORT="Qwen4 35B-A3B FP8"

# The pins, at column 0 like install.sh's. switch-model.sh, check-pins.sh and the cockpit read them here.
# Qwen's official FP8 of Qwen4-35B-A3B (Apache-2.0), at the revision Qwen published on 2026-12-07 ("Update MTP weights
# and model card"): its three last shards hold the MTP head, which this lane leaves unused (its draft is RadixArk's
# DFlash2), and the weights the lane serves are those of the revision the reference box measured (7e689cc8, 2026-12-04),
# compared tensor by tensor. Every file the engine may read, by its digest and its size as the Hub's API gives them at the
# revision (2026-12-09): an LFS file by its sha256, a small one by its git blob id (PATH=DIGEST:SIZE, gguf-fetch.py's
# form); its two READMEs and its .gitattributes are left out.
QWEN4_35B_FP8_REPO="Qwen/Qwen4-35B-A3B-FP8"
QWEN4_35B_FP8_REV="aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c"
QWEN4_35B_FP8_FILES=(
  "LICENSE=f938136e3adacfd92be087f6e113b5d6d97f678f:11544"
  "config.json=7ee2e3fb7c53edae755b8602eacdd29c92c2c283:62190"
  "configuration.json=d2e70990713c4a50ee19edb60b99d85c658bea95:29"
  "encoding_qwen4.py=ab094b2bfaa3c499007664ae8722eeaac3740ed6:32745"
  "generation_config.json=8fd7f7dbbded6006f8dd45e83fca0bafe48f4a04:201"
  "model-00001-of-00033.safetensors=590b39795890b183ec2611a98426cb940769ab4ed0ec99d37c1483dc93250554:1920045114"
  "model-00002-of-00033.safetensors=1b259768572b67f4d552398fd02d9392c6b97541473bcac720cdfd80357d8a0d:1920044992"
  "model-00003-of-00033.safetensors=7232efe5ad1b509f5395b4161fb53de238432e35c72b0e97ff441ccac0840053:1920044992"
  "model-00004-of-00033.safetensors=4edb8b804706f1c2c079846688cdeb317cbd71517e5f66626a48f4e31899f3ca:1920044992"
  "model-00005-of-00033.safetensors=2f7cf2fbc45bb3a070e7a1fe06d351485a2ce24078a211986a6af3b68989aa1b:1920044992"
  "model-00006-of-00033.safetensors=65b02d642526b9c88498b226e6fe268ad28013e8885ed325847d1e49e758376d:1920044992"
  "model-00007-of-00033.safetensors=14c77631d60cf2bbcf18de77ed508943194b52a5653a3f1777d02fce7002f95f:1920044992"
  "model-00008-of-00033.safetensors=0c1f67f91b7427f3302d025fb83e82e06664c39dec09d894b2ac0014b78611a3:1920044992"
  "model-00009-of-00033.safetensors=f4e6292823969e6255073f9d4512ee1b9730ccf5514c1bbafc4beab2f39dbba6:1920045000"
  "model-00010-of-00033.safetensors=25bca5d4e2298594af8968bea60b4ca6031c2d7f97aafb47b41636114c349d8d:1920045000"
  "model-00011-of-00033.safetensors=dcf8a4a0de7b8ec037346419730efa457c6c9af816e0e1b7793c3e2f3612e3f8:1841239424"
  "model-00012-of-00033.safetensors=0fe1c383327a46b88fb6d5b575b625a9bf25de4186c2944186655846d6c4eef0:1880020064"
  "model-00013-of-00033.safetensors=1ccd75d58b0acbbcd293bf880ff22cd9410a2af8ae8cd0c3d7e506f57b085d8c:1611445048"
  "model-00014-of-00033.safetensors=7fedd361d91743099116970af1618aed011337eab391bc9ea4910cb3a485fee5:1611445048"
  "model-00015-of-00033.safetensors=1f701e139138ea97f8d78224f15a4238906cc8bdff7a636cf98e41159eabe6cb:1611445048"
  "model-00016-of-00033.safetensors=994f5895c63e83e04094fe0d1de00d1952c5d9fcf1ed6a0aa8e2456e54868027:1611446584"
  "model-00017-of-00033.safetensors=e18e5f4039ec4a64fa876679544cddde10a9391a229a42c3f49b73f7e825d5cf:1611513792"
  "model-00018-of-00033.safetensors=c8064280afc7f6f5db62a0b440fab295143bbb733206c70c0fdcc9ba03f34d25:1611448120"
  "model-00019-of-00033.safetensors=2638b74dec33c509cc40747582221690321afc7a137ad73e23e6b603033745da:1628225560"
  "model-00020-of-00033.safetensors=a7a852d73d7f667ec5dc8134e905aefc481bcaf37c59be99cc637cd76f5a1274:1613611120"
  "model-00021-of-00033.safetensors=b274bbd769a5336ae1d0349429d559f5d3856359be3bded0ae24b6801f055fb2:1615642608"
  "model-00022-of-00033.safetensors=4688193b50b7c161d9eec8c54517f7daa780efce5e55b6d91b2943bc430de7f4:1611448120"
  "model-00023-of-00033.safetensors=c0b41f8fdcea2908d02fb919d16251b13c7a8cb8e9ed0b474a5ec5dcf855f596:1611464648"
  "model-00024-of-00033.safetensors=0f751896eeb14d9a1d2b1d5e06d5bcff6286ac2dd9c42c6f19a53184c0d1b1ab:1611448120"
  "model-00025-of-00033.safetensors=1fcc83952a05816836530bce4eb7157a4205b88bb6f98a115b2b92c5ace8c9b9:1612496832"
  "model-00026-of-00033.safetensors=eea002917b42fc5943672758014f188b0367834ae89e05c25703580045292891:1611448120"
  "model-00027-of-00033.safetensors=99c8abd88da7007b948b3f247c7376b1fb57caf6cb2c6a47ccb68589f5820180:1682752024"
  "model-00028-of-00033.safetensors=90df3470c7652c5e9afd5a9b31df9dc249fd0d5e08314d50fde5f8bda69f81f5:1613545432"
  "model-00029-of-00033.safetensors=fb4b395a1b844972323c5d23963643b5a014373f0ed5ebe0f958e6bfdd0900f5:1611513808"
  "model-00030-of-00033.safetensors=056888b2ef57e7e69a7ca0af343189f766272c7984835fb486ba40edae4ffe92:1611464648"
  "model-00031-of-00033.safetensors=24af2a2940a18bda08409d2be50d53778b8ddacc9d11d403b0a95441a05e6f8d:2380878184"
  "model-00032-of-00033.safetensors=3673dc5c3af753b83c52a1e654b7c5fd2337f9d8d43b5d90b406050f73293c6e:3983573400"
  "model-00033-of-00033.safetensors=59865f32c67e822cb00fec3e8ba42fc2c5e151618d2d912c725619882c13ff58:1775814456"
  "model.safetensors.index.json=4e1fa250a8d8620c7883d28f880c31abb3eec2e6:7340981"
  "preprocessor_config.json=5193406987c561d139035b002868f738fa857545:476"
  "processing_qwen4.py=19d817396734e30033ec18022359490cedc1b7bb:31336"
  "processor_config.json=dc4d03544015ebe91c93fe9c47d093045e9e6fa5:132"
  "qwen4_detector.py=d8513248d12ac2913c5acd0a9f47e6dd1de9b3fe:7781"
  "tiktoken.model=8dde380a6405e935f5de16a99eb61c824f3f814dd1ed298784c72babb7a03cdd:4579414"
  "tokenization_qwen4.py=b2dbd06411f0e0de33f78b4f2e3bd649dc60f638:14766"
  "tokenizer-compat/chat_template.jinja=b197b4ac286fe3d94b5958305738eb4467f7fd0c:11897"
  "tokenizer-compat/merges.txt=082fa0b34cdf962184f3a67d538477c5dc2ee7d8:3600846"
  "tokenizer-compat/tokenizer.json=acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e:13305274"
  "tokenizer-compat/tokenizer_config.json=3d4cff7c4b6ccdd4b1eecebdd23568b6508997ca:8645"
  "tokenizer-compat/vocab.json=c36b3f76fb349636411f482a284d25df1bf7fdd1:6970804"
  "tokenizer_config.json=2b41c8b4e2d42db09607c728785cb5e2bb47b60a:7334"
  "video_preprocessor_config.json=99c30fc9460d75518770fbbb0f3804d77f671896:471"
)
# RadixArk's DFlash2 draft for it (395M parameters in BF16; no licence stated on its card), the draft MiaAI-Lab's recipe
# serves it with and the Qwen4 35B-A3B lane's own, at the same revision.
QWEN4_35B_FP8_DRAFT_REPO="RadixArk/Qwen4-35B-A3B-Dflash2"
QWEN4_35B_FP8_DRAFT_REV="cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
QWEN4_35B_FP8_DRAFT_FILES=(
  "config.json=b2daeb1fd1a7ba4cd3949be7a999338747fe97ee:2072"
  "model.safetensors=50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d:790326352"
)
# the files at these revisions, 60,992,095,556 bytes, rounded up: the room their fetch asks at most
QWEN4_35B_FP8_GB="61"
MODEL="$QWEN4_35B_FP8_REPO"; MODEL_REV="$QWEN4_35B_FP8_REV"; MODEL_FILES=("${QWEN4_35B_FP8_FILES[@]}")
DRAFT="$QWEN4_35B_FP8_DRAFT_REPO"; DRAFT_REV="$QWEN4_35B_FP8_DRAFT_REV"; DRAFT_FILES=("${QWEN4_35B_FP8_DRAFT_FILES[@]}")
# Qwen's tokenizer and chat template, which the checkpoint keeps in its tokenizer-compat/ folder (its own tokenizer is
# Python code, tokenization_qwen4.py, which TensorFold does not run): the view puts them at the names TensorFold reads at
# the root, tokenizer.json and chat_template.jinja (the recipe's start.sh copies them there).
TOKENIZER="$MODEL"; TOKENIZER_REV="$MODEL_REV"
TOKENIZER_JSON="$(printf '%s\n' "${MODEL_FILES[@]}" | grep '^tokenizer-compat/tokenizer\.json=')"
TOKENIZER_TEMPLATE="$(printf '%s\n' "${MODEL_FILES[@]}" | grep '^tokenizer-compat/chat_template\.jinja=')"
TARGET=qwen4-35b-fp8
LOCAL_IMAGE="$TENSORFOLD_IMAGE"
# Its pull at its peak: the published image is 1.50 GB unpacked and 0.93 GB to download (2026-12-10), 2.3 GiB together,
# 4 by the rule install-lfm3.sh counts its image by; 8 is kept, a margin the disk check asks for on top.
IMAGE_GB=8

# The text lanes' cache and port: this lane is one of them for the proxy (vllm-lane.sh).
vlane_engine_env "${QWEN4_35B_FP8_PORT:-}"

if [ "$ACTION" = uninstall ]; then
  step "Removing the Qwen4 35B-A3B FP8 lane"
  vlane_uninstall_unit
  vlane_uninstall_clients
  # The image is pulled, not built: its local tag goes (lanes.sh), and the checkpoints stay, said.
  tlane_uninstall_runtime "$MODEL" "$DRAFT"
  exit 0
fi

# Step 4, the one part that needs root: the unit and its start scripts. A function, since a lane installed on demand
# (--units-only) takes it straight after the preflight.
install_service(){
  step "4/5 Service"
  tlane_service_files
  RENDER="$(mktemp)"; trap 'rm -f "$RENDER"' EXIT
  tlane_render_unit "$RENDER"
  # with what the engine reads at its start besides the unit, its view: a lane started before it changed serves the
  # files it loaded (vllm-lane.sh)
  vlane_put_unit "$RENDER" "$CONFIG_DIR/$VLANE-view/model" "$CONFIG_DIR/$VLANE-view/drafter"
  # Installed, not switched to: the lane this box serves stays the lane it serves.
  echo "installed as a lane of its own. Switch to it like any lane:"
  echo "  the cockpit: Load on Qwen4 35B-A3B FP8 in the Lanes view"
  echo "  a terminal : ./switch-model.sh $TARGET, then the commands it prints"
}

# --fetch: the files, for switch-model.sh, with no sudo, the room checked first.
if [ "$MODE" = fetch ]; then
  need_gb="$(tlane_missing_all_gb)"
  if [ "$need_gb" -gt 0 ]; then
    need_gib=$(( (need_gb * 1000000000 + 1073741823) / 1073741824 )); free_gib="$(free_gb_at "$HF_CACHE")"
    [ "${free_gib:-0}" -ge "$need_gib" ] \
      || die "${free_gib:-?} GiB free under HF_CACHE=$HF_CACHE, the checkpoint and its draft need about $need_gib GiB more. Free some space first: nothing was downloaded."
  fi
  tlane_fetch_all
  exit 0
fi

# --stage: the unit for the files in the cache, for switch-model.sh, with no sudo: its view first, as the unit names it.
# This lane's own files only, as the other lanes' switches touch nothing but their unit: the start scripts every lane
# runs are ./install.sh's to put in, but for the check of this lane's view when it is missing.
if [ "$MODE" = stage ]; then
  tlane_make_view
  [ -f "$CONFIG_DIR/tensorfold-files.sh" ] || install -m 755 "$HERE/lanes/tensorfold-files.sh" "$CONFIG_DIR/tensorfold-files.sh"
  tlane_render_unit "$STAGE_OUT"
  exit 0
fi

step "1/5 Preflight (Qwen4 35B-A3B FP8: $MODEL @ ${MODEL_REV:0:12}, $DRAFT @ ${DRAFT_REV:0:12})"
vlane_preflight lanes/engine-preflight.sh lanes/tensorfold-files.sh lanes/gguf-fetch.py
# what is left to download of the pinned files, not what the repositories' folders hold (tensorfold-lane.sh)
WEIGHTS_GB="$(tlane_missing_all_gb)"
vlane_room "$LOCAL_IMAGE"
if [ "$MODE" = units ]; then
  echo "OK: $(uname -m), key present; the image and the checkpoint come with the lane's first Load"
  install_service
  step "Done: the Qwen4 35B-A3B FP8 lane is installed; its first Load prepares it"
  echo "  the cockpit: Load on Qwen4 35B-A3B FP8 in the Lanes view pulls its image, fetches its checkpoint and its draft (about"
  echo "               ${QWEN4_35B_FP8_GB} GB), then starts it"
  echo "  a terminal : ./lanes/install-qwen4-35b-fp8.sh --prepare, then ./switch-model.sh $TARGET and the commands it prints"
  exit 0
fi

step "2/5 Image (${TENSORFOLD_IMAGE:0:40}...)"
# none before this release pins its digest: said, and nothing pulled (tensorfold-lane.sh)
tlane_image_or_die
if docker image inspect "$TENSORFOLD_IMAGE" >/dev/null 2>&1; then
  echo "already here"
else
  docker pull ${C_PULL:+--quiet} "$TENSORFOLD_IMAGE" \
    || die "docker pull of $TENSORFOLD_IMAGE failed. Causes: no internet, a GitHub Container Registry rate limit (retry in a few minutes), or the digest removed upstream."
fi
# its local tag, so that a docker image prune leaves it alone, and the tags of the images it was pinned to before
# go (lanes.sh)
pin_tag qwen4-35b-fp8 "$TENSORFOLD_IMAGE"
unpin_stale qwen4-35b-fp8 "$TENSORFOLD_IMAGE" || true

if [ "$MODE" = prepare ]; then
  step "Done: the Qwen4 35B-A3B FP8 lane's image is ready; its Load fetches the checkpoint and starts it"
  exit 0
fi

step "3/5 Checkpoint and draft ($MODEL @ ${MODEL_REV:0:12}, $DRAFT @ ${DRAFT_REV:0:12}, resumable) and the view"
tlane_fetch_all
tlane_make_view

install_service

if [ "$SMOKE" -eq 0 ]; then step "Done (proof skipped)"; exit 0; fi

step "5/5 Proving it serves (a reply and a tool call, then the box goes back to the lane it was serving)"
# Its reasoning off, as Qwen's chat template takes it, so that the reply is the reply.
VLANE_SERVED=qwen4-35b-a3b-fp8; VLANE_KWARGS='{"enable_thinking":false}'; VLANE_REPLY_TOKENS=256
VLANE_PARSERS="TensorFold's reading of Qwen4's tool calls is"; VLANE_BOOT="about 2 min"; VLANE_WAIT_MIN=20
vlane_prove

step "Done: the Qwen4 35B-A3B FP8 lane is installed and proved it serves on $ENGINE_BIND:$PORT"
echo "  switch to it : Load on Qwen4 35B-A3B FP8 in the cockpit, or ./switch-model.sh $TARGET"
echo "  clients      : the proxy on :30001 with the box's key, model qwen4-35b-a3b-fp8 (OpenAI and Anthropic APIs)"
