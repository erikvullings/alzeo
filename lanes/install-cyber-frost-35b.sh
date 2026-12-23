#!/usr/bin/env bash
# Install the Cyber-Frost 35B FP8 lane: Blackfrost AI's Cyber-Frost-35B-FP8, a modification of Qwen's Qwen4-35B-A3B (a
# mixture of experts, 35B with 3B active per token; text and images in, text out), with Blackfrost AI's own DFlash2 draft
# for it, served by TensorFold as MiaAI-Lab's recipe builds and sets it, all but two settings (its unit says why;
# github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark, its CYBER=1 variant), on the text lanes' port behind the proxy and its key. Idempotent, and safe to run alone.
#
#   ./lanes/install-cyber-frost-35b.sh                 first install, or update in place
#   ./lanes/install-cyber-frost-35b.sh --no-smoke      skip the proof at the end
#   ./lanes/install-cyber-frost-35b.sh --uninstall     remove the unit (the checkpoint and the image kept, said)
#   ./lanes/install-cyber-frost-35b.sh --units-only    the unit alone: no image, no checkpoint (install.sh, on demand)
#   ./lanes/install-cyber-frost-35b.sh --prepare       its image, pulled with no sudo: the cockpit's first Load
#                                                runs it (./lanes/prepare-lane.sh cyber-frost-35b)
#   ./lanes/install-cyber-frost-35b.sh --fetch         its checkpoint, its draft and Qwen's tokenizer, into the cache,
#                                                with no sudo: switch-model.sh cyber-frost-35b runs it before --stage
#   ./lanes/install-cyber-frost-35b.sh --stage FILE    the unit for the files in the cache, written to FILE with no
#                                                sudo, its view made first: switch-model.sh cyber-frost-35b installs FILE
#
# A VARIANT, NEVER THE DEFAULT. Its card says Blackfrost AI changed the model's weights to reduce its refusals, for
# authorized cybersecurity research, defensive engineering, vulnerability analysis and red and purple team work: it
# refused 24.6 % of the card's 443 prompts that stock Qwen4-35B-A3B refused 79.5 % of, and 28 to 38 % of AdvBench and
# StrongREJECT, its release red-line holdout was waived by its operator, and it is to be deployed with application-level
# policy controls where strict organizational guardrails are required. No box serves it unless asked: it is named last,
# and no install, update or recommendation makes it a box's lane.
#
# install.sh puts this lane's unit in on every plain install, like the other lanes, and its first Load from the cockpit
# pulls its image and fetches its files; ./install.sh --no-cyber-frost-35b leaves it out of the run that passes it. It
# takes 62 GB of files (the checkpoint, 61.0 GB, its draft, 0.8 GB, and Qwen's tokenizer of Qwen4-35B-A3B-FP8, 13 MB, which
# it does not carry) and the TensorFold image: when the disk does not have the room, this refuses before downloading
# anything.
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
UNIT=qwen38-cyber-frost-35b.service
# where systemd reads the units, the one variable lanes.sh and tensorfold-lane.sh read the other units by
INSTALLED="${LANES_UNIT_DIR:-/etc/systemd/system}/$UNIT"
CONTAINER=qwen38-cyber-frost-35b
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
[ "$ACTION" = uninstall ] || [ "$(box_mem_class)" != 64 ] || lane_fits cyber-frost-35b || die "The Cyber-Frost 35B FP8 lane needs a 128 GB DGX Spark, and this box is a 64 GB one."
# A terminal opened before the account joined the docker group: the run goes on with it (lanes.sh).
docker_session bash "$HERE/lanes/${BASH_SOURCE[0]##*/}" "$@"
# what the TensorFold lanes' installers share: the image, the fetch of the pinned files, the view, the service and the
# uninstall (and through it vllm-lane.sh's: the engine's port, the preflight and the room, the proof)
# shellcheck source=lanes/tensorfold-lane.sh
. "$HERE/lanes/tensorfold-lane.sh"
VLANE=cyber-frost-35b; VLANE_SHORT="Cyber-Frost 35B FP8"

# The pins, at column 0 like install.sh's. switch-model.sh, check-pins.sh and the cockpit read them here.
# Blackfrost AI's Cyber-Frost-35B-FP8 (Apache-2.0, its card: Qwen4-35B-A3B's licence, inherited), at the revision the
# reference box measured (2026-12-07): Qwen's block-FP8 layout, its MTP head and vision tower in BF16 as Qwen's. Every
# file the engine may read, by its digest and its size as the Hub's API gives them at the revision (2026-12-09): an LFS
# file by its sha256, a small one by its git blob id (PATH=DIGEST:SIZE, gguf-fetch.py's form); its card's assets, its
# recipe and evidence folders, its checksums and the copy of its draft it carries in dflash2/ are left out (the draft
# comes from its own repository, below, the same weights).
CYBER_FROST_35B_REPO="Blackfrost-AI/Cyber-Frost-35B-FP8"
CYBER_FROST_35B_REV="dd99f578ab0e88d2e55eed13ee297dd5662b9953"
CYBER_FROST_35B_FILES=(
  "LICENSE=f938136e3adacfd92be087f6e113b5d6d97f678f:11544"
  "config.json=cabb698b5357938d1b05f2a3831398db6acab9a9:56639"
  "configuration.json=d2e70990713c4a50ee19edb60b99d85c658bea95:29"
  "encoding_qwen4.py=ab094b2bfaa3c499007664ae8722eeaac3740ed6:32745"
  "generation_config.json=8fd7f7dbbded6006f8dd45e83fca0bafe48f4a04:201"
  "model-00001-of-00033.safetensors=e69a686127df14a0e9aff874c6bf4626f21c7f657b67cbe3aa5270caa60f5aad:1920045120"
  "model-00002-of-00033.safetensors=4a4d08a46b61e0ac2295e47b6520c0b8274036e13f473343f048b1a734775d68:1920044983"
  "model-00003-of-00033.safetensors=efbd3bc6d5996fdfa9c8da7e3d823dae16ddd044ca20a8f2555630303c216668:1920044983"
  "model-00004-of-00033.safetensors=69d19208bdf19e0b3020040f250d28e0e4ef3aeab60c0674d976f55b57a066d1:1920044983"
  "model-00005-of-00033.safetensors=0208fdda9b25cfbd1f1082d7bac6ffa02f90107705096664ac77c31615afe88d:1920044983"
  "model-00006-of-00033.safetensors=20169f3d3499d80f8fa43e414c4e6a163f2a7631fc2050530fd55aeed6d56aa8:1920044983"
  "model-00007-of-00033.safetensors=d9becccb7bb06a0e72d5fd8a34de35ea8726a8afb9557787e745a0712a579d7c:1920044983"
  "model-00008-of-00033.safetensors=6695ecd6c6ee4f5cd78679a323c0260dac893b472e85ab74a917fb50fa41d33b:1920044983"
  "model-00009-of-00033.safetensors=87c4c5230e179c84eb639803b7d5f5ef3d1acd7f2d370b7a55942a774e8586e2:1920044991"
  "model-00010-of-00033.safetensors=a839cedc95e92551ca0404d56ee3f1d55aec12980e86d0c0f51ff67a1bad23b7:1920044995"
  "model-00011-of-00033.safetensors=3c5a8eedc62bead97b40748744c37ed4a2979fad969106c1a488590b64b0b338:1841237947"
  "model-00012-of-00033.safetensors=3c58c9c4224b744747458c078eaea7b90770697c20a3ae67b40e920b3cbc84e6:1880015255"
  "model-00013-of-00033.safetensors=8033f9f224c76f5cd2343dcde6f715daf7ef94482e67302100a3bddd68525eea:1611440755"
  "model-00014-of-00033.safetensors=9597c715ba239fb4e6acab5fb3f55c6fed90aae678dd99d413c7c61da45d6d9b:1611440755"
  "model-00015-of-00033.safetensors=b3ecdbd4bf15a994d1fb9cba82f3921a15e1527b8b1d8ef1b244ee51a4ec3d33:1611440755"
  "model-00016-of-00033.safetensors=c5763adf01fb030b7f8961ce905d39e4c45dd6db00c70e4fa697042120ee06d1:1611442291"
  "model-00017-of-00033.safetensors=f7144a394ab7626b432c3d1e8724deb053bfcf4dfceb7da1375ef2c08ad70bbf:1611509495"
  "model-00018-of-00033.safetensors=4bc7e1239aae24f9d8b8af5e873041986eba0adfe7b22d0e5b3f1c6fe154f416:1611443827"
  "model-00019-of-00033.safetensors=dfb5cf2b39c1746fca311292a00bdb509fdf4e236137e7f64e6ce797689dbc25:1628221181"
  "model-00020-of-00033.safetensors=cc5e00e9591d0dbbd83d368356acb2304679a5c0bf184a000efe10eea36ed466:1613606812"
  "model-00021-of-00033.safetensors=58847c26b0d225aee7d4041b2cb57b1b6d4277670da780f89c486272c405c476:1615638302"
  "model-00022-of-00033.safetensors=16e34e7d090ef58ed71faa40c68e0b10700971a3209f3b793f14e9ac0aff8994:1611443827"
  "model-00023-of-00033.safetensors=b81df67ee1a72442993f3303d7f2ab91e87f098df9c637a02ca2267551b2912c:1611460351"
  "model-00024-of-00033.safetensors=167910e3b9337efaecaa551dfc27a513c8e32b09822c9f795b38454f25b909f1:1611443827"
  "model-00025-of-00033.safetensors=852524c5865ae723b7918d8b1299def5efb96967310efb99bbef9c87e14844dc:1612492527"
  "model-00026-of-00033.safetensors=ed6993a6bf69430f06d1f3b61987cb5452e6ac800b8d206361089815a43442a5:1611443827"
  "model-00027-of-00033.safetensors=8561e380c049b2cf31353f735c5c26244b00ac83f3e881365b7c05b30fa5ce90:1682747557"
  "model-00028-of-00033.safetensors=7a54e5e98e7e65d6cec77fa0b907cfa9b4d87fdf2763341b639155ff786ef6c8:1613541122"
  "model-00029-of-00033.safetensors=151df932d3526b072e54d9a4b7c5c749337b49658d0fe13bfa26868c6c5845dd:1611509517"
  "model-00030-of-00033.safetensors=4548fee167dde04bebb08aa665fe36926324ca73ca6fcfe3b86916152f1352d9:1611460352"
  "model-00031-of-00033.safetensors=2c6ab806ad4180bf6bdecb5440cf37d559328a3c731e038c83d7d99a65aa8436:3185790663"
  "model-00032-of-00033.safetensors=6548ed99d9b1262a06a04e8a848a59891f57cf0ff839e7d960c891675a874447:3983571639"
  "model-00033-of-00033.safetensors=6fbf5e77c14d4be59bbab2259a8f35016f2808fc01f718e8715d51c65678c54a:1775812052"
  "model.safetensors.index.json=691661c55933f1f9e253cae426dc8905efbdedd4:6940985"
  "preprocessor_config.json=5193406987c561d139035b002868f738fa857545:476"
  "processing_qwen4.py=19d817396734e30033ec18022359490cedc1b7bb:31336"
  "processor_config.json=dc4d03544015ebe91c93fe9c47d093045e9e6fa5:132"
  "qwen4_detector.py=d8513248d12ac2913c5acd0a9f47e6dd1de9b3fe:7781"
  "tiktoken.model=0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315:4827458"
  "tokenization_qwen4.py=b2dbd06411f0e0de33f78b4f2e3bd649dc60f638:14766"
  "tokenizer_config.json=2b41c8b4e2d42db09607c728785cb5e2bb47b60a:7334"
  "video_preprocessor_config.json=99c30fc9460d75518770fbbb0f3804d77f671896:471"
)
# Blackfrost AI's DFlash2 draft for it (Apache-2.0; RadixArk's DFlash2 trained further on the model's own answers, its
# card says), at the revision the reference box measured, the draft MiaAI-Lab's recipe serves it with.
CYBER_FROST_35B_DRAFT_REPO="Blackfrost-AI/Cyber-Frost-35B-DFlash2"
CYBER_FROST_35B_DRAFT_REV="25e32e51fafed76458fcd12c9581183178f2f0f5"
CYBER_FROST_35B_DRAFT_FILES=(
  "config.json=193a4ece13db15cac19c6fb0385264852cea0db9:2103"
  "model.safetensors=8d34d6f518801346f304962971b9242db37bf8854ad9d3eb19acca74829d8a9b:790326352"
)
# Qwen's tokenizer and chat template for Qwen4, which the checkpoint does not carry (its tokenizer is Qwen's Python code,
# tokenization_qwen4.py, which TensorFold does not run): the two files of Qwen4-35B-A3B-FP8's tokenizer-compat/ folder, at
# the Qwen4 35B-A3B FP8 lane's revision, which the view puts at the names TensorFold reads at the root (the recipe's
# start.sh copies them into the checkpoint's snapshot; nothing is written there from here).
CYBER_FROST_35B_TOKENIZER_REPO="Qwen/Qwen4-35B-A3B-FP8"
CYBER_FROST_35B_TOKENIZER_REV="aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c"
CYBER_FROST_35B_TOKENIZER_JSON="tokenizer-compat/tokenizer.json=acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e:13305274"
CYBER_FROST_35B_TOKENIZER_TEMPLATE="tokenizer-compat/chat_template.jinja=b197b4ac286fe3d94b5958305738eb4467f7fd0c:11897"
# the files at these revisions, 61,786,182,146 bytes, rounded up: the room their fetch asks at most
CYBER_FROST_35B_GB="62"
MODEL="$CYBER_FROST_35B_REPO"; MODEL_REV="$CYBER_FROST_35B_REV"; MODEL_FILES=("${CYBER_FROST_35B_FILES[@]}")
DRAFT="$CYBER_FROST_35B_DRAFT_REPO"; DRAFT_REV="$CYBER_FROST_35B_DRAFT_REV"; DRAFT_FILES=("${CYBER_FROST_35B_DRAFT_FILES[@]}")
TOKENIZER="$CYBER_FROST_35B_TOKENIZER_REPO"; TOKENIZER_REV="$CYBER_FROST_35B_TOKENIZER_REV"
TOKENIZER_JSON="$CYBER_FROST_35B_TOKENIZER_JSON"; TOKENIZER_TEMPLATE="$CYBER_FROST_35B_TOKENIZER_TEMPLATE"
TARGET=cyber-frost-35b
LOCAL_IMAGE="$TENSORFOLD_IMAGE"
# Its pull at its peak: the published image is 1.50 GB unpacked and 0.93 GB to download (2026-12-10), 2.3 GiB together,
# 4 by the rule install-lfm3.sh counts its image by; 8 is kept, a margin the disk check asks for on top.
IMAGE_GB=8

# The text lanes' cache and port: this lane is one of them for the proxy (vllm-lane.sh).
vlane_engine_env "${CYBER_FROST_35B_PORT:-}"

if [ "$ACTION" = uninstall ]; then
  step "Removing the Cyber-Frost 35B FP8 lane"
  vlane_uninstall_unit
  vlane_uninstall_clients
  # The image is pulled, not built: its local tag goes (lanes.sh), and the checkpoints stay, said.
  tlane_uninstall_runtime "$MODEL" "$DRAFT" "$TOKENIZER"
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
  echo "  the cockpit: Load on Cyber-Frost 35B FP8 in the Lanes view"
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

step "1/5 Preflight (Cyber-Frost 35B FP8: $MODEL @ ${MODEL_REV:0:12}, $DRAFT @ ${DRAFT_REV:0:12})"
vlane_preflight lanes/engine-preflight.sh lanes/tensorfold-files.sh lanes/gguf-fetch.py
# what is left to download of the pinned files, not what the repositories' folders hold (tensorfold-lane.sh)
WEIGHTS_GB="$(tlane_missing_all_gb)"
vlane_room "$LOCAL_IMAGE"
if [ "$MODE" = units ]; then
  echo "OK: $(uname -m), key present; the image and the checkpoint come with the lane's first Load"
  install_service
  step "Done: the Cyber-Frost 35B FP8 lane is installed; its first Load prepares it"
  echo "  the cockpit: Load on Cyber-Frost 35B FP8 in the Lanes view pulls its image, fetches its checkpoint and its draft (about"
  echo "               ${CYBER_FROST_35B_GB} GB), then starts it"
  echo "  a terminal : ./lanes/install-cyber-frost-35b.sh --prepare, then ./switch-model.sh $TARGET and the commands it prints"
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
pin_tag cyber-frost-35b "$TENSORFOLD_IMAGE"
unpin_stale cyber-frost-35b "$TENSORFOLD_IMAGE" || true

if [ "$MODE" = prepare ]; then
  step "Done: the Cyber-Frost 35B FP8 lane's image is ready; its Load fetches the checkpoint and starts it"
  exit 0
fi

step "3/5 Checkpoint and draft ($MODEL @ ${MODEL_REV:0:12}, $DRAFT @ ${DRAFT_REV:0:12}, resumable) and the view"
tlane_fetch_all
tlane_make_view

install_service

if [ "$SMOKE" -eq 0 ]; then step "Done (proof skipped)"; exit 0; fi

step "5/5 Proving it serves (a reply and a tool call, then the box goes back to the lane it was serving)"
# Its reasoning off, as Qwen's chat template takes it, so that the reply is the reply.
VLANE_SERVED=cyber-frost-35b-fp8; VLANE_KWARGS='{"enable_thinking":false}'; VLANE_REPLY_TOKENS=256
VLANE_PARSERS="TensorFold's reading of Qwen4's tool calls is"; VLANE_BOOT="about 2 min"; VLANE_WAIT_MIN=20
vlane_prove

step "Done: the Cyber-Frost 35B FP8 lane is installed and proved it serves on $ENGINE_BIND:$PORT"
echo "  switch to it : Load on Cyber-Frost 35B FP8 in the cockpit, or ./switch-model.sh $TARGET"
echo "  clients      : the proxy on :30001 with the box's key, model cyber-frost-35b-fp8 (OpenAI and Anthropic APIs)"
