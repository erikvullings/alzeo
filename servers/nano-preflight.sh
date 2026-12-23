#!/usr/bin/env bash
# Read each loaded command. Older units may lack the reciprocal guard
# even after the Nano files have been updated. Never stop another job here.
set -euo pipefail

refuse(){
  echo "preflight: qwen38-mistral-5-nano.service $*" >&2
  exit 78
}

# Resolve links on the host. A repo-only bind breaks shared or absolute
# blob links. Both the offline check and the engine see just the eight files.
if [ "${1:-}" = --mounts ]; then
  cache=$2 rev=$3 target=$4
  repo=models--mistralai--NemoChonk-Nano-95B-A7B-Preview
  [[ $rev =~ ^[0-9a-f]{40}$ && ( $target == /checkpoint || $target == "/hf/hub/$repo" ) ]] \
    || refuse "lacks its files: invalid snapshot request"
  hub="$(realpath -e -- "$cache/hub")" || refuse "lacks its model: the Hugging Face cache is unavailable"
  snap="$hub/$repo/snapshots/$rev"
  args=()
  sizes=(3010 19998636842 19978548978 19998712196 3314684526 5169469 3908 33528416)
  for name in LICENSE.md consolidated-{00001..00004}-of-00004.safetensors consolidated.safetensors.index.json params.json tekken.json; do
    file="$(realpath -e -- "$snap/$name" 2>/dev/null)" || refuse "lacks its model: prepare $name with ./lanes/prepare-lane.sh mistral-5-nano"
    [[ -f $file && -r $file && -s $file && $file =~ ^/[a-zA-Z0-9_./+-]+$ ]] \
      || refuse "lacks its model: invalid $name in the cache"
    if [[ $rev == 8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07 &&
          $(stat -Lc %s -- "$file") != "${sizes[${#args[@]}]}" ]]; then
      refuse "lacks its model: unexpected size for $name. Check the cache or prepare Nano in a fresh cache"
    fi
    case "$file" in
      "$snap/$name"|"$hub/$repo/blobs/"*|"$hub/blobs/"*) ;;
      *) refuse "lacks its model: $name links outside its cache" ;;
    esac
    args+=("--mount=type=bind,source=$file,target=$target/snapshots/$rev/$name,readonly")
  done
  printf '%s\n' "${args[*]}"
  exit 0
fi

for side in ocr clipstral; do
  unit="qwen38-$side.service"
  properties="$(systemctl show -p LoadState -p ActiveState -p ExecStart --no-pager "$unit" 2>/dev/null)" \
    || refuse "lacks room: could not check $unit"
  load="" state="" command=""
  while IFS='=' read -r field value; do
    case "$field" in
      LoadState) load=$value ;;
      ActiveState) state=$value ;;
      ExecStart) command=$value ;;
    esac
  done <<< "$properties"
  case "$state" in
    inactive|failed) ;;
    *) refuse "lacks room: stop $unit before loading Nano" ;;
  esac
  case "$load" in
    not-found|masked) ;;
    loaded)
      [[ $command == *qwen38-mistral-5-nano* ]] \
        || refuse "lacks its files: update the $unit guard with ./lanes/install-$side.sh --units-only before loading Nano"
      ;;
    *) refuse "lacks its files: could not verify $unit" ;;
  esac
done

if [ "${1:-}" = --check-side-services ]; then exit 0; fi
# The local tag is a shortened recipe identifier. Verify its full label
# before warmup. The unit must never pull this tag from a public registry.
[[ $# == 2 && $2 =~ ^[0-9a-f]{64}$ && $1 == "qwen38-mistral-5-nano:${2:0:24}" ]] \
  || refuse "lacks its files: invalid Nano image reference"
label="$(docker image inspect --format '{{index .Config.Labels "io.alzeo.nano.build"}}' "$1" 2>/dev/null)" || label=""
[[ $label == "$2" ]] \
  || refuse "lacks its files: local Nano image missing or different. Run ./lanes/prepare-lane.sh mistral-5-nano"
