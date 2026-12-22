#!/usr/bin/env bash
# Read the loaded OCR command. An older install may lack the reciprocal guard
# even after the Nano files have been updated. Never stop another job here.
set -euo pipefail

refuse(){
  echo "preflight: qwen38-mistral-5-nano.service $*" >&2
  exit 78
}

ocr="$(systemctl show -p LoadState -p ActiveState -p ExecStart --no-pager qwen38-ocr.service 2>/dev/null)" \
  || refuse "lacks room: could not check qwen38-ocr.service"
load="" state="" command=""
while IFS='=' read -r field value; do
  case "$field" in
    LoadState) load=$value ;;
    ActiveState) state=$value ;;
    ExecStart) command=$value ;;
  esac
done <<< "$ocr"
case "$state" in
  inactive|failed) ;;
  *) refuse "lacks room: stop qwen38-ocr.service before loading Nano" ;;
esac
case "$load" in
  not-found|masked) ;;
  loaded)
    [[ $command == *qwen38-mistral-5-nano* ]] \
      || refuse "lacks its files: update the OCR guard with ./lanes/install-ocr.sh --units-only before loading Nano"
    ;;
  *) refuse "lacks its files: could not verify qwen38-ocr.service" ;;
esac

if [ "${1:-}" = --ocr-only ]; then exit 0; fi
# The local tag is a shortened recipe identifier. Verify its full label
# before warmup. The unit must never pull this tag from a public registry.
[[ $# == 2 && $2 =~ ^[0-9a-f]{64}$ && $1 == "qwen38-mistral-5-nano:${2:0:24}" ]] \
  || refuse "lacks its files: invalid Nano image reference"
label="$(docker image inspect --format '{{index .Config.Labels "io.alzeo.nano.build"}}' "$1" 2>/dev/null)" || label=""
[[ $label == "$2" ]] \
  || refuse "lacks its files: local Nano image missing or different. Run ./lanes/prepare-lane.sh mistral-5-nano"
