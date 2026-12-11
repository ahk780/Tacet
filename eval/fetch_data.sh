#!/usr/bin/env bash
# Download the corpora used by Tacet's objective evaluation (eval/*.py).
#
# Nothing here is redistributed with Tacet: the files are fetched from their original
# hosts into eval/data/ (git-ignored) and are only used to measure quality locally.
#
#   LibriSpeech dev-clean   CC BY 4.0      16 kHz read speech with transcripts (WER, voices)
#   EARS p001-p004          CC BY-NC 4.0   48 kHz anechoic speech (full-band tests)
#   ESC-50                  CC BY-NC 3.0   2000 everyday noises (dogs, keyboards, vacuum, ...)
#   DEMAND (office, cafe)   CC BY-SA 3.0   48 kHz ambient noise beds
#   DNSMOS P.835 / P.808    MIT (code), models published by Microsoft for evaluation
#
# Usage: eval/fetch_data.sh [all|small]     (small = DNSMOS + LibriSpeech only)
set -u
mode="${1:-all}"
here="$(cd "$(dirname "$0")" && pwd)"
data="$here/data"
mkdir -p "$data/dl" "$data/dnsmos"

fetch() { # url dest
  local url="$1" dest="$2"
  if [ -s "$dest.ok" ]; then echo "have $(basename "$dest")"; return 0; fi
  echo "get  $(basename "$dest")"
  if curl -L --fail --retry 5 --retry-delay 5 -C - -s -S -o "$dest" "$url"; then
    echo ok > "$dest.ok"
  else
    echo "FAILED $url" >&2
    return 1
  fi
}

fetch https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx "$data/dnsmos/sig_bak_ovr.onnx"
fetch https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/pDNSMOS/sig_bak_ovr.onnx "$data/dnsmos/p_sig_bak_ovr.onnx"
fetch https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/model_v8.onnx "$data/dnsmos/model_v8.onnx"

fetch https://www.openslr.org/resources/12/dev-clean.tar.gz "$data/dl/librispeech-dev-clean.tar.gz"
if [ ! -d "$data/LibriSpeech/dev-clean" ] && [ -s "$data/dl/librispeech-dev-clean.tar.gz.ok" ]; then
  echo "unpack LibriSpeech"; tar -xzf "$data/dl/librispeech-dev-clean.tar.gz" -C "$data"
fi

if [ "$mode" = "all" ]; then
  for p in p001 p002 p003 p004; do
    fetch "https://github.com/facebookresearch/ears_dataset/releases/download/dataset/$p.zip" "$data/dl/ears-$p.zip"
    if [ ! -d "$data/ears/$p" ] && [ -s "$data/dl/ears-$p.zip.ok" ]; then
      echo "unpack EARS $p"; mkdir -p "$data/ears"; (cd "$data/ears" && unzip -q -o "$data/dl/ears-$p.zip")
    fi
  done

  fetch https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip "$data/dl/esc50.zip"
  if [ ! -d "$data/ESC-50-master" ] && [ -s "$data/dl/esc50.zip.ok" ]; then
    echo "unpack ESC-50"; (cd "$data" && unzip -q -o "$data/dl/esc50.zip")
  fi

  for env in OOFFICE SCAFE; do
    fetch "https://zenodo.org/records/1227121/files/${env}_48k.zip" "$data/dl/demand-$env.zip"
    if [ ! -d "$data/demand/$env" ] && [ -s "$data/dl/demand-$env.zip.ok" ]; then
      echo "unpack DEMAND $env"; mkdir -p "$data/demand"; (cd "$data/demand" && unzip -q -o "$data/dl/demand-$env.zip")
    fi
  done
fi
echo "DONE"
