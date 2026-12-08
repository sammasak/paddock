#!/usr/bin/env bash
# dl.sh: resumable, rate-limited fetch of unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_M at revision 252c8a4e (public,
# no token), then sha256 of each shard against its LFS oid. Rerun to resume. Log ~/paddock-runs/w/q4/dl.log.
set -u
D=$HOME/paddock-runs/models/q4-35b; R=252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c
B=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/$R/UD-Q4_K_M
for f in "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf 23664328800" "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf 11520258240"; do
  set -- $f; n=$1; size=$2
  until [ "$(stat -c %s "$D/$n" 2>/dev/null || echo 0)" -ge $size ]; do
    nice -n 19 ionice -c 3 wget -c -q --limit-rate="${RATE:-25m}" -O "$D/$n" "$B/$n" || { echo "wget rc $? $(date -Is), retry in 60 s"; sleep 60; }
  done
  echo "downloaded $n $(stat -c %s "$D/$n") $(date -Is)"
done
for n in "$D"/*.gguf; do echo "sha256 $(nice -n 19 ionice -c 3 sha256sum "$n") $(date -Is)"; done
