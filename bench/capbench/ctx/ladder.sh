#!/usr/bin/env bash
# ladder.sh [N...]: the Qwen 4 context ladder on asus as user processes on 192.168.10.113:11540 (the coordinator stopped
# paddock.service and starts it again at the end; this script never touches units). Per size: refuse to start while
# paddock.service is active or the card holds 1 GiB; start the runner (the live service's runner, pack, GGUF) in a 26G
# user scope; record the load lines (KV plan, slot cache, MTP, refusals) and VRAM; on a load run ctxladder.py; stop the
# runner. A refusal with spec default is retried with spec off; a size refused both ways ends the climb.
set -u
C=$HOME/paddock-runs/w/ctx; B=$HOME/paddock-runs/w/wt/ink2/bench/capbench; LOG=$C/ladder.txt
RUNNER=/nix/store/dknq288kcvnqd3xgdrviwqbm101rygz6-paddock-runner-0.1.23/bin/paddock-runner
PACK=/nix/store/0alhi65fws0wnjyfw76mbm534pdc8q3z-paddock-cuda-pack-0.1.23/lib/paddock/pd-cuda-sm86.so
note() { echo "$(date -Is) $*" | tee -a "$LOG"; }
guard() {
  systemctl is-active --quiet paddock.service && { note "ABORT paddock.service is active"; exit 2; }
  local u; u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "$u" -lt 1024 ] || { note "ABORT card holds $u MiB"; exit 2; }
}
serve() {  # serve <config> <dir>: start, wait for ready or refusal; prints the pid (empty when it exited)
  local cfg=$1 d=$2 pid
  systemd-run --user --scope -q -p MemoryMax=26G -p MemorySwapMax=0 env LD_LIBRARY_PATH=/run/opengl-driver/lib RUST_LOG=info \
    "$RUNNER" --config "$cfg" --kernel-pack "$PACK" > "$d/serve.log" 2>&1 &
  sleep 3
  for _ in $(seq 300); do
    grep -qE "admin surface listening|server error|panicked" "$d/serve.log" && break
    pid=$(pgrep -f "[p]addock-runner --config $cfg"); [ -z "$pid" ] && break
    sleep 2
  done
  pgrep -f "[p]addock-runner --config $cfg" | head -1
}
stop() { local cfg=$1 p; p=$(pgrep -f "[p]addock-runner --config $cfg" | head -1); [ -n "$p" ] || return 0
  kill "$p"; for _ in $(seq 30); do kill -0 "$p" 2>/dev/null || return 0; sleep 2; done; kill -9 "$p"; }
# with arguments: each is a config file (name q4-<N>-<tag>.toml), run in order, no automatic fallback
for cfg in "$@"; do
  guard
  base=$(basename "$cfg" .toml); n=$(echo "$base" | cut -d- -f2)
  d=$C/out-$base; mkdir -p "$d"
  note "start $base"; t0=$(date +%s)
  pid=$(serve "$cfg" "$d")
  { grep -E "KV plan|slot cache on|no room for a slot cache|MTP head|WontFit|cannot serve|server error|VRAM budget|Budget:" "$d/serve.log" | cut -c1-600
    echo "vram_mib $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) load_s $(( $(date +%s) - t0 ))"; } > "$d/load.txt"
  if [ -n "$pid" ] && grep -q "admin surface listening" "$d/serve.log"; then
    note "loaded $base: $(grep -o 'slot cache on [0-9]* layers[^"]*' "$d/serve.log" | head -1) $(tail -1 "$d/load.txt")"
    if [ -n "${DECODE_ONLY:-}" ]; then
      python3 -I "$B/decodefull.py" --base http://192.168.10.113:11540 --tokens "$(( n - 200 ))" --out "$d/decodefull.jsonl" > "$d/decodefull.out" 2>&1
    else
      python3 -I "$B/ctxladder.py" --base http://192.168.10.113:11540 --size "$n" --out "$d" > "$d/ladder.out" 2>&1
    fi
    note "ladder $base rc=$? wall_s=$(( $(date +%s) - t0 ))"
    grep -E "VmHWM|VmRSS" "/proc/$pid/status" > "$d/mem.txt" 2>/dev/null
  else
    note "refused $base: $(grep -E 'WontFit|cannot serve|server error|panicked' "$d/serve.log" | head -1 | grep -o 'qwen4exp cannot serve.*VRAM on this card' | cut -c1-260)"
  fi
  stop "$cfg"; sleep 5
done
note "ladder done; card $(nvidia-smi --query-gpu=memory.used --format=csv,noheader); paddock.service left to the coordinator"
