#!/usr/bin/env bash
# lladder.sh SPEC...: the llama.cpp CPU-experts arm (llama.cpp master 3118aeab, CUDA sm_86) on 192.168.10.113:11540
# as user processes; paddock.service must be stopped (the coordinator starts it at the end). SPEC is N or N:nkvo
# (KV cache in host RAM). Per size: start llama-server (experts of all 41 layers on the CPU, q8_0 KV, flash attention),
# record load time and VRAM, run ctxladder.py and decodefull.py, stop the server. A load failure is recorded and the
# climb continues with the next spec.
set -u
A=$HOME/paddock-runs/w/llama/arm; B=$HOME/paddock-runs/w/wt/ink2/bench/capbench; LOG=$A/lladder.txt
L=/nix/store/0kdirhdc4x2xvc1lsyw5yc9kqzbn9nda-llama-cpp-cuda-0.0.0/bin/llama-server
M=/var/lib/paddock-models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
note() { echo "$(date -Is) $*" | tee -a "$LOG"; }
stop_server() { local p; p=$(pgrep -f "[l]lama-server -m $M" | head -1); [ -n "$p" ] || return 0
  kill "$p"; for _ in $(seq 30); do kill -0 "$p" 2>/dev/null || return 0; sleep 2; done; kill -9 "$p"; }
for spec in "$@"; do
  systemctl is-active --quiet paddock.service && { note "ABORT paddock.service is active"; exit 2; }
  n=${spec%%:*}; extra=(); tag=$n
  [ "$spec" != "$n" ] && { extra=(--no-kv-offload); tag=$n-nkvo; }
  d=$A/out-$tag; mkdir -p "$d"; note "start $tag"; t0=$(date +%s)
  systemd-run --user --scope -q -p MemoryMax=28G -p MemorySwapMax=0 env LD_LIBRARY_PATH=/run/opengl-driver/lib \
    "$L" -m "$M" -ngl 99 --n-cpu-moe 41 -fa on -ctk q8_0 -ctv q8_0 -c "$n" -np 1 -t 10 --jinja --metrics "${extra[@]}" \
    --host 192.168.10.113 --port 11540 > "$d/serve.log" 2>&1 &
  sleep 3; c=000
  for _ in $(seq 300); do
    c=$(curl -s -m3 -o /dev/null -w "%{http_code}" http://192.168.10.113:11540/health)
    [ "$c" = 200 ] && break
    pgrep -f "[l]lama-server -m $M" > /dev/null || break
    sleep 3
  done
  echo "health $c load_s $(( $(date +%s) - t0 )) vram_mib $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) memavail_mib $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" > "$d/load.txt"
  if [ "$c" != 200 ]; then
    note "failed $tag: $(grep -iE 'error|failed|out of memory' "$d/serve.log" | head -2 | tr '\n' ' ' | cut -c1-300)"
    stop_server; sleep 5; continue
  fi
  note "loaded $tag: $(cat "$d/load.txt")"
  python3 -I "$B/ctxladder.py" --base http://192.168.10.113:11540 --size "$n" --out "$d" > "$d/ladder.out" 2>&1
  python3 -I "$B/decodefull.py" --base http://192.168.10.113:11540 --tokens "$(( n - 200 ))" --out "$d/decodefull.jsonl" > "$d/decodefull.out" 2>&1
  p=$(pgrep -f "[l]lama-server -m $M" | head -1); grep -E "VmHWM|VmRSS" "/proc/$p/status" > "$d/mem.txt" 2>/dev/null
  note "done $tag wall_s=$(( $(date +%s) - t0 )) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  stop_server; sleep 5
done
note "lladder done; card $(nvidia-smi --query-gpu=memory.used --format=csv,noheader); paddock.service left to the coordinator"
