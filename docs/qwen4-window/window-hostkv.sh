#!/usr/bin/env bash
# window-hostkv.sh RUNNER: the host K/V window (branch qwen4exp/host-kv 1e95bc6). paddock.service must be stopped by the
# coordinator; this script never touches units. A) paged A/B: gpu_qwen4exp_paged_ab without and with
# PADDOCK_KV_TIER_RAM_GB=8, hash lines diffed. B) the hostkv ladder with PADDOCK_PREFIX_STATS=1: 65536 (5 questions
# + repeat), 262144 and 131072 (5 questions, the repeat skipped: it is a cold re-prefill by design). Each step starts
# only inside the 88-minute budget; a step past it is not started.
set -u
RUNNER=$1
C=$HOME/paddock-runs/w/ctx; O=$C/out-hostkv; mkdir -p "$O"; LOG=$O/window.txt
PACK=/nix/store/0alhi65fws0wnjyfw76mbm534pdc8q3z-paddock-cuda-pack-0.1.23/lib/paddock/pd-cuda-sm86.so
GGUF=/var/lib/paddock-models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
TB=$HOME/paddock-runs/w/t2/target/debug/deps/gpu_qwen4exp_paged_ab-6d02aba0c961d83b
T0=$(date +%s); BUDGET=$((88*60))
note() { echo "$(date -Is) $*" | tee -a "$LOG"; }
guard() {
  systemctl is-active --quiet paddock.service && { note "ABORT paddock.service is active"; exit 2; }
  local u; u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "$u" -lt 1024 ] || { note "ABORT card holds $u MiB"; exit 2; }
}
left() { echo $(( BUDGET - ($(date +%s) - T0) )); }
# A) paged A/B
for arm in dev host; do
  guard; [ "$(left)" -gt 600 ] || { note "skip A/B $arm: budget"; break; }
  extra=(); [ $arm = host ] && extra=(PADDOCK_KV_TIER_RAM_GB=8)
  note "A/B $arm start"
  ( cd "$O" && systemd-run --user --scope -q -p MemoryMax=28G -p MemorySwapMax=0 env LD_LIBRARY_PATH=/run/opengl-driver/lib \
      PADDOCK_HEAVY_TESTS=1 QWEN38FN_GGUF="$GGUF" PADDOCK_PACK="$PACK" Q4X_AB_OUT="$O/ab-$arm.txt" "${extra[@]}" \
      timeout 1500 "$TB" --test-threads 1 --nocapture > "$O/ab-$arm.log" 2>&1 )
  note "A/B $arm rc=$? $(grep -E '^test result' "$O/ab-$arm.log")"
done
for f in ab-dev.txt ab-dev.txt.served; do
  g=${f/dev/host}
  [ -f "$O/$f" ] && [ -f "$O/$g" ] && note "A/B diff $f: $(diff "$O/$f" "$O/$g" | grep -c '^<') of $(wc -l < "$O/$f") lines differ; first at line $(diff "$O/$f" "$O/$g" | head -1)"
done
# B) the ladder
for spec in 65536:repeat 262144:norepeat 131072:norepeat; do
  n=${spec%%:*}; mode=${spec#*:}; cfg=$C/q4-$n-hostkv.toml; d=$O/$n; mkdir -p "$d"
  guard; [ "$(left)" -gt 900 ] || { note "skip $n: $(left) s left"; continue; }
  note "start $n ($mode)"; t=$(date +%s)
  systemd-run --user --scope -q -p MemoryMax=27G -p MemorySwapMax=0 env LD_LIBRARY_PATH=/run/opengl-driver/lib RUST_LOG=info \
    PADDOCK_PREFIX_STATS=1 "$RUNNER" --config "$cfg" --kernel-pack "$PACK" > "$d/serve.log" 2>&1 &
  sleep 3
  for _ in $(seq 300); do grep -qE "admin surface listening|server error|panicked" "$d/serve.log" && break
    pgrep -f "[p]addock-runner --config $cfg" > /dev/null || break; sleep 2; done
  { grep -E "KV plan|host RAM|slot cache on|MTP head|WontFit|cannot serve|server error" "$d/serve.log" | cut -c1-600
    echo "vram_mib $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) memavail_mib $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) load_s $(( $(date +%s) - t ))"; } > "$d/load.txt"
  if grep -q "admin surface listening" "$d/serve.log"; then
    note "loaded $n: $(tail -1 "$d/load.txt")"
    python3 -I "$C/bench/ctxladder.py" --base http://192.168.10.113:11540 --size "$n" --fills "" --out "$d" > "$d/ladder.out" 2>&1 &
    lp=$!
    while kill -0 $lp 2>/dev/null; do
      if [ $mode = norepeat ] && grep -q '"full-5"' "$d/ladder.jsonl" 2>/dev/null; then kill $lp; note "$n: repeat skipped"; break; fi
      [ "$(left)" -gt 0 ] || { kill $lp; note "$n: budget out, ladder stopped"; break; }
      sleep 5
    done
    note "ladder $n done wall_s=$(( $(date +%s) - t )) memavail_mib $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)"
    p=$(pgrep -f "[p]addock-runner --config $cfg" | head -1); grep -E "VmHWM|VmRSS" "/proc/$p/status" > "$d/mem.txt" 2>/dev/null
  else
    note "refused $n: $(grep -E 'WontFit|cannot serve|server error|panicked' "$d/serve.log" | head -1 | cut -c1-400)"
  fi
  grep -E "qwen4exp-match|prefix" "$d/serve.log" | cut -c1-400 > "$d/match.txt"
  p=$(pgrep -f "[p]addock-runner --config $cfg" | head -1)
  [ -n "$p" ] && { kill "$p"; for _ in $(seq 30); do kill -0 "$p" 2>/dev/null || break; sleep 2; done; kill -0 "$p" 2>/dev/null && kill -9 "$p"; }
  sleep 5
done
note "window done; card $(nvidia-smi --query-gpu=memory.used --format=csv,noheader); paddock.service left to the coordinator"
