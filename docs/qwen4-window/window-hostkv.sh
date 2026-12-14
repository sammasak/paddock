#!/usr/bin/env bash
# window-hostkv.sh RUNNER TESTBIN: the host K/V window (branch qwen4exp/host-kv). paddock.service must be stopped by the
# coordinator; this script never touches units. RUNNER: a paddock-runner built from the branch head. TESTBIN: the
# gpu_qwen4exp_paged_ab test binary built from the same head (cargo test --no-run prints its path).
# A) paged A/B (each arm at most 900 s, started only with more than that left), served shape (1 slot x 32768, KV8, 3 pinned checkpoints, no expert slot cache): device arm, then host arm
#    with PADDOCK_KV_TIER_RAM_GB=8, strict gates. A verdict is printed only when each arm exited 0, printed
#    "1 passed", wrote its dump and printed the "kv planes:" line of its own mode, and both arms planned the same pool;
#    "identical" means the two dumps compare equal byte for byte (cmp).
# B) the hostkv ladder with PADDOCK_PREFIX_STATS=1, configs beside this script: 131072, then 262144 (5 questions, the
#    repeat skipped: a cold re-prefill by design; ~26 min cold TTFT at 262144), then 65536 (with the repeat) only if
#    time is left. A step starts only when its minimum budget is left of the 88 minutes, and a size whose runner did
#    not log "kv planes: host" (a config typo, a dropped [kv_offload]) is stopped before its ladder.
set -u
RUNNER=$1
TB=$2
W=$(dirname "$(readlink -f "$0")")
C=$HOME/paddock-runs/w/ctx; O=$C/out-hostkv; mkdir -p "$O"; LOG=$O/window.txt
PACK=/nix/store/0alhi65fws0wnjyfw76mbm534pdc8q3z-paddock-cuda-pack-0.1.23/lib/paddock/pd-cuda-sm86.so
GGUF=/var/lib/paddock-models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
T0=$(date +%s); BUDGET=$((88*60))
note() { echo "$(date -Is) $*" | tee -a "$LOG"; }
guard() {
  systemctl is-active --quiet paddock.service && { note "ABORT paddock.service is active"; exit 2; }
  local u; u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "$u" -lt 1024 ] || { note "ABORT card holds $u MiB"; exit 2; }
}
left() { echo $(( BUDGET - ($(date +%s) - T0) )); }
[ -x "$RUNNER" ] && [ -x "$TB" ] || { note "ABORT runner or test binary missing: $RUNNER $TB"; exit 2; }
# A) paged A/B
ok_arms=0
for arm in device host; do
  guard; [ "$(left)" -gt 900 ] || { note "skip A/B $arm: budget"; break; }
  rm -f "$O/ab-$arm".*
  extra=(); [ $arm = host ] && extra=(PADDOCK_KV_TIER_RAM_GB=8)
  note "A/B $arm start"
  ( cd "$O" && systemd-run --user --scope -q -p MemoryMax=28G -p MemorySwapMax=0 env LD_LIBRARY_PATH=/run/opengl-driver/lib \
      PADDOCK_HEAVY_TESTS=1 PADDOCK_STRICT_GATES=1 PADDOCK_Q38FN_KV8=1 PADDOCK_KV_STATE_CKPTS=3 Q4X_AB_MOE_CACHE_MIB=0 Q4X_AB_VRAM_BUDGET_MIB=7500 \
      QWEN38FN_GGUF="$GGUF" PADDOCK_PACK="$PACK" Q4X_AB_OUT="$O/ab-$arm.txt" "${extra[@]}" \
      timeout 900 "$TB" gguf_served_shape_dump --exact --test-threads 1 --nocapture > "$O/ab-$arm.log" 2>&1 )
  rc=$?
  why=""
  [ $rc -eq 0 ] || why="$why rc=$rc"
  grep -qE '^test result: ok\. 1 passed' "$O/ab-$arm.log" || why="$why no-1-passed"
  grep -q 'SKIP:' "$O/ab-$arm.log" && why="$why skipped"
  [ -s "$O/ab-$arm.txt.served" ] || why="$why no-dump"
  kv=$(grep -oE 'kv planes: (host|device) pool_blocks [0-9]+ ckpt_index [0-9]+' "$O/ab-$arm.log")
  [ "$(printf '%s\n' "$kv" | grep -c "^kv planes: $arm ")" = 1 ] && [ "$(printf '%s\n' "$kv" | wc -l)" = 1 ] \
    || why="$why no-single-$arm-kv-line"
  printf '%s\n' "$kv" | head -1 | cut -d' ' -f4- > "$O/ab-$arm.pool"
  note "A/B $arm rc=$rc ${kv:-no kv line} | $(grep -E '^test result' "$O/ab-$arm.log")${why:+ | NOT OK:$why}"
  [ -z "$why" ] && ok_arms=$((ok_arms + 1))
done
if [ $ok_arms -ne 2 ]; then
  note "A/B VERDICT: none (an arm did not prove its run; see ab-*.log)"
elif ! cmp -s "$O/ab-device.pool" "$O/ab-host.pool"; then
  note "A/B VERDICT: none (pools differ: device $(cat "$O/ab-device.pool") / host $(cat "$O/ab-host.pool"))"
else
  f=$O/ab-device.txt.served; g=$O/ab-host.txt.served
  if cmp -s "$f" "$g"; then
    note "A/B VERDICT: identical, $(wc -l < "$f") lines, pool $(cat "$O/ab-host.pool")"
  else
    note "A/B VERDICT: DIFFER, device $(wc -l < "$f") / host $(wc -l < "$g") lines; first at $(diff "$f" "$g" | head -1)"
  fi
fi
[ -n "${AB_ONLY:-}" ] && { note "AB_ONLY set: the ladder is skipped"; exit 0; }
# B) the ladder: size:repeat-mode:minimum seconds left to start
for spec in 131072:norepeat:1500 262144:norepeat:2100 65536:repeat:900; do
  IFS=: read -r n mode need <<< "$spec"; cfg=$W/q4-$n-hostkv.toml; d=$O/$n; mkdir -p "$d"
  guard; [ "$(left)" -gt "$need" ] || { note "skip $n: $(left) s left, needs $need"; continue; }
  note "start $n ($mode)"; t=$(date +%s)
  systemd-run --user --scope -q -p MemoryMax=27G -p MemorySwapMax=0 env LD_LIBRARY_PATH=/run/opengl-driver/lib RUST_LOG=info \
    PADDOCK_PREFIX_STATS=1 "$RUNNER" --config "$cfg" --kernel-pack "$PACK" > "$d/serve.log" 2>&1 &
  sleep 3
  for _ in $(seq 300); do grep -qE "admin surface listening|server error|panicked" "$d/serve.log" && break
    pgrep -f "[p]addock-runner --config $cfg" > /dev/null || break; sleep 2; done
  { grep -E "KV plan|kv planes|host RAM|slot cache on|MTP head|WontFit|memory limit|cannot serve|server error" "$d/serve.log" | cut -c1-600
    echo "vram_mib $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) memavail_mib $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) load_s $(( $(date +%s) - t ))"; } > "$d/load.txt"
  if grep -q "admin surface listening" "$d/serve.log" && ! grep -q 'kv planes: host ' "$d/serve.log"; then
    note "NOT host K/V $n: $(grep -o 'kv planes: [a-z]* pool_blocks [0-9]* ckpt_index [0-9]*' "$d/serve.log" | head -1); ladder not run"
  elif grep -q "admin surface listening" "$d/serve.log"; then
    note "loaded $n: $(grep -o 'kv planes: [a-z]* pool_blocks [0-9]* ckpt_index [0-9]*' "$d/serve.log" | head -1) $(tail -1 "$d/load.txt")"
    python3 -I "$C/bench/ctxladder.py" --base http://192.168.10.113:11540 --size "$n" --fills "" --out "$d" > "$d/ladder.out" 2>&1 &
    lp=$!
    while kill -0 $lp 2>/dev/null; do
      if [ "$mode" = norepeat ] && grep -q '"full-5"' "$d/ladder.jsonl" 2>/dev/null; then kill $lp; note "$n: repeat skipped"; break; fi
      [ "$(left)" -gt 0 ] || { kill $lp; note "$n: budget out, ladder stopped"; break; }
      sleep 5
    done
    note "ladder $n done wall_s=$(( $(date +%s) - t )) memavail_mib $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)"
    p=$(pgrep -f "[p]addock-runner --config $cfg" | head -1); grep -E "VmHWM|VmRSS" "/proc/$p/status" > "$d/mem.txt" 2>/dev/null
  else
    note "refused $n: $(grep -E 'WontFit|memory limit|cannot serve|server error|panicked' "$d/serve.log" | head -1 | cut -c1-400)"
  fi
  grep -E "qwen4exp-match|prefix" "$d/serve.log" | cut -c1-400 > "$d/match.txt"
  p=$(pgrep -f "[p]addock-runner --config $cfg" | head -1)
  [ -n "$p" ] && { kill "$p"; for _ in $(seq 30); do kill -0 "$p" 2>/dev/null || break; sleep 2; done; kill -0 "$p" 2>/dev/null && kill -9 "$p"; }
  sleep 5
done
note "window done; card $(nvidia-smi --query-gpu=memory.used --format=csv,noheader); paddock.service left to the coordinator"
