#!/usr/bin/env bash
# window.sh [phase...]: issue 68 GPU window on asus, run only with paddock.service STOPPED by the owner or
# the monitor (this script never stops, starts or edits it). Phases, in order (default: all):
#   pack     sm_86 CUDA pack of the sync candidate (nix, the flake's paddock-cuda-sm86)
#   runner   release paddock-runner of the sync candidate (devenv, shared target dir)
#   gate     upstream's qwen4exp GGUF gate, PADDOCK_STRICT_GATES=1, on the Qwen4 UD-Q4_K_M shard 1
#   q4 q36   per model: runner on 127.0.0.1:11551 (max_batch 1, max_ctx 4096, offload on, no vision, no
#            spec) under a 26G memory scope like the service: startup time and plan, warm, 128/600 greedy
#            (sw.py), speed.py at 128 and 600 prompt tokens x 3 with 128 output tokens, tool-call round
#            trip; GPU sampled every 2 s
#   lane4 lane36   per model at max_ctx 16384: the five local-lane tasks n01-n05 (lane5.py)
#   disk     the disk tier on qwen4exp: the runner must refuse `artifact` (expected, serving.rs:2918)
# Everything under ~/paddock-runs/w/q4/win/out/<phase>; one line per phase in out/phases.txt.
set -u
W=$HOME/paddock-runs/w; Q=$W/q4/win; O=$Q/out; SYNC=$W/wt/sync123; T=$W/t2/target
mkdir -p "$O"; PHASES=${*:-pack runner gate q4 q36 lane4 lane36 disk}
note() { echo "$(date -Is) $*" | tee -a "$O/phases.txt"; }
if systemctl is-active --quiet paddock.service; then note "ABORT paddock.service is active: the window is not open"; exit 2; fi
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$used" -lt 1024 ] || { note "ABORT card holds $used MiB"; exit 2; }
PACK_OUT=$O/pack.path; RUNNER=$T/release/paddock-runner
serve() {  # serve <toml> <dir>: start the runner in a 26G scope, wait for ready; echoes the pid
  local cfg=$1 d=$2; mkdir -p "$d"
  ( systemd-run --user --scope -q -p MemoryMax=26G -p MemorySwapMax=0 env LD_LIBRARY_PATH=/run/opengl-driver/lib RUST_LOG=info \
      "$RUNNER" --config "$cfg" --kernel-pack "$(cat "$PACK_OUT")/lib/paddock/pd-cuda-sm86.so" > "$d/serve.log" 2>&1 ) &
  local t0; t0=$(date +%s)
  until grep -qE "admin surface listening|server error|config error|panicked|refus" "$d/serve.log" 2>/dev/null; do
    sleep 2; [ $(( $(date +%s) - t0 )) -gt 600 ] && break
  done
  echo "startup_s $(( $(date +%s) - t0 ))" > "$d/startup.txt"
  pgrep -f "[p]addock-runner --config $cfg" | head -1
}
stop() { kill "$1" 2>/dev/null; for _ in $(seq 30); do kill -0 "$1" 2>/dev/null || break; sleep 2; done; kill -9 "$1" 2>/dev/null; }
for ph in $PHASES; do
  d=$O/$ph; mkdir -p "$d"; note "start $ph"; t0=$(date +%s)
  case $ph in
    pack) (cd "$SYNC" && nix build -L --print-out-paths --max-jobs 1 --cores 8 .#paddock-cuda-sm86 > "$d/build.log" 2>&1); rc=$?
          tail -1 "$d/build.log" > "$PACK_OUT" ;;
    runner) (cd "$SYNC" && CARGO_TARGET_DIR=$T CARGO_BUILD_JOBS=8 devenv shell -- cargo build --release -p paddock-runner > "$d/build.log" 2>&1); rc=$? ;;
    gate) (cd "$SYNC" && CARGO_TARGET_DIR=$T CARGO_BUILD_JOBS=8 PADDOCK_STRICT_GATES=1 PADDOCK_HEAVY_TESTS=1 \
            QWEN38FN_GGUF=$HOME/paddock-runs/models/q4-35b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
            PADDOCK_PACK="$(cat "$PACK_OUT")/lib/paddock/pd-cuda-sm86.so" \
            devenv shell -- cargo test --release -p paddock-engine --test gpu_qwen4exp_gguf -- --test-threads=1 --nocapture > "$d/test.log" 2>&1); rc=$? ;;
    q4|q36)
      "$W/ladder/sample.sh" "$d/gpu.csv" & sp=$!
      pid=$(serve "$Q/$ph.toml" "$d")
      if [ -n "$pid" ] && grep -q "admin surface listening" "$d/serve.log"; then
        grep -E "slots=|guaranteed=|plan|evictable|cut to|VRAM|vram" "$d/serve.log" | cut -c1-300 > "$d/plan.txt"
        python3 -I "$W/gw-dec1/sw.py" 11551 warm > "$d/warm.jsonl" 2>&1
        python3 -I "$W/gw-dec1/sw.py" 11551 long 128 > "$d/long128.jsonl" 2>&1
        python3 -I "$W/gw-dec1/sw.py" 11551 long 600 > "$d/long600.jsonl" 2>&1
        python3 -I "$W/gw-dec1/speed.py" 11551 "$pid" "$ph" 128 1800 128:3 600:3 > "$d/speed.jsonl" 2>&1
        python3 -I "$Q/toolcall.py" 11551 > "$d/toolcall.json" 2>&1
        curl -s -m10 http://127.0.0.1:11551/metrics > "$d/metrics.txt"
        grep -E "VmHWM|VmRSS" "/proc/$pid/status" > "$d/mem.txt"; rc=0
      else rc=1; fi
      [ -n "$pid" ] && stop "$pid"; kill "$sp" ;;
    lane4|lane36)
      m=q${ph#lane}
      pid=$(serve "$Q/$m-${LANECTX:-16k}.toml" "$d")
      if [ -n "$pid" ] && grep -q "admin surface listening" "$d/serve.log"; then
        (cd "$W/lane" && LANE_SERVICE=127.0.0.1:11551 LANE_MODEL=local-$m LANE_CTX=${LANECTXN:-16384} LANE_RESULTS=$d/results.jsonl \
          python3 -I lane5.py n01 n02 n03 n04 n05 > "$d/lane5.out" 2>&1); rc=$?
      else rc=1; fi
      [ -n "$pid" ] && stop "$pid" ;;
    disk)
      pid=$(serve "$Q/q4-disk.toml" "$d"); grep -E "artifact|disk-backed|refus|error" "$d/serve.log" | head -5 > "$d/refusal.txt"
      grep -q "has no disk-backed expert path" "$d/serve.log"; rc=$?
      [ -n "$pid" ] && stop "$pid" ;;
    *) note "unknown phase $ph"; rc=2 ;;
  esac
  note "end $ph rc=$rc wall_s=$(( $(date +%s) - t0 ))"
done
note "window script done; paddock.service is NOT restarted by this script"
