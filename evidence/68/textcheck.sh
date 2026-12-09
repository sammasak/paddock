#!/usr/bin/env bash
# textcheck.sh: per model, start the 4096 runner, run textcheck.py, stop. Card must be free.
set -u
Q=$HOME/paddock-runs/w/q4/win; T=$HOME/paddock-runs/w/t2/target/release/paddock-runner; P=$(cat "$Q/out/pack.path")/lib/paddock/pd-cuda-sm86.so
for m in q4 q36; do
  d=$Q/out/textcheck-$m; mkdir -p "$d"
  systemd-run --user --scope -q -p MemoryMax=26G -p MemorySwapMax=0 env LD_LIBRARY_PATH=/run/opengl-driver/lib "$T" --config "$Q/$m.toml" --kernel-pack "$P" > "$d/serve.log" 2>&1 &
  for _ in $(seq 90); do grep -q "admin surface listening" "$d/serve.log" && break; sleep 2; done
  python3 -I "$Q/textcheck.py" 11551 > "$d/text.json" 2>&1
  pkill -f "[p]addock-runner --config $Q/$m.toml"; sleep 8
done
