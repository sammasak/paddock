#!/usr/bin/env bash
# four2.sh: per model, start the 32k runner (served under the id four.sh's Pi agents ask for), run phasec.sh
# (four real Pi agents at once, max_batch 1) against it on loopback, stop the runner. Card must be free.
set -u
Q=$HOME/paddock-runs/w/q4/win; T=$HOME/paddock-runs/w/t2/target/release/paddock-runner; P=$(cat "$Q/out/pack.path")/lib/paddock/pd-cuda-sm86.so
for m in q4 q36; do
  d=$Q/out/four-$m; mkdir -p "$d"
  systemd-run --user --scope -q -p MemoryMax=26G -p MemorySwapMax=0 env LD_LIBRARY_PATH=/run/opengl-driver/lib "$T" --config "$Q/$m-32k-four.toml" --kernel-pack "$P" > "$d/serve.log" 2>&1 &
  for _ in $(seq 90); do grep -q "admin surface listening" "$d/serve.log" && break; sleep 2; done
  HAND=$Q/$m-32k-four.toml RUNNER=127.0.0.1:11551 "$HOME/paddock-runs/w/four/phasec.sh" "win-$m" > "$d/phasec.out" 2>&1
  pkill -f "[p]addock-runner --config $Q/$m-32k-four.toml"; sleep 8
done
