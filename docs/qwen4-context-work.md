# Qwen 4 context and prefix-cache work on asus (state file, resume from here)

Branch `qwen4exp/host-kv` (fork only), from `fix/q4x-family-without-nvf4` 99474a6. Owner: Paddock is the only
engine. Approved plan (coordinator, 11 Dec night):
1. Prefix-cache sibling resume bug first (if smaller), then 2. all-host K/V for qwen4exp (two-tier later),
3. vram_budget 7800 in nixos-config held until 2 lands. Compile/clippy/tests: the coordinator runs them on acer
from this branch; GPU tests only in windows the coordinator opens; asus serves Qwen 4 (paddock.service) otherwise.

## Measured facts this rests on (11 Dec, asus RTX 3070 8 GiB, 32 GiB RAM)

- Live service: runner /nix/store/dknq288k...-paddock-runner-0.1.23, pack /nix/store/0alhi65f...-paddock-cuda-pack-0.1.23,
  GGUF /var/lib/paddock-models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf, max_batch 1, max_ctx 32768, vram_budget 7500,
  spec default (MTP head attached), 0 expert slots ("slot cache on 0 layers").
- KV 10.9 KB a token (0.17 MiB a 16-token block). Budget at 7500: grant 1.63 GiB - graph pools 0.75 - checkpoint staging
  0.18 = 0.70 GiB KV, max_ctx <= 50608; at 7800: <= 58368 (measured to load and serve: decode 12.86 short, 10.8 at full
  fill, prefill ~220 tok/s, TTFT 269 s at 58k, recall 5/5). Lower graph_scratch_mib passes the plan but the MTP block
  (blk.40) then OOMs while its experts stage on the card at load (spec on or off).
- Prefix cache (ctxladder, 5 questions on one long text, then an exact repeat): question 2 resumes (58080 of 58106
  cached, TTFT 1.5 s); questions 3-5 and the repeat run cold. Same on the service config at 32k for the repeat.
  The exact repeat is by design (prefix.rs `resume`: an exact re-send repeats its first run's walk, chosen
  2026-09-15 / 09-30 for bit identity). The siblings going cold is not explained yet.
- Scripts: bench/capbench/{capbench,ctxladder,decodefull}.py and ctx/ladder.sh on branch inkling2/moe-offload-host;
  run copies in ~/paddock-runs/w/ctx (configs q4-<N>-<tag>.toml). The ladder driver starts the runner as a user process
  on 192.168.10.113:11540 and refuses while paddock.service is active.
- llama.cpp reference (owner stopped it; reference only): 24 tok/s decode with CPU experts, 262144 on the card in 6.9 GB,
  every sibling resumes. Results in inkling2/moe-offload-host bench/capbench/results/llamacpp-reference-11dec.

## Item 1: sibling resume (next step: a 15-minute window)

Run on a test runner with the service's config and the engine's own diagnostic log on (development variable, used
for this diagnosis only):
`PADDOCK_PREFIX_STATS=1` in the runner's environment, config ~/paddock-runs/w/ctx/q4-32768-service.toml, then
`python3 -I bench/capbench/ctxladder.py --base http://192.168.10.113:11540 --size 32768 --out ~/paddock-runs/w/ctx/out-stats`
(fills 0: `--fills ""` keeps it to the 5 questions and the repeat). Read the `qwen4exp-match` lines (matched tokens,
chosen checkpoint, resident checkpoints) for questions 2 and 3. Code: crates/paddock-engine/src/gpu_model/qwen4exp/prefix.rs
(`ckpt_cuts`: back-off cut, b1 - 16, b1 with b1 = the last full page boundary; `resume`; `publish`).

## Item 2: all-host K/V for qwen4exp (design)

- pages.rs `alloc_pool_planes`: K and V are one `alloc_u8(kv_bytes)` each per attention layer, the QSA index plane a
  separate bf16 allocation. Put K and V in host-mapped memory (`HostMirror`, cuMemHostAlloc DEVICEMAP, zeroed), keep the
  index plane on the card. Same addressing, so no kernel change. A `KvPlane { Dev, Host }` type that derefs (mut too)
  to `CudaSlice<u8>`, as `ExpertBank` does for Inkling on branch inkling2/moe-offload-host.
- The KV plan counts K/V against a host budget (`[kv_offload] enabled` + `ram_gb`) instead of the VRAM grant.
- Expected: decode near 13 tok/s (QSA reads the top 2048 tokens a layer, ~23 MB a token over PCIe); prefill maybe
  ~170 tok/s; ceiling from host RAM (256k = +2.6 GiB pinned beside ~20 GiB of experts, under the 26G cap).
- Proof in a window: load 131072 and 262144; ctxladder + decodefull (decode at full fill within 20 percent of 13.5,
  recall 5/5, TTFT at 25/50/100 percent); the upstream paged A/B GPU test (gpu_qwen4exp_paged_ab) with host planes.

## Item 3 (held): nixos-config vram_budget 7800 + contextLength 57344 + gateway context_window + Pi contextWindow.
