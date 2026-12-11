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

## Item 1: sibling resume (diagnosed 11 Dec 21:38-21:49, no code change)

Stats run (~/paddock-runs/w/ctx/stats.sh: service config at 32768, `PADDOCK_PREFIX_STATS=1`, ctxladder 5 questions
and the repeat; output ~/paddock-runs/w/ctx/out-stats): question 1 cold (146.5 s); questions 2-5 all resumed
(32352 matched, checkpoint 32352, TTFT ~1.48 s); the exact repeat cold (by design). Resident checkpoints after
question 1: 5264, 32112, 32352, 32368, 32384; later 32352, 32368 (x2), 32384 (x2). So the resume logic is right at
32k. The 49k/58k sibling misses are read as pool pressure: near the KV limit the plan guarantees only the live
turn's checkpoints, and `make_room` evicts the stalest checkpoint (the shared one at the branch point) to back a
sibling's new cuts. Not proven; item 2 gives the pool slack, and a stats run at a large window on host K/V checks it.

## Item 2: all-host K/V for qwen4exp (built on this branch; compile/clippy/tests on acer, then a GPU window)

- Switch: the runner's `[kv_offload] enabled = true` + `ram_gb = <budget>` (dev builds also `PADDOCK_KV_TIER_RAM_GB`).
  qwen4exp had no tier, so the key now means: this lane's K and V pool planes in pinned host RAM, `ram_gb` their budget.
- pages.rs: `KvPlane { Dev, Host }` derefs (mut too) to `CudaSlice<u8>`; `alloc_pool_planes(.., host)` puts K and V
  in `GpuExecutor::host_mapped_zeroed` (host_plane.rs `HostMappedBytes`: cuMemHostAlloc DEVICEMAP, zeroed, a
  non-owning device view), the QSA index plane stays on the card. Same block ids and addressing: no kernel change;
  checkpoints are pool pages, so they land in RAM too (copied by the batched-copy kernel through the same pointers).
- `plan_pool(.., host_kv_budget)`: the card is charged the index rows a block (11 x 4 x 256 B) instead of the full
  payload; checkpoint page counts still use the full payload. The pool is the plan's ceiling (full context + live
  checkpoints + wanted retention), trimmed to `ram_gb` (`host_trim`, unit-tested), refusing with the arithmetic
  below full context + live checkpoints.
- Not moved: the MTP head's own dense KV (`forward/mtp.rs`, dense attention over the whole context per draft: over
  PCIe that would be ~25 ms a draft at 262k). On the card it is ~0.24 GiB at 262k; if it does not fit, the window shows it.
- Expected: decode near 13 tok/s (QSA reads the top 2048 tokens a layer, ~22 MB a token over PCIe); prefill maybe
  ~170 tok/s; ceiling from host RAM (262144 needs ~2.7 GiB K/V + checkpoints beside ~20 GiB of experts).
- Proof in a window: (a) `gpu_qwen4exp_paged_ab` twice, without and with `PADDOCK_KV_TIER_RAM_GB=8`: the batch-walks
  dump must print the same lines (host planes bit-identical); (b) load 65536, 131072, 262144 with `[kv_offload]`,
  ctxladder + decodefull (decode at full fill within 20 percent of 13.5, recall 5/5, TTFT at 25/50/100 percent),
  with `PADDOCK_PREFIX_STATS=1` on one size for the sibling question.

### Item 2 status at 23:10, 11 Dec (asus powered off by the owner; resume here)

- Head 1e95bc6 is green on acer: fmt, cargo check engine+runner all targets, clippy -D warnings, test qwen4exp::pages.
- Runner from 1e95bc6 (acer build, doCheck off) is in the asus store:
  /nix/store/ccg8n19fz7hn17w0rb0fd38sakw88z6y-paddock-runner-0.1.23/bin/paddock-runner. Live pack unchanged (no kernel change).
- A/B test binary: ~/paddock-runs/w/t2/target/debug/deps/gpu_qwen4exp_paged_ab-6d02aba0c961d83b (built from 1e95bc6;
  rebuild with `CARGO_TARGET_DIR=~/paddock-runs/w/t2/target devenv shell -- cargo test -p paddock-engine --test
  gpu_qwen4exp_paged_ab --no-run` in a 2G+swap scope if missing).
- A nix runner build beside the service does NOT fit any more (MemAvailable reached 6.2 GiB at the engine's release
  compile); build runners on acer.
- Next: ask the coordinator for a window, then run `~/paddock-runs/w/ctx/window-hostkv.sh <runner>` (88 min: A/B dev vs
  host, then 65536 with repeat, 262144 and 131072 without, PADDOCK_PREFIX_STATS=1; configs q4-<N>-hostkv.toml,
  bench copy with a 7200 s client timeout in ~/paddock-runs/w/ctx/bench; output ~/paddock-runs/w/ctx/out-hostkv).
  No GPU run of host K/V has happened yet.

## Item 3 (held): nixos-config vram_budget 7800 + contextLength 57344 + gateway context_window + Pi contextWindow.
