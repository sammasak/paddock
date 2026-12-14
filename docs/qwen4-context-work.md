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
- (Superseded by the window commands below.) Next: ask the coordinator for a window, then run `~/paddock-runs/w/ctx/window-hostkv.sh <runner>` (88 min: A/B dev vs
  host, then 65536 with repeat, 262144 and 131072 without, PADDOCK_PREFIX_STATS=1; configs q4-<N>-hostkv.toml,
  bench copy with a 7200 s client timeout in ~/paddock-runs/w/ctx/bench; output ~/paddock-runs/w/ctx/out-hostkv).
  No GPU run of host K/V has happened yet.

### Item 2 after the 50b18c4 review (7/10), 12 Dec night (coordinator on acer, commit 1c7bd35)

Review: /home/lukas/paddock-reviews/host-kv-50b18c4.md on lenovo. Must-fixes done:
- Mode proof. `KvPoolShape` (pages.rs) is logged at load as `kv planes: host|device pool_blocks N ckpt_index M`
  and exposed as `Qwen4ExpGpu::kv_pool_shape()`. `gpu_qwen4exp_paged_ab` prints it outside the hash dump and
  asserts host mode when `PADDOCK_KV_TIER_RAM_GB` is set, device mode when not.
- Same pool in both arms, on the 3070. Arithmetic: KV8 is ~10.6 KiB a token (170 KiB a block), a checkpoint ~63 MiB
  (~380 pages); the pool gets 0.70 GiB at one slot after graph pools and staging. With `PADDOCK_KV_STATE_CKPTS=3`
  the plan has no wanted retention, so both arms plan exactly full context + 3 checkpoints. 1 x 32768 = 2048 + 1140
  + 1 = 3189 blocks = 0.52 GiB, plus 0.03 GiB of MTP K/V: fits (1-slot limit at 3 checkpoints is ~46.5k tokens).
  The window therefore runs only `gguf_served_shape_dump` (1 slot x 32768): the batch-walks test's four slots stage
  12 checkpoints (0.74 GiB) before any pool, so its device arm cannot load on 8 GiB. The test honours an explicit
  `PADDOCK_Q38FN_KV8` (else f16 as before), and `Q4X_AB_MOE_CACHE_MIB=0` keeps the expert slot cache equal (host
  K/V leaves more headroom, which would otherwise seat more experts in the host arm).
- Window script (docs/qwen4-window/window-hostkv.sh, now `RUNNER TESTBIN`, configs read beside the script, not from
  ~/paddock-runs/w/ctx): `PADDOCK_STRICT_GATES=1`, deletes `ab-<arm>.*` before each arm, and prints `A/B VERDICT`
  only when each arm has rc=0, "1 passed", no `SKIP:`, its `.served` dump and exactly one `kv planes:` line of its
  own mode, and both arms' `pool_blocks`/`ckpt_index` agree. (The brief said "2 passed"; with one test that fits
  the card it is "1 passed".)
- Memory limit. `plan_pool` refuses host K/V (`WontFit`, numbers in the message) when the bytes already
  page-locked (`host_pinned_bytes()`: every live `HostMirror`, i.e. the experts) + the host K/V + a 3 GiB margin
  pass this process's limit (`moe_disk::host_memory_limit`: own cgroup `memory.max`, else MemTotal). At 262144
  with ram_gb 4 (3.44 GiB pinned) that refuses under the service's 26G, so q4-262144-hostkv.toml is now ram_gb 3
  (3.0 GiB, retention trimmed; must is 2.68 GiB). The window's 27G scope holds 20 + 3 + 3.
- MTP K/V. `plan_pool` reserves the in-file MTP head's two dense planes (`mtp_kv_plane_bytes`, the same function
  `attach_mtp_weights` allocates with) when `cfg.mtp_layers > 0`. A sideloaded head (`--mtp`, Flash-Next) is still
  not charged. Effect on device K/V: about 1 KiB a token less pool, so item 3's 7800 / 57344 (measured to 58368
  before) now plans to ~53k; recheck before item 3.
- Cheap follow-ups folded: `paddock.example.toml` says `[kv_offload]` means all-host K/V for Qwen 4; unit tests for
  the host block arithmetic (`block_costs`), the memory check and the shape line; ladder order 131072, 262144, then
  65536 only if time is left.
- Left open: drop `DerefMut` on the host plane (R3; the attention launch takes `&mut` today); label or skip
  `plan.report`'s card token capacity in host mode (R5; the `kv planes:` line is the reliable one); Studio help text
  for `[kv_offload]` on Qwen 4; charging a sideloaded MTP head; the pre-existing `hardening_elections` red
  (`PADDOCK_AB_F32_MIN`, qwen35/mod.rs:814) and the diarization flake.
- Checks on acer at 1c7bd35, each under the heavy lock in `devenv shell`: `cargo fmt --all --check` rc=0;
  `cargo check -p paddock-engine -p paddock-runner --all-targets` rc=0; `cargo clippy -p paddock-engine -p
  paddock-runner --all-targets -- -D warnings` rc=0; `cargo test -p paddock-engine --lib qwen4exp` rc=0 (6 passed,
  3 new); `--lib moe_disk` rc=0 (17 passed); `cargo test -p paddock-engine --test gpu_qwen4exp_{chunked,forward,gguf,
  load,ops,paged_ab,qsa,spec}` rc=0, but those are skips on acer (no GPU), not evidence; `--test hardening_elections`
  rc=101, the pre-existing `PADDOCK_AB_F32_MIN` red only.

### Re-review of 0be13f2 (9/10, no must-fix) and the script follow-ups (14 Dec, commit cd1b6c7)

- A/B arms time out at 900 s and start only with more than 900 s left (two timed-out arms leave 3480 s, so 131072
  and 262144 still fit their floors of 1500 and 2100 s).
- `A/B VERDICT: identical` needs `cmp -s` equality of the two `.served` dumps; a difference prints both line counts.
- Each ladder size needs a `kv planes: host` line in its serve.log; without it the script logs `NOT host K/V <n>`,
  stops that runner and skips its ladder (a config typo or a dropped `[kv_offload]` cannot run a device ladder).
- The memory check takes the lowest `memory.max` from the own cgroup up through every parent (else MemTotal) and
  logs which file it used (`host K/V checked against the memory limit from ...`); the refusal names it too.
- Checks on acer at cd1b6c7 (heavy lock, devenv shell): fmt --check rc=0; check engine+runner all targets rc=0;
  clippy -D warnings rc=0; `--lib qwen4exp` rc=0 (6 passed); `--lib moe_disk` rc=0 (17 passed, parent-cgroup cases
  added); the 8 `gpu_qwen4exp_*` test binaries rc=0 (skips, no GPU on acer); shellcheck window-hostkv.sh rc=0.

### Window commands (asus, after 08:30 in the next window; coordinator stops paddock.service first)

1. Pull: in the asus checkout of this branch, `git pull --ff-only` (head at or after cd1b6c7).
2. Runner: built on acer from cd1b6c7 (doCheck off): /nix/store/wh1xbfg40k9r6rynp0hvi2nz3ygrlvn1-paddock-runner-0.1.23 (in the acer store; it supersedes the
   1c7bd35 build m37b7q9f...). The coordinator copies it: on acer, `nix copy --to ssh-ng://asus <that path>`
   (or rebuilds on acer, never beside the service on asus).
3. Test binary, before the window while the service still runs (as for 1e95bc6):
   `CARGO_TARGET_DIR=~/paddock-runs/w/t2/target devenv shell -- cargo test -p paddock-engine --test gpu_qwen4exp_paged_ab --no-run`
   in a 2G+swap scope; note the `target/debug/deps/gpu_qwen4exp_paged_ab-<hash>` path it prints (the hash changed).
4. Window (88 min, order: A/B device then host at up to 900 s each, 131072, 262144 last for its ~26 min cold TTFT,
   65536 if time is left):
   `<checkout>/docs/qwen4-window/window-hostkv.sh /nix/store/wh1xbfg40k9r6rynp0hvi2nz3ygrlvn1-paddock-runner-0.1.23/bin/paddock-runner ~/paddock-runs/w/t2/target/debug/deps/gpu_qwen4exp_paged_ab-<hash>`
   Output ~/paddock-runs/w/ctx/out-hostkv (window.txt has the `A/B VERDICT` and per-size `kv planes:` lines). The
   ladder still uses ~/paddock-runs/w/ctx/bench/ctxladder.py (asus only).
5. Read: `A/B VERDICT: identical` is the proof host planes are bit-identical; `none` means an arm did not prove its
   run (its ab-<arm>.log says why), not a pass. `refused <n>` with `memory limit` is the cgroup refusal; `NOT host
   K/V <n>` means that size's config did not arm host K/V.

## Item 3 (held): nixos-config vram_budget 7800 + contextLength 57344 + gateway context_window + Pi contextWindow.

## 14 Dec window results (runner wh1xbfg4 from cd1b6c7, pack 0alhi65f, asus)

- Ladder (host K/V, spec on, PADDOCK_PREFIX_STATS=1): 131072 5/5 recall, cold TTFT 806 s (162 tok/s), siblings resumed
  130656 in 1.36 s, decode 12.75 empty / 9.7-11.9 full; 262144 5/5, TTFT 1710 s (153 tok/s), siblings 262048 in 1.56 s,
  decode 12.75 / 10.8-13.3, MemAvailable 5.4-5.6 GiB (below the 6 GiB floor: keep 262144 out of the service).
  65536: wrong output on every request (see the slot-cache fault below).
- Slot-cache fault, isolated (ctxladder at 8192 on each runner config; out ~/paddock-runs/w/ctx/out-iso):
  A 65536 host K/V, PADDOCK_MOE_CACHE_SLOTS=0: correct, 5/5 + repeat. B 8192 device K/V (no room for a cache): correct.
  C 65536 host K/V, cache auto (40 layers x 8 slots): wrong. D 8192 device K/V, PADDOCK_MOE_CACHE_SLOTS=8: wrong.
  So the qwen4exp expert slot cache (k-quant, Q4_K_M) gives wrong output whatever the K/V mode; host K/V is not the
  cause, it only freed the VRAM that seats the cache. Until fixed: run host K/V with the slot cache off.
- Paged A/B (served shape, Q4X_AB_VRAM_BUDGET_MIB=7500 now passed to the device arm): VERDICT identical, 408 lines,
  pool_blocks 3192 ckpt_index 8 both arms. Host K/V planes are bit-identical to device ones.
- Climb (owner: "yes run the 320k and 384k test"; host K/V, PADDOCK_MOE_CACHE_SLOTS=0, scope MemoryMax=29G;
  ~/paddock-runs/w/ctx/climb.sh, out-climb): 327680 (ram_gb 3.7) loads, VRAM 7093-7101 MiB, MemAvailable 4.8 GiB at
  load / 4.4 min, cold TTFT 2198 s (149 tok/s), 5/5, siblings 327504 cached in 2.07 s, decode 12.75 empty / 9.2-13.0
  full. 393216 (ram_gb 4.3) loads, VRAM 7189-7193, MemAvailable 4.3 / 3.7 min, TTFT 2704 s (145 tok/s), 5/5, siblings
  393152 in 2.06 s, decode 12.75 / 9.1-10.4. No guard refusal; nothing paused.
- Recommendation: largest that runs is 393216 (not tried higher). Largest that keeps the 6 GiB floor is 131072
  (6.2-6.4 GiB); 262144 and up sit at 3.7-5.6 GiB with the service as the only big process.
