# Inkling 2 Mini on an 8 GiB Ampere card: expert banks host-mapped

Branch `inkling2/moe-offload-host` (fork only), on `fix/q4x-family-without-nvf4` 99474a6, the tree asus serves
Qwen4-35B-A3B from.

## Feasibility (11 Dec, asus: RTX 3070 8 GiB sm_86, 32 GiB RAM, PCIe 3.0 x16)

What blocked it (nixos-config#807, paddock#37): the inkling2 loader uploads all 24 layers' expert banks to
the device (`experts()` in gpu_model/inkling2/load.rs, `dev_u8` on every bank): 14.59 GiB, more than the card.

What does not block it:
- Kernels below compute 12.0: the decode experts are CUDA-core GEMVs that decode NVFP4 (e2m1, e4m3 per 16)
  and MXFP8 (e4m3, ue8m0 per 32) in software (packs/cuda/src/moe/inkling2_experts.cuh; the e2m1 rounding is
  plain C, `pd_ik2_e2m1`). The block-scale tensor-core arms (`kind::mxf4nvf4`, slots 991-992, 1002-1003) run
  only when the compute capability is 12 (gpu/inkling2.rs `has_inkling2_ms`) and otherwise fall back to the
  CUDA-core grouped arms (slots 987-988). No inkling2 export is behind a build flag (exports.cuh 2127-2164).
  So sm_86 has every kernel the model calls; that is read from the code, and the light kernel tests in
  tests/gpu_inkling2.rs are what prove it on the die (owed, below).
- A GGUF loader is not needed: the official safetensors (thinkingmachines/Inkling-2-Mini, Apache-2.0, not
  gated, 19.53 GB model file + 0.64 GB MTP) already carry the classes the kernels decode. A GGUF path
  (unsloth UD-Q4_K_M, 16.6 GB) would need a new loader and k-quant expert kernels for this model: days, and
  not smaller in host memory.

The change (about 100 lines): `HostMappedBytes` in gpu/host_plane.rs (a `HostMirror` filled from host bytes,
dereferencing to the non-owning `CudaSlice<u8>` view, as `HostMappedKq` does for qwen35) and
`ExpertBank { Dev, Host }` in gpu/inkling2.rs, which derefs to `CudaSlice<u8>`, so every launch site
(`e.w13.device_ptr(..)`) is unchanged. `experts()` seats the four banks of each layer in host-mapped memory
when `[moe_offload]` is host-mapped (`moe_offload().host_mapped()`), else on the device as before.

## Expected numbers (estimates, not measurements)

| item | value |
|---|---|
| bytes per expert, NVFP4 (layers 0-19) | 4.48 MB (w13 2654208 + s13 331776 + w2 1327104 + s2 165888) |
| bytes per expert, MXFP8 (layers 20-23) | 8.21 MB |
| banks, total | 15.67 GB (14.59 GiB), all in page-locked host memory |
| resident on the card | about 3.9 GB of dense planes (19.53 GB file less the banks) plus KV and scratch |
| layer visits a token | 48 (layers 6-17 run three times): 44 NVFP4, 4 MXFP8 |
| expert bytes read a token, top 8, no VRAM cache | 44 x 8 x 4.48 + 4 x 8 x 8.21 = about 1.84 GB |
| PCIe read rate seen on this host | about 9.7 GB/s (Qwen4 host-mapped: 0.66 GB a token at 14.6 tok/s) |
| decode ceiling from that | about 5 tok/s, under the #874 candidate gate of 10 |

A VRAM cache for the looped middle layers (their experts are read three times a token) is the next step if
the measurement confirms the PCIe bound; it is not in this change.

## The measurement that proves it (owed: needs the serving instance stopped)

The banks' 15.7 GB of pinned memory and the model's ~4 GB on the card cannot sit beside paddock.service
(Qwen4: 7.3 GB of the card, ~20 GiB pinned). `cargo check`/clippy of the engine also exceed the host's 6 GiB
MemAvailable floor beside it (watchdog at 5942 MiB on 11 Dec). In one window, about 45 minutes:
1. `CARGO_BUILD_JOBS=8 devenv shell -- sh -c 'cargo check -p paddock-engine -p paddock-runner --all-targets && cargo clippy -p paddock-engine --all-targets -- -D warnings'`
2. the light kernel tests on sm_86 (no model): `devenv shell -- cargo test --release -p paddock-engine --test gpu_inkling2 -- inkling2_moe_gemvs inkling2_quant inkling2_glue inkling2_attn inkling2_kv_store_attn --test-threads=1`
3. the runner on loopback with the official release dir, `[moe_offload] enabled = true`, `vision = false`,
   max_batch 1, max_ctx 4096: load (log the resident GiB), a greedy 110-token continuation that reads
   coherently, and decode tok/s at 128 and 600 prompt tokens (3 repeats). The teacher-forced gates
   (`INKLING2_GOLDENS`) need the reference script's goldens, which are not in the repo: owed separately.

Pass: it loads within 7.5 GiB of the card, the text is coherent, and decode tok/s is measured (expected near
5). Below 10 tok/s it serves but does not meet the candidate gate.

## Measured, 11 Dec 08:35-08:49 (asus, serving instance stopped by the coordinator)

Head `ae9baed` (this file's previous commit), release runner, the sm_86 pack of 0.1.23
(`/nix/store/gd9cafn55633607w41pcwn8wf6pb5lap-paddock-cuda-pack-0.1.23`, same packs/ and kernel ABI as this
head), the official release at revision fcd43a4241eb (model, MTP and tokenizer sha256 matched the LFS oids).

| step | command | rc | wall | result |
|---|---|---|---|---|
| check | `CARGO_BUILD_JOBS=8 devenv shell -- sh -c 'cargo fmt --all --check && cargo check -p paddock-engine -p paddock-runner --all-targets && cargo clippy -p paddock-engine --all-targets -- -D warnings'` | 0 | 70 s | clean |
| kernels on sm_86 | `PADDOCK_PACK=<pack> PADDOCK_STRICT_GATES=1 devenv shell -- cargo test --release -p paddock-engine --test gpu_inkling2 -- inkling2_moe_gemvs inkling2_quant inkling2_glue inkling2_attn inkling2_kv_store_attn inkling2_sconv_sum inkling2_rmsnorm inkling2_msg_down --test-threads=1` | 0 | 58 s | 12 passed, 0 failed, no skips: the NVFP4/MXFP8 expert GEMVs, the activation quant (bit-exact), attention, KV stores and the glue ops all run on the 3070 |
| runner | `devenv shell -- cargo build --release -p paddock-runner` | 0 | 131 s | |
| load | runner on 127.0.0.1:11551, `[moe_offload] enabled`, `vision = false`, max_batch 1, max_ctx 4096 | serves | 15 s | `inkling2 weights: 3.00 GiB` on the card with `spec = "off"` (3.69 GiB with the DSpark draft); the expert banks host-mapped; card peak 7585 MiB; runner VmHWM 26.0 GiB (the 15.7 GB of pinned banks plus the safetensors mmap); batched decode is unavailable (`needs 0.06 GiB of KV, only 0.00 GiB`), so it serves serially |

Decode, greedy, streamed, every delta timed (the model answers in `reasoning_content` first even with
`enable_thinking: false`, then `content`):

| prompt tokens | output tokens | TTFT | decode tok/s |
|---|---|---|---|
| 59 | 110 | 3.81 s | 5.86 |
| 168 | 128 | 5.74 / 5.08 / 5.07 s | 5.67 / 5.43 / 5.88 |
| 778 | 128 | 11.80 / 11.79 / 11.79 s | 5.87 / 5.88 / 5.88 |

Sample (greedy, the 59-token prompt, reasoning field): "The user asks to summarize a text in one paragraph. The
text appears to be a repeated sentence: "The archive records each shipment by harbour, date, cargo and weight."
repeated multiple times". A first greedy request ("why the sky is blue") gave: "The sky is blue because sunlight
contains all visible wavelengths, and air molecules scatter shorter wavelengths". Coherent; no teacher-forced
comparison (no goldens).

Verdict: it serves on this card, correct at the kernel level and coherent, at 5.4-5.9 tok/s decode, as the PCIe
estimate said; under the #874 candidate gate of 10. The lever is a VRAM cache for the looped middle layers, but
the card has no VRAM left over (0 GiB for KV beyond the serial lane), so that cache would have to come from
moving dense planes to the host first.

Incident: after the window script stopped its runner (08:44), a second probe runner was started at 08:45 without
checking that the coordinator had already restarted paddock.service; it took the card and the service failed.
The probe ran to its end (08:48:45) and was stopped; the coordinator restarted the service.

## The Inkling family on this host (11 Dec, no GPU used)

Rates used: host-mapped PCIe read about 9.7 GB/s effective (Qwen4 and this Inkling run), SSD read about 2 GB/s
(the Kingston A2000's sequential class; the qwen35 disk lane measured far lower under random reads).

| model | arch (engine support) | total / active params | checkpoint | expert bytes a token | runs here? |
|---|---|---|---|---|---|
| Inkling 2 Mini (official) | `inkling2_loop` (yes) | 26.4B / 5.4B | 19.53 GB NVFP4/MXFP8 experts + BF16, + 0.64 GB MTP | 1.84 GB | yes: banks host-mapped (15.7 GB pinned), 3.0 GiB on the card; measured 5.4-5.9 tok/s |
| Inkling 2 Mini + `harness-hub/...-pi-adapted` LoRA (merged) | same | same | same file, 96 attention planes merged | 1.84 GB | yes, same path and speed; trained by RL as the model behind Pi (its card: Terminal-Bench 2.1, 1 h a task, 44.2 to 56.9 percent; 22-33 percent fewer tool calls) |
| opencode-, hermes-adapted LoRAs | same | same | 53 MB adapters | same | yes, same merge; for other harnesses |
| Inkling 2 Mini GGUFs (ggml-org IQ4_NL / NVFP4 17.6 GB, Q8_0 27.8 GB; unsloth UD-Q4_K_M 16.6 GB) | no GGUF loader for inkling2 | same | | about the same as NVFP4 (Q8_0 more) | no: needs a loader and k-quant expert kernels for this model, and saves no bytes a token |
| Inkling 2 Small | `inkling2` (no case in the runner) | 594B | 393.5 GB NVFP4, 622.8 GB MXFP8 | 384 experts a token x 17.9 MB = 6.9 GB | no: new model port; does not fit the 171 GB free disk; from SSD it would be about 0.3 tok/s |
| Inkling, Inkling-Small (first generation, plus NVFP4 copies) | `inkling_mm_model` (no) | 952B; 266B | 1904.8 / 592.0 GB; 531.9 / 170.8 GB | Small NVFP4: 252 x 14.2 MB = 3.6 GB | no: new port; Small-NVFP4 would take the disk past 75 percent; from SSD about 0.5 tok/s |

Pick for agent work: Inkling 2 Mini with the pi-adapted LoRA merged, at
`~/paddock-runs/models/inkling2-mini-pi` (provenance in its MERGE.md; model sha256 85dc3ed6...). No further
download (base 20.2 GB and the 53 MB adapter are here); disk after the merged copy: 64 percent, 171 GB free.
Expected 5.4-5.9 tok/s like the base (same bytes), and fewer tokens a task.

## Qwen 4 on the live paddock.service, same probe (11 Dec 09:15, idle service, nothing else running)

`python3 -I ~/paddock-runs/w/ink/probe.py 192.168.10.113:11540 <words> <max_tokens>`, greedy, ignore_eos, every
delta timed:

| prompt tokens | output tokens | TTFT | decode tok/s |
|---|---|---|---|
| 64 | 110 | 1.18 s | 12.34 |
| 159 | 128 | 1.27 / 1.27 / 1.27 s | 13.55 / 13.57 / 13.57 |
| 693 | 128 | 3.14 / 3.13 / 3.13 s | 10.80 / 10.82 / 10.82 (114 deltas for 128 tokens; by tokens about 12.2) |

Same prompts tokenize to 59 / 168 / 778 tokens for Inkling. Inkling's TTFT 3.8 / 5.1 / 11.8 s, decode 5.4-5.9.

## Plan: the picked Inkling on port 11540 in place of paddock.service (window; not started)

Goal: acer's agent-run Pi tasks reach it through the gateway unchanged, so it answers on 192.168.10.113:11540
under the id the gateway routes (`Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002`, context_window 32768, `/healthz`).
That id is then a mislabel for the window only; the gateway notes and records must say Inkling ran.

Configs (written): `~/paddock-runs/w/ink/serve-11540-spec{off,on}-{32768,16384}.toml` (host 192.168.10.113,
port 11540, no_auth, max_batch 1, vram_budget 7500, vision false, `[moe_offload] enabled`, the served id above).
Runner: `~/paddock-runs/w/t2/target/release/paddock-runner` built from `ae9baed`; pack
`/nix/store/gd9cafn55633607w41pcwn8wf6pb5lap-paddock-cuda-pack-0.1.23/lib/paddock/pd-cuda-sm86.so`.

1. (coordinator, sudo, 1 min) after the Qwen 4 Pi runs:
   `sudo systemd-run --unit=inkling-serve -p Conflicts=paddock.service -p User=lukas -p MemoryMax=26G -p MemorySwapMax=0 -E LD_LIBRARY_PATH=/run/opengl-driver/lib -E RUST_LOG=info /home/lukas/paddock-runs/w/t2/target/release/paddock-runner --config /home/lukas/paddock-runs/w/ink/serve-11540-specoff-32768.toml --kernel-pack /nix/store/gd9cafn55633607w41pcwn8wf6pb5lap-paddock-cuda-pack-0.1.23/lib/paddock/pd-cuda-sm86.so`
   (Conflicts stops paddock.service; the unit is transient and gone on stop.)
2. (worker, 1 min) `journalctl -u inkling-serve | grep -E "inkling2 weights|admin surface listening|WontFit|server error"`;
   `curl -s 192.168.10.113:11540/healthz`, `/v1/models` must list the served id. If 32768 is refused (no KV room
   on the card), the coordinator restarts the unit with `serve-11540-specoff-16384.toml`; then the gateway's
   context_window 32768 is wrong for the window and long Pi prompts will fail: record that, or stop.
3. (worker, 4 min) the same probe: `for s in "26 110" "100 128" "100 128" "100 128" "520 128" "520 128" "520 128"; do python3 -I ~/paddock-runs/w/ink/probe.py 192.168.10.113:11540 $s; done`.
4. (optional, 8 min) speculation: the coordinator restarts the unit with `serve-11540-specon-32768.toml` (the DSpark
   draft, 0.69 GiB more on the card); repeat step 3. The draft verifies several tokens per expert read, so it may
   beat the 5.9 tok/s PCIe bound; it may also not fit at 32768.
5. Pi tasks from acer through the gateway (the coordinator); the worker reads `/metrics` before and after for the
   provider proof (prompt and generation token deltas).
6. (coordinator, 1 min) `sudo systemctl stop inkling-serve; sudo systemctl start paddock.service`; the worker
   checks `/v1/models` lists the Qwen4 id again and a chat returns 200.

Total without Pi tasks: about 10 minutes (15 with step 4).

## Capability: capbench (bench/capbench), Qwen 4 (script 4b9681e) 11 Dec 09:27-09:56, Inkling (4a35d7f) 11:53-13:29

`python3 -I bench/capbench/capbench.py --base http://192.168.10.113:11540 --label qwen4-ud-q4km-service --out ... --dims tools,if,code,needle --think off --needle-sizes 4096,8192,16384,32000 --gate`
against the live paddock.service (Qwen4-35B-A3B UD-Q4_K_M, max_batch 1, max_ctx 32768), greedy, seed 7, thinking off,
each request only when the service had nothing running (`--gate`). Raw rows: bench/capbench/results/qwen4-service-11dec/.

| dimension | Qwen 4 | Inkling 2 Mini + pi LoRA |
|---|---|---|
| tool calls (20): valid JSON / right tool / right arguments | 20 / 19 / 15 | 20 / 20 / 20 |
| coding (20 functions, 71 hidden tests), pass@1 | 19/20 | 20/20 |
| instruction following (10) | 9/10 | 9/10 |
| needle at 4k / 8k / 16k / 32k, 5 depths each | 5/5, 5/5, 5/5, 5/5 | 5/5, 5/5, 5/5, 5/5 |
| TTFT at 4k / 8k / 16k / 32k prompt tokens | 17.3 / 35.8 / 72.7 / 143.9 s (about 225 tok/s prefill, flat) | 47.4 / 96.1 / 191.6 / 376.0 s (about 84 tok/s prefill, flat) |
| median output tokens a reply: tools / IF / code | 39.5 / 21 / 116.5 | 78 / 122 / 271.5 (includes its low-effort reasoning) |
| wall time for tools + IF + code (50 requests) | 302 s | 1823 s (6.0x) |

Inkling ran on the window's inkling-serve unit (port 11540, max_ctx 32768, serial lane), with
`--effort low --needle-max 256`: Inkling's template has no reasoning_effort off (the runner refuses numbers, the
template refuses "off"), so it reasons briefly before every answer; Qwen 4 ran with thinking fully off and a 64-token
needle budget. Inkling's one miss: i04 "Vast salt spray roars." (no 'e', but 4 words for "at least 5"). Its
tool-call arguments are typed JSON (`"urgent":false`). Raw rows: bench/capbench/results/inkling-pi-window-11dec/.
A first Inkling run at 10:53 was cut at 11:02 by the hourly auto-deploy restarting paddock.service (its
Conflicts stopped inkling-serve); its 16 rows are kept apart (...-partial) and not counted.

Qwen 4 misses, read from the raw rows: four tool-call arguments are Python-style booleans (`"urgent":"True"`,
`"recursive":"False"`): the model writes `True`/`False` in its XML parameter and the runner's `coerce`
(parsers.rs) keeps any non-JSON value as a string even when the schema declares a boolean; a runner fix (accept
Python booleans for boolean-declared parameters) would turn those four right. t12 claimed to have set a timer
without calling the tool. c05 copied the signature without its colon (SyntaxError). i09 wrote 18 words for "20 to 30".

## Context windows: native, what fits, what long prompts cost (reading and estimates; no GPU)

| | Qwen 4 35B-A3B | Inkling 2 Mini |
|---|---|---|
| native max context | 1,048,576 (GGUF `qwen4exp.context_length`) | 1,048,576 (`model_max_length`); 20 of 24 layers slide over 1024 tokens |
| what holds KV | 11 full-attention layers (the other 30 are recurrent, fixed state); QSA sparse attention reads the top 2048 keys a step | 8 full-attention visits a token (layers 5, 23 once; 11, 17 three times in the loop); 40 sliding visits in a fixed ring (~80 MB) |
| KV bytes a token | 10.9 KB, measured (pool 0.698 GiB holds 68,896 tokens at max_ctx 32768) | 16 KB, computed (8 visits x 8 KV heads x 128 x K+V, fp8) |
| KV at 32k / 64k / 128k / 1M | 0.33 / 0.67 / 1.33 / 10.6 GiB | 0.5 / 1.0 / 2.0 / 16 GiB |
| expert slots lost to a bigger window | none: the live service already has 0 slots ("slot cache on 0 layers from 0.56 GiB headroom"); its 13.5 tok/s is the no-cache floor | none either: no slot cache exists for inkling2 |
| largest window that loads, max_batch 1 | today's pool already holds 68.9k tokens, so 64k should plan with nothing given up; 128k needs about 0.65 GiB more (spec off frees 0.22 GiB of MTP head; the rest from graph headroom): to be measured | at 4096 the card had 0 GiB left for batched KV (it serves serially); 32k needs about 0.5 GiB: to be measured in the window |
| prefill and TTFT for a cold prompt | about 225 tok/s, flat 4k-32k: 64k about 4.9 min, 128k about 9.7 min | 66 tok/s at 778 tokens; long prompts measured in the window (the 4096-row chunks stream every expert once a chunk, so the rate should rise with prompt length) |

Prefix cache across Pi turns: both lanes resume from a cached prefix (phase C measured 88-92 percent of prompt tokens
cached for Qwen3.6 on the same radix design), so a later turn prefills only its new tokens: seconds, not minutes.
Only the first turn of a task, or a turn whose pages were evicted, pays the cold prefill above.

Keeping KV in host RAM or on SSD: not in the engine for live attention. `[kv_offload]` (crates/paddock-engine/src/kv_tier)
tiers prefix-cache pages to RAM/NVMe for resumes and is wired for qwen35 and granite only. If live KV were read from
the host each step (PCIe ~9.7 GB/s, SSD ~2 GB/s):
- Qwen 4 (sparse): about 2048 x 10.9 KB of selected keys plus the index plane, ~45 MB a step at 64k, ~90 MB at 128k:
  +5 / +10 ms a token over PCIe (13.5 to ~12.5 / ~12 tok/s), +25 / +45 ms from SSD (~10 / ~8 tok/s) if random reads hold up.
- Inkling (dense full attention): 1.0 GB a step at 64k, 2.0 GB at 128k: +110 / +220 ms over PCIe (5.6 to ~3.5 / ~2.5 tok/s);
  from SSD 0.5 / 1.0 s a token: not usable.

Recommendation:
- Why Pi has 32k: `homelab.paddock.contextLength = 32768` was chosen for Qwen3.6, where a longer window cost expert
  slots (14 a layer). Qwen 4 has no slots to protect: raise the window to 65536 (nixos-config contextLength, the
  gateway's context_window, Pi's `local` contextWindow), after one load test in a window; then try 131072 with spec
  off. Cost: a cold 64k first turn takes ~5 min to the first token; later turns resume.
- Host-RAM or SSD KV offload: not worth building now. Qwen 4's KV fits the card to ~128k and its sparse attention
  would make offload cheap if ever needed; Inkling's dense KV would cost 40-55 percent of its decode at 64-128k, and
  its bound is the 1.84 GB of experts a token, not KV.
- Inkling: keep it at the largest window the load test passes (32k expected); its PCIe-bound 5.6 tok/s, not the
  window, is the limit.

## Plan: Qwen 4 context ladder and the llama.cpp CPU-experts arm (night of 11 Dec; window opened by the coordinator)

Same runner, pack and GGUF as the live service (`/nix/store/dknq288k...-paddock-runner-0.1.23`,
`/nix/store/0alhi65f...-paddock-cuda-pack-0.1.23/lib/paddock/pd-cuda-sm86.so`,
`/var/lib/paddock-models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`); configs `~/paddock-runs/w/ctx/q4-N-spec{default,off}.toml`
equal the service's but for `max_ctx` (and `spec = "off"` in the fallback). Today's reference: decode 13.5 tok/s short,
prefill ~225 tok/s, 32k cold TTFT 144 s.

What can give at each size, read from the code: expert slots (already 0 on the live service, nothing to give);
speculation (the MTP head, 0.22 GiB with its KV, `spec = "off"`); KV in pinned host RAM is NOT available for qwen4exp
(`[kv_offload]` tiers prefix-cache pages for qwen35/granite only), so every size must fit its KV on the card.
Expected from 10.9 KB a token: 65536 fits as is; 131072 (1.33 GiB of KV) probably needs spec off; 262144 and up
(2.7 / 5.3 / 10.6 GiB) should be refused at load; the ladder records the runner's own numbers either way.

Per size N, in order 65536, 131072, 262144, 524288, 1048576 (stop after the first size refused with spec off):
1. coordinator, sudo: start the test unit (same pattern as today; Conflicts stops paddock.service):
   `sudo systemd-run --unit=q4ctx-N -p Conflicts=paddock.service -p User=lukas -p MemoryMax=26G -p MemorySwapMax=0 -E LD_LIBRARY_PATH=/run/opengl-driver/lib -E RUST_LOG=info /nix/store/dknq288kcvnqd3xgdrviwqbm101rygz6-paddock-runner-0.1.23/bin/paddock-runner --config /home/lukas/paddock-runs/w/ctx/q4-N-specdefault.toml --kernel-pack /nix/store/0alhi65fws0wnjyfw76mbm534pdc8q3z-paddock-cuda-pack-0.1.23/lib/paddock/pd-cuda-sm86.so`
   (plus today's ExecStopPost that restarts paddock.service). Faster alternative without sudo per size: the coordinator
   stops paddock.service once, the worker starts and stops each size itself as a user process in a 26G scope on the
   same address, refusing to start while paddock.service is active, and the coordinator starts paddock.service at the end.
2. worker (1 min): `journalctl -u q4ctx-N | grep -E "KV plan|WontFit|cannot serve|slot cache on|MTP head"`, nvidia-smi VRAM,
   `/healthz`, `/v1/models`. Refused: the coordinator restarts with `q4-N-specoff.toml`; refused again: record the
   runner's KV need and stop the ladder.
3. worker: `python3 -I bench/capbench/ctxladder.py --base http://192.168.10.113:11540 --size N --out ~/paddock-runs/w/ctx/out-N`:
   short decode; cold fills at 25 and 50 percent (TTFT, prefill tok/s); a full-window haystack with 5 passphrases asked
   one at a time (request 1 cold: TTFT at 100 percent and decode at a full context; 2-5 resume from the prefix cache:
   cached tokens, TTFT; recall 5/5); the same request repeated.
4. Pass mark: "workable" = loads, recall 5/5, decode at full fill within 20 percent of 13.5 tok/s (>= 10.8).

Minutes per size (cold prefill of 1.75 x N tokens at ~225 tok/s, plus load and decode): 65536 about 12; 131072 about 20;
262144 about 38; 524288 about 75; 1048576 about 145. A refusal costs about 2.

llama.cpp CPU-experts arm (stock nixpkgs llama.cpp v0.6.0, which has LLM_ARCH_QWEN4EXP), after the ladder:
L1 build, CUDA for sm_86 only (not in the binary cache: unfree): `NIXPKGS_ALLOW_UNFREE=1 nix build --impure --max-jobs 1 --cores 8 --expr 'with (builtins.getFlake "nixpkgs").legacyPackages.x86_64-linux; (llama-cpp.override { cudaSupport = true; }).overrideAttrs (o: { cmakeFlags = o.cmakeFlags ++ [ "-DCMAKE_CUDA_ARCHITECTURES=86" ]; })'`
   (25-35 min with 8 cores in the window; it can also run before the window at 1-2 cores under the 6 GiB memory
   watchdog, slower, and is stopped if the floor is reached).
L2 serve (unit or user process as above):
   `llama-server -m /var/lib/paddock-models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -ngl 99 --n-cpu-moe 41 -fa on -ctk q8_0 -ctv q8_0 -c N -np 1 -t 10 --jinja --metrics --host 192.168.10.113 --port 11540`
   (3 min; the GGUF's 19.8 GiB of experts are read from the mmap by the CPU).
L3 probe (`ink/probe.py`), then ctxladder at N = 32768 and up the same ladder (KV for the 11 attention layers in q8_0
   stays on the card; for sizes past the card, one run with `--no-kv-offload`, KV in RAM); 10-40 min a size.
L4 capbench once at the best workable size (`--think off`): 30-45 min.

## Reference only: llama.cpp with the experts on the CPU (11 Dec 19:19-21:22, stopped at the owner's request)

The owner's decision (relayed 19:58): Paddock, not llama.cpp; this arm was stopped and is not a candidate. Kept as a
measured reference for where Paddock can improve on this card. llama.cpp master 3118aeab (CUDA sm_86, built on acer),
the same Qwen 4 GGUF, `--n-cpu-moe 41 -fa on -ctk q8_0 -ctv q8_0 -np 1 -t 10`, same probe, ctxladder and decodefull.
(nixpkgs' llama.cpp v0.6.0 could not load this GGUF: unknown pre-tokenizer `qwen4`, and its qwen4exp expects the
Flash Next tensor `blk.0.hc_attn_down.weight`.) Raw rows: bench/capbench/results/llamacpp-reference-11dec/.

| size | VRAM | decode short / at full fill | prefill tok/s | TTFT 25 / 50 / 100 percent | recall | follow-up questions, exact repeat |
|---|---|---|---|---|---|---|
| 32768 | 3585 MiB | 24.2 / 24.2 | 411-425 | 20 / 38 / 77 s | 5/5 | resumed (1.5 s), repeat 0.17 s |
| 65536 | 4019 MiB | 24.2 / 23.9 | 408-425 | 38 / 77 / 160 s | 5/5 | resumed (1.6 s), repeat 0.18 s |
| 131072 | 4939 MiB | 23.6 / 22.3 | 400-424 | 77 / 155 / 327 s | 5/5 | resumed (1.7 s), repeat 0.20 s |
| 262144 | 6927 MiB | 24.5 / 21.5 | 384-421 | 155 / 322 / 683 s | 5/5 | resumed (1.8 s), repeat 0.25 s |
| 524288, KV in host RAM | 4709 MiB | 3.3 / 1.3 | 262-315 | 416 / 898 / 2004 s | 5/5 | resumed (3.6 s) |

Against Paddock on the same card and GGUF (this file's ladder): decode 13.5 / 10.8 at 58k, prefill ~220 tok/s,
largest window 58368, prefix reuse resumes once and never on an exact repeat. Leads for Paddock, not yet worked:
1. Expert compute: reading 19.8 GiB of experts over PCIe 3.0 (~0.66 GB a token) caps decode near 13 tok/s; the
   CPU computing the routed experts from DDR4 reached 24 tok/s here. A CPU expert path in Paddock's MoE layer is the
   largest single gain on this host.
2. VRAM: llama.cpp held the model plus 32k of KV in 3.6 GiB; Paddock uses about 7.3 GiB at 32k (resident planes,
   graph pools 0.75 GiB, checkpoint staging, the MTP head) and so caps the window at 58368. Halving the resident
   footprint is what lifts the window past 128k with the KV on the card.
3. Prefix cache for the hybrid recurrent layers: keep a recurrent-state checkpoint where a prompt can branch (not only
   at the end of the latest request), so follow-up questions and exact repeats resume.
