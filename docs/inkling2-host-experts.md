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
