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
