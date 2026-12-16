# qwen4exp prefill on an 8 GiB card: profile, ceiling and plan (handoff, 16 Dec 2026)

Branch `qwen4exp/prefill-staging`, on `asus/integration-b898c8d` (4745f1c). Host: asus, RTX 3070 8 GiB, PCIe 3.0 x16
(about 13.7 GB/s measured in rx), Qwen4-35B-A3B UD-Q4_K_M, the production config since nixos-config#1630: 8-slot expert
cache (`slot_cache = true`, `vram_gb = 0.65`), spec off, host K/V, max_ctx 131072. Decode is 18.6 tok/s after #1630;
long prompts are prefill-bound: the 32k needle takes 188 s to the first token, about 168 tok/s.

## Where prefill time goes

nsys, one cold prefill of 9277 tokens (`max_tokens` 1), deployed runner and pack, 16 Dec 18:17
(`~/paddock-runs/w/phaseA/pf/`, script `pf.sh`, captures `waves.nsys-rep` and `zerocopy.nsys-rep`):

| | waves (8-slot cache, deployed) | zero-copy (cache off) |
|---|---|---|
| wall / GPU kernel time | 54.5 s / 54.2 s | 52.2 s / 51.9 s |
| MoE gate/up | LIST `pd_kquant_moe_gate_up_kernel<1,0>` 28.7% (15.5 s) | `pd_kq_moe_mma` x3 33.6% (17.5 s) |
| MoE down | LIST `pd_kquant_moe_down_rows` 25.5% (13.8 s) | `pd_kquant_moe_down_tile` x2 37.9% (19.7 s) |
| wave mask (lists) | `pd_moe_wave_mask` 10.5% (5.7 s) | - |
| slot fill (bus copies) | `pd_moe_cache_fill` 6.2% (3.4 s) | - |
| QSA attention | `pd_q4x_qsa_attn_mma` 24.6% (13.3 s) | 25.7% (13.3 s) |
| everything else | about 4% | about 3% |

How the two paths work (`crates/paddock-engine/src/gpu_model/qwen4exp/forward.rs`):

- A prefill walks up to 4096 rows (`walk_rows`). At top-8 that is about 32768 routed rows per layer, so every one of the
  256 experts is touched in every walk.
- `kq_moe_routed` takes `kq_moe_routed_waves` when rows exceed the slots. That means 32 waves per layer at 8 slots.
  Each wave resolves and bulk-fills 8 experts into VRAM, masks the routing to them, and runs the LIST pair kernels.
- The LIST kernels re-unpack an expert's k-quant weights for every routed row.
- Cache off, the grouped and tensor-core kernels read the experts zero-copy over PCIe. E2 measured about 83 MB on the
  bus per prompt token, so each expert crosses the bus about 17 times per walk.

So zero-copy is bus-bound. Waves move each expert about once per walk (bus is 6% of the time), but are compute-bound in
the LIST kernels. Both land near 170-180 tok/s.

## Ceiling

- **Bus:** each expert once per 4096-token walk is 19.8 GiB, or 1.55 s at 13.7 GB/s. That alone allows about
  2600 tok/s.
- **MoE arithmetic:** about 4 TMAC per walk, well under a second on the card's int8 paths.
- **Attention:** QSA attention is a quarter of the time at 9k and grows with context. It is the real limit once MoE is
  fixed.
- **Estimate:** with the grouped kernels serving each wave from the slot planes, MoE should fall from about 35 s to
  roughly 5 s of the 54. Prefill would then be attention-bound: about 9277 / ~24 s, so 350-450 tok/s at 9k, less at
  32k. The 32k needle's TTFT would drop from about 188 s to roughly 80-100 s.

## Done on this branch: the wave mask (77e0c9a), measured

After this change (pf2, 16 Dec 18:49, the 77e0c9a sm_86 pack, same runner, config and 9277 tokens):

| | before (pf) | 77e0c9a (pf2) |
|---|---|---|
| wall | 54.51 s (170 tok/s) | 50.56 s (183 tok/s), -7.2% |
| GPU kernel time | 54.18 s | 50.17 s |
| `pd_moe_wave_mask` | 10.5%, 5.67 s (1.48 ms a call) | 0.5%, 0.24 s (63 us a call) |
| LIST gate/up + down | 54.2%, 29.4 s | 60.9%, 30.6 s |
| QSA attention | 24.6%, 13.3 s | 26.5%, 13.3 s |
| slot fill | 6.2%, 3.4 s | 6.7%, 3.4 s |

The GPU tests passed with that pack: `gguf_slot_cache_wave_block_matches_pair` (rel 1.62e-7, 1.74e-7, 1.44e-7, the
same values as the old pack) and `gguf_slot_cache_matches_uncached` (worst rel 0.213). Opened as paddock#77.

### Original notes

- **Change:** `pd_moe_wave_mask_kernel` (`packs/cuda/src/moe/offload.cuh`) built the wave's pair and token lists in a
  serial loop on thread 0, 1.5 ms per wave. It now uses a block-wide scan over blockDim-pair windows. The lists are the
  same, in the same order.
- **Expected:** about 5 of the 54 s, so prefill about 170 -> about 190 tok/s.
- **Status:** compiles for sm_86 in isolation (nvcc rc=0). The full pack is being built on acer (gcroot
  `paddock-pr-pack-77e0c9a`). The runner is unchanged, so the deployed runner loads the new pack.
- **Acceptance, one stop of at most 10 min with `PADDOCK_PACK` set to the new pack:**
  - `gguf_slot_cache_wave_block_matches_pair` and `gguf_slot_cache_matches_uncached` pass. The block test fails on any
    wrong or misordered list entry; its bound is rel 1e-5.
  - `~/paddock-runs/w/phaseA/pf/pf.sh` (waves case) against 54.5 s for the same 9277 tokens.

## Next: grouped kernels per wave (multi-day)

The goal is that the wave path keeps its once-per-walk bus cost but replaces the LIST pair kernels with the grouped
gate/up (`pd_kq_moe_mma`, or `pd_kquant_moe_gate_up_grp`) and the grouped down (`pd_kquant_moe_down_tile` /
`_grp`), run over the 8 slot planes with the wave's routing (`idx_wave`: slot id, or `absent` for pairs outside the
wave).

Two CUDA preconditions:

1. **`pd_moe_align_body` (`packs/cuda/src/attn/decode.cuh`) must skip `absent` pairs.**
   - Its histogram does `atomicAdd(&count[idx[p]], 1u)` with no bounds check, so an id at or past `n_expert` writes
     out of bounds today. Its scatter phase needs the same guard.
   - Every family that aligns (nvf4, f32_qkv, qwen4exp grouped) calls this body. Valid ids are unchanged; check the
     cost of the extra compare on the decode-width aligns.
   - Mapping absent pairs to a dummy expert instead does not work: each wave would then compute 31/32 of all pairs for
     nothing.
2. **The grouped down must accumulate into `d_mix` across waves.**
   - Today the tile and grouped downs write per-chunk partials (`d_dpart`), and `moe_part_fold_at` folds them into
     `d_mix` for one launch over all pairs.
   - With waves, each wave adds its experts' share to the same rows. So either the fold adds (and `d_mix` is zeroed
     once per layer, as the wave path does now), or a wave-level partial plane is folded once at the end.
   - Keep the fold order deterministic, as the existing wave path is: one writer per (token, column) per wave.

Rust side (`kq_moe_routed_waves`):

- Per wave, after resolve, fill and mask: run `moe_align` over `idx_wave` with `n_expert = slots` and the absent
  sentinel, quantize the block input once per layer (already done) and the act rows the grouped gate/up writes, then
  launch the grouped gate/up and down over `cc.gate/up/down` (slot planes, `n_expert = slots`).
- The scratch the grouped path uses (`d_msrow`, `d_msslot`, `d_bexp32`, `d_srow32`, `d_sslot32`, `d_dpart`) is sized
  for `walk_rows x n_active` rows already.
- The mask kernel's pair and token lists are then only needed by the LIST fallback.

Tests:

- The block test (`gguf_slot_cache_wave_block_matches_pair`) is the gate: same input, wave path against the pair
  kernels, rel < 1e-5. Grouped and pair kernels agree within reassociation (the existing grp kernels are documented as
  bit-identical to the pair kernel; verify the mma one).
- The end-to-end test (`gguf_slot_cache_matches_uncached`, rel < 3e-1, greedy kept) is the smoke test.

Measurement: `pf.sh` (9277 tokens) and `~/paddock-runs/w/phaseA/live1630/live.py` (the #1630 before/after: 476-token
decode and the 32k needle) for the live before/after.

Effort: CUDA guard plus fold change, Rust wiring, two pack rebuilds and three stops; days, not hours.

## Other open items from Phase A (nixos-config#1483, report in `docs/records/paddock/phaseA-2026-12-16/`)

- **The 80k exact repeat got 0 cached tokens** (16 Dec E1), while 64k and 130k repeats resumed at a 4096 boundary.
  Suspect: no origin was filed for the walk's cuts (`prefix.rs` `walk_starts`). Reproduce: a cold 80k alone, then
  its repeat.
- **Agent-run requests are counted as live:** llm-gateway never sets `x-paddock-origin: batch`, so agent-runs never use
  Paddock's low-priority prefix class. That fix belongs in llm-gateway.
- **Broken or missing metrics:** `paddock_kv_cache_usage_perc` reads 0 on this lane, and `paddock_prefix_state_*` is
  not exported.
- **nvfp4 K/V:** at most +3% decode. An A/B only if long-context decode matters.
- **CPU expert compute:** the only route past about 20 tok/s decode (llama.cpp did 24 here). A new platform feature
  and an owner decision.

## Not started: branch qwen4exp/grouped-waves

The grouped-per-wave work was stopped before any commit (16 Dec, 19:2x) to save usage. No branch was pushed. A local
worktree on asus, `~/paddock-runs/w/gw` (local branch `qwen4exp/grouped-waves` from 77e0c9a), holds uncommitted,
uncompiled edits that can be kept or discarded:

- `packs/cuda/src/attn/decode.cuh`: `pd_moe_align_body` skips ids at or past `n_expert` in its histogram and
  scatter (precondition 1).
- `packs/cuda/src/moe/kquant.cuh`: `pd_moe_part_fold_add_wave` (kernel and export), the masked fold that adds into
  `out` (precondition 2).
- `packs/cuda/src/abi.cuh`, `packs/cuda/src/exports.cuh`, `crates/paddock-kernels/src/abi.rs`: that kernel as table
  slot 1082 (`KERNEL_TABLE_SLOTS` 1067 -> 1068).

Not written yet: the engine wrapper for slot 1082 and the Rust wave branch. The intended shape was to extract
`kq_moe_routed`'s grouped body into `kq_moe_pairs(.., idx, n_expert, grp_ok, wave)`, with the three
`moe_part_fold_at` calls going through a fold that uses slot 1082 for a wave. `kq_moe_routed_waves` would then call
it per wave on the slot planes with `idx_wave`, behind a development switch, default off.
