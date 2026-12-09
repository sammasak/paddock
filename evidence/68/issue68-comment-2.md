## Measured on asus, GPU window 9 Dec 07:36 to 09:36: recommendation RETAIN Qwen3.6 (Qwen4 needs a fix to compete)

Window: the lenovo coordinator stopped paddock.service over the deploy user (its record: 07:45; this worker
saw the unit inactive and the card at 9 MiB at 07:36:19) and started it again at 09:36; the answers in the
asus session were the coordinator's, not the owner's. afterwards it matched the recorded state exactly (runner 824ngk5q, config m1069kjf, pack
czsl7xaq, enabled, running) and answered: `/v1/models` lists Qwen3.6-35B-A3B-UD-Q4_K_XL, a chat request 200
"Hello!" in 0.74 s, `/healthz` 200. One engine on the card at a time, loopback 127.0.0.1:11551, each runner in a
`systemd-run --user --scope -p MemoryMax=26G -p MemorySwapMax=0` like the service, power limit 130 W unchanged.
Raw logs: branch evidence/68-qwen4, evidence/68/window-9dec/.

### Revisions

| item | value |
|---|---|
| runner (both models) | release build of `fix/q4x-family-without-nvf4` 99474a66a2dc29218ef7bc6e4f1f6b468d75a48f = sync candidate ea40d8e (asus/biggest-moe a53fee8 + truespar 91b9424) + the fix below; the Qwen3.6 bench phase ran on ea40d8e, before the fix, which touches only qwen4exp |
| CUDA pack | `nix build .#paddock-cuda-sm86` of ea40d8e: /nix/store/gd9cafn55633607w41pcwn8wf6pb5lap-paddock-cuda-pack-0.1.23, 797 s, rc 0 |
| Qwen4 | unsloth/Qwen4-35B-A3B-GGUF @252c8a4e, UD-Q4_K_M, 2 shards, sha256 matched |
| Qwen3.6 | Qwen3.6-35B-A3B-UD-Q4_K_XL, the file the service serves |
| config (bench) | max_batch 1, max_ctx 4096, vram_budget 7500, prefill_chunk_rows 1024, `[moe_offload] enabled`, vision false, spec off; lane and four-agent runs the same at max_ctx 32768 |
| driver | 595.104.02, RTX 3070 8 GiB |

### Fix needed first (fork only, not upstream)

On the sm_86 pack every Qwen4 GGUF load failed: `kernel pack has no qwen4exp family (slots 506-516) -
rebuild packs/cuda`. Cause: `has_qwen4exp_ops()` (gpu/qwen4exp.rs) required `q4x_moe_gu_swiglu`, slot 516, the
NVFP4 MoE kernel that exports.cuh only builds under `PD_BS_HOST` (Blackwell), while only the NVFP4 expert seat
(forward/moe_layer.rs `ExpertSeats::Nvf4`) calls it. Fix 99474a6 on `fix/q4x-family-without-nvf4` (+6 -1): drop
it from the family check; the NVFP4 seat in load.rs now refuses at load without it. fmt clean, build rc 0. This
is an upstream defect for every non-Blackwell GGUF user; it stays a fork draft for the owner to decide.

### Upstream GPU gate (`gpu_qwen4exp_gguf`, `PADDOCK_STRICT_GATES=1 PADDOCK_HEAVY_TESTS=1`, Qwen4 shard 1)

Before the fix: 3 passed, 6 failed (the family refusal). After: 5 passed, 4 failed, 110 s.
- passed: `gguf_greedy_continuation` (load 24.2 s, 19.8 GiB experts host-mapped, slot cache on 0 layers, 0.75 GiB
  headroom; greedy " Paris. The capital of Spain is Madrid. The capital of Germany is Berlin. The capital of
  Italy is Rome. The capital of the United Kingdom is London."; decode-only 14.6 tok/s), `gguf_incremental_matches_prefill`,
  `gguf_dump_prefill`, `gguf_l0_outproj_check`, and `gguf_q8_dense_lanes_match` lanes up to its tensor lookup.
- failed, test assumptions from Qwen3.8 Flash Next: `gguf_kq_dense_lanes_match` and `gguf_kq_dense_tile_matches_dp4a`
  ("blk.0.ssm_out.weight: not k-quant": it is Q8_0 here), `gguf_q8_dense_lanes_match`
  (`NoSuchTensor("blk.0.hc_attn_down.weight")`: this file has `hc_attn_down_inject`).
- failed, VRAM: `gguf_prefix_cache_resumes_and_matches_cold` asks for max_batch 2 at 4096: `WontFit(... needs
  0.53 GiB of KV ..., only 0.06 GiB fits ...)`, a clean refusal.
- skipped: `gguf_teacher_forced_agreement` (no `QWEN38FN_GGUF_TOP10` reference). So there is no teacher-forced
  numerical comparison against a reference; correctness evidence is the coherent greedy text, incremental =
  prefill, identical correct outputs below, and the task results.

### Matched single-session bench (same runner, harness and config; 3 repeats each, greedy, 128 output tokens)

| | Qwen4 UD-Q4_K_M | Qwen3.6 UD-Q4_K_XL |
|---|---|---|
| startup (to admin socket) | 26 s | 22 s |
| expert slot cache | none: "slot cache on 0 layers from 0.59 GiB headroom" | 1.62 GiB, 18 slots a layer |
| decode tok/s, 128-token prompt | 14.62 / 14.67 / 14.67 | 22.85 / 22.85 / 22.89 |
| decode tok/s, 600-token prompt | 14.54 / 14.54 / 14.54 | 23.32 / 23.25 / 23.31 |
| TTFT, 128 / 600 tokens | 1.65 s / 3.73 s | 1.72 s / 3.03 s |
| prefill tok/s, 600 tokens | 161 | 198 |
| output text | identical in all 12 runs of both models: the first 40 primes, correct (checked, digest 215d76ad24cd1109) | same |
| tool-call round trip (get_weather) | pass: `tool_calls` with `{"city":"Stockholm"}`, then "-3°C with snow" | pass |
| peak VRAM / power | 7235 MiB / 95 W | 6943 MiB / 114 W |
| runner VmHWM / VmRSS | 30.4 GB / 29.6 GB (19.8 GiB page-locked experts + PLE pages) | 29.9 GB / 20.8 GB |

### Real Pi work (Pi 1.2.0, thinking off, contextWindow 32768, loopback; local-lane gate items 1 to 4, reviewer none)

Five lane tasks n01-n05 (nixos-config #807 draft), one at a time; tokens from the runner's own /metrics deltas:

| | Qwen4 | Qwen3.6 |
|---|---|---|
| passed | 5/5 | 5/5 |
| passed on the first attempt | 5/5 | 4/5 (n04 first failed the nixfmt lint) |
| Pi seconds, total | 1008 | 1182 |
| prompt / output tokens, total | 992169 / 8566 | 1476025 / 11321 |

A first lane run at contextWindow 16384 failed for both models alike (Pi capped its first call at 1 token: the
lane prompt is 11.8k tokens), so it was rerun at 32768, the production setting; both raw runs are kept.

Four real Pi agents at once (the phase C harness, max_batch 1, the same four fixture tasks):

| | Qwen4 | Qwen3.6 |
|---|---|---|
| tasks correct | 4/4 (a1-a3 tests pass, a4 answer right, line numbers close) | 4/4 (a4 line numbers off by 2-3) |
| total output tok/s | 8.27 | 16.49 (production run 2 Dec: 16.64) |
| TTFT median / max | 50.9 s / 91.7 s | 16.4 s / 74.3 s |
| decode tok/s per request, median | 15.1 | 22.5 |
| prefix cache hits / prompt tokens | 27392 / 51848 (53 percent) | 77152 / 87219 (88 percent) |
| peak VRAM / power / MemAvailable min | 7249 MiB / 100 W / 8254 MiB | 6945 MiB / 120 W / 9557 MiB |

### Compatibility, now measured

sm_86: runs (with the fix). Quant UD-Q4_K_M: loads and serves host-mapped. PLE: served from the mmap (no
large resident allocation; RSS grows with touched pages). Host-mapped experts: yes, but no VRAM is left for
the slot cache. SSD tier: refused at startup for qwen4exp (measured 8 Dec). Chat template and tool calls:
work through the OpenAI API and in Pi. Batch 2 at 4096: WontFit, refused cleanly.

### Recommendation

Retain Qwen3.6-35B-A3B on asus. Qwen4-35B-A3B clears the #874 minimum candidate gate (at least 10 decode tok/s
single session: 14.6; at least as many lane tasks as the baseline: 5/5, and 5/5 first try against 4/5) and uses
about a third fewer tokens per task, but it is 37 percent slower single-stream and half the four-agent
throughput (8.3 against 16.5 tok/s, TTFT median 51 s against 16 s). The cause is measured: its resident dense
part leaves no VRAM for the expert slot cache on an 8 GiB card, so every routed expert crosses PCIe each token.

Fix path, if Qwen4's task quality is wanted: (1) land 99474a6 (without it no Qwen4 GGUF loads on sm_86);
(2) win VRAM for a slot cache: keep dense planes in host memory for qwen4exp as `dense_host` does for qwen35
(token_embd Q5_K, output Q8_0), and measure decode again; (3) a qwen4exp routed-expert disk/host tier is
missing (refused today) and would be a new port, not a small fix. Re-evaluate when (2) gives at least the
baseline's 22 tok/s. No pin, config or gateway change proposed now; no production change was made.
