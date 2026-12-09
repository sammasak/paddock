## Qwen4-35B-A3B on asus: compatibility, sync candidate, and the GPU window it needs (8 Dec, asus)

Worker on asus-b460m. All of this is CPU-side; no GPU work ran (see "Blocker" below). Raw files:
~/paddock-runs/w/q4/ on asus.

### Revisions and live state

| item | value |
|---|---|
| upstream truespar/paddock main | `91b9424fbb7c935b4b915852e71689346cc25de7` (3 commits past our merge base `a10f501`: 096789f "Qwen 4 35B-A3B ...", cc621b4 0.1.23, 91b9424 "Faster Qwen 4 on NVIDIA GPUs") |
| fork asus/biggest-moe | `a53fee8` (merge base with upstream `a10f501`) |
| sync candidate | `sync/upstream-0.1.23` = asus/biggest-moe + merge of truespar/main, head `ea40d8e13e4e0e6ee8591d5f77ebffb0da83d96c`; 301 files, +85347 -12215; one conflict, crates/paddock-engine/src/service.rs:1050 (upstream's `quiet.end(req)` and our `publish_model_counters`: both kept). Fork main untouched. |
| live service | paddock.service active, paddock-runner 0.1.21 (store path from the nixos-config pin), config Qwen3.6-35B-A3B UD-Q4_K_XL, max_batch 1, max_ctx 32768, vram_budget 7500, moe_offload on; 6903 of 8192 MiB VRAM in use, runner RSS 20.7 GB (19.4 GB page-locked experts), MemoryMax 26G |
| GPU | RTX 3070 8 GiB, driver 595.104.02, power limit 130 W |
| disk | / 46 percent before the download (257 GB free) |
| model | unsloth/Qwen4-35B-A3B-GGUF revision `252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c`, UD-Q4_K_M: shard 1 23664328800 bytes sha256 d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433, shard 2 11520258240 bytes sha256 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 (expected, from the LFS oids; local check: both shards downloaded 8 Dec 19:30 and their sha256 match) |

### GGUF headers (read with HTTP range requests before downloading)

UD-Q4_K_M shard 1: `general.architecture = qwen4exp`, 41 blocks (30 recurrent SSM + 11 full attention,
`full_attention_interval` 4, compressed attention with an indexer, top_k 2048), hidden 2048, 256 experts,
8 used, expert FFN 512, shared expert 512, hyper-connections 4, `nextn_predict_layers` 1 (the MTP block,
blk.40), PLE on layer 1 with ngram 3 x 8 heads. Tensor types: routed experts gate/up IQ4_XS (8 layers),
Q4_K (24), Q5_K (9); down Q5_K (33), Q6_K (8); no Q8_0 expert plane. Shared experts, attention, SSM and
hyper-connection planes Q8_0 (one layer Q5_K); indexer and PLE key/value BF16; token_embd Q5_K, output Q8_0.
Shard 2 is a single tensor, `per_layer_token_embd.weight` IQ4_NL, 11.52 GB, the same file in every quant.
Every UD quant has the same two-shard layout: UD-IQ4_XS 32.04 GB, UD-Q4_K_S 34.18, UD-Q4_K_M 35.18,
UD-Q4_K_XL 36.24, UD-IQ3_XXS 28.74.

Choice: UD-Q4_K_M. UD-Q4_K_XL is refused under `[moe_offload]` by the upstream loader (its routed down mixes
Q8_0 with k-quant gate/up: load_gguf.rs 346-349 at 91b9424, "a Q8_0 expert plane mixed with k-quant
gate/up is not served under [moe_offload] yet"), and offload is required on 8 GiB.

### Compatibility matrix (upstream 91b9424 as merged into the sync candidate)

| part | state | evidence |
|---|---|---|
| GGUF parsing, qwen4exp | supported upstream, needs validation on asus | crates/paddock-engine/src/gpu_model/qwen4exp/load_gguf.rs (+325 lines in 0.1.23); our fork's older qwen4exp loader (aimed at Qwen3.8 Flash Next) is replaced by the merge |
| Ampere sm_86 | supported | gpu/arch.rs:115 `gate((8, 6), "A6000")` is Validated; FP8 lanes are sm_89+ (gpu/moe_f8g.rs:23), so the FP8 build is out, as the issue says |
| quant types of UD-Q4_K_M | supported for host-mapped offload, needs validation | kq_seat (load_gguf.rs 309-372): k-quant seats host-mapped under offload; i-quant (IQ4_XS) needs the pack's `kquant_iq` marker (slot 539); Q8_0 experts mixed with k-quant refused (the reason for not taking UD-Q4_K_XL) |
| host-mapped experts + slot cache | supported, needs validation | the same seats, `KqSeat::Host` via `try_repack_kquant_host_mapped` |
| lazy PLE | supported, needs validation | load_gguf.rs 678-722: `per_layer_token_embd.weight` stays a host mmap, IQ4_NL among the decoded types |
| routed-expert disk tier (our T2 artifact) | missing for qwen4exp; refusal measured on asus | crates/paddock-runner/src/serving.rs:2918-2921 "[moe_offload] artifact: {arch} has no disk-backed expert path (qwen35 MoE files only)"; nothing in qwen4exp reads the artifact |
| chat template, tool calls | supported upstream, needs validation | runner chat_template/qwen4.rs; parsers.rs:112 qwen4exp uses the QwenXml dialect, 377 notes `<tool_call>` are control tokens in Qwen4 |
| GPU gates | exist upstream, owed | crates/paddock-engine/tests/gpu_qwen4exp_gguf.rs (greedy continuation, `QWEN38FN_GGUF=<shard 1>`), gpu_qwen4exp_forward/chunked/paged_ab/spec, gpu_qwen4_verify_exact |

### CPU gates on the sync candidate

All in the sync worktree on asus, `CARGO_BUILD_JOBS=1` beside the live service, the card hidden
(`CUDA_VISIBLE_DEVICES=-1`) so nothing touched it; logs ~/paddock-runs/w/q4/check.log and test.log.

| command | rc | wall s | result |
|---|---|---|---|
| `devenv shell -- cargo check -p paddock-engine -p paddock-runner --all-targets` | 0 | 152 | no errors, no warnings (a first run outside devenv failed only on the missing pdfium prebuilt, which the shell stages) |
| `devenv shell -- cargo test -p paddock-engine --lib qwen4 -- --test-threads=2` | 0 | | 2 passed, 0 failed (qwen4exp forward: moe_sorted_capacity_covers_every_group, multimodal layout_and_planes) |
| `devenv shell -- cargo test -p paddock-runner --lib -- --test-threads=2 --skip engine_elected_env_names_have_live_readers` | 0 | 597 (both) | 840 passed, 0 failed, 1 ignored; includes the 8 chat_template::qwen4 tests (tools_ride_the_effort_turn_and_keep_their_edges, ids_match_the_reference_encoder, plain_turn_matches_the_template, ...) |

| `devenv shell -- cargo build --release -p paddock-runner` | 0 | 901 | target/release/paddock-runner of ea40d8e, built beside the service (1 job) |
| that runner with `[moe_offload] artifact` on the Qwen4 UD-Q4_K_M shard 1, `CUDA_VISIBLE_DEVICES=-1`, loopback 11552 | 1 | under 1 | `server error error=engine startup: [moe_offload] artifact: qwen4exp has no disk-backed expert path (qwen35 MoE files only) - drop artifact to serve it host-mapped or resident`, logged after `loading model ... arch=qwen4exp`; no artifact file written; the card stayed at the service's 6903 MiB. The disk-tier row is answered: refused, fail-closed. |

Not run yet: the sm_86 pack of this tree (memory floor, see below) and every GPU gate.

### Blocker: the GPU steps need an owner-approved maintenance window

- The card: the live paddock.service holds 6903 of 8192 MiB. A second engine cannot fit beside it.
- Host RAM: the Qwen4 UD-Q4_K_M experts host-mapped are about 20 GB page-locked (shard 1 less its dense
  planes), and the live runner already holds 20.7 GB of the 32 GB. They cannot both run.
- The memory floor: the sm_86 CUDA pack of the sync tree has to be rebuilt (0.1.23 changes packs/cuda). One
  nvcc thread peaks at 4.1 GB, which takes MemAvailable under the 6 GiB floor beside the service (measured
  7 Dec on the same recipe), so that build also needs the service stopped.
- The issue says to ask for that window rather than stop production. This worker cannot stop the unit
  (polkit) and does not. Nothing on the card was touched.

Window plan (about 3 h, the service stopped and restarted by the monitor/owner, loopback only, one engine
at a time): (1) the sm_86 pack and the release runner from the sync candidate; (2) `QWEN38FN_GGUF=<shard 1>
PADDOCK_STRICT_GATES=1 PADDOCK_HEAVY_TESTS=1 PADDOCK_PACK=<pack> cargo test --release -p paddock-engine
--test gpu_qwen4exp_gguf -- --test-threads=1`; (3) the runner on 127.0.0.1:11551, max_batch 1, max_ctx 4096,
moe_offload on, no vision, no MTP: startup, 128- and 600-token greedy prompts, streaming, one tool-call round
trip; (4) the matched A/B with the same runner build and harness on Qwen3.6 UD-Q4_K_XL (speed.py at 128 and
600+ prompt tokens, 128 output tokens, 3 repeats each, cold and warm; TTFT, prefill and decode tok/s, VRAM and
watts, cgroup peak); (5) the five local-lane tasks n01-n05 (lane5.py) on each model; (6) the disk tier: done
above (refused). Then the service restarts as it was.

Decision, 8 Dec 19:3x (asked in the asus session, which did not say whose answer it was; verbatim): "Window next power-on (Recommended)".
So the GPU steps wait for that window; this is not an accepted terminal blocker, and the criterion stays unmet.

Recommendation today: none measured yet. Retain Qwen3.6 until the window runs.
