# The fork's layer stack

sammasak/paddock carries its changes to truespar/paddock as a stack of long-lived layer branches. Each layer is its
base layer plus one topic. The deploy branch sits at the top layer's tip and nixos-config pins it. Design and
catch-up plan: sammasak/paddock#65. `fork/layers` is the machine-readable form of the table below, and
`fork:check-layer` (`fork/check_layer.py`) checks a branch against it.

## Layers

| L | Branch | Base | Purpose | Belongs here | Does not belong here |
|---|---|---|---|---|---|
| L0 | `upstream/main-mirror` | truespar `main` | Upstream, fast-forward only | Nothing of ours | Any commit of ours |
| L1 | `upstream/nix` | L0 | Nix flake and packages (#44), the fork PR review rubric (#67) | `flake.*`, `nix/*`, the README's Nix section, `.gitignore`, `.github/REVIEW_RUBRIC.md` | Engine code, dev shell, host config |
| L2 | `upstream/devenv-v2` | L1 | Dev shell (#59) and the stack's own tooling | `devenv.*`, its README paragraph and flake source filter, `fork/*`, `docs/fork/*` | perf tooling (L2b), code |
| L2b | `stack/2b-perf` | L2 | `perf:*` bench, compare and profiles | `perf/*` (its own devenv module `perf/devenv.nix`), one import line in `devenv.nix`, the Nsight unfree permits in `devenv.yaml` | Engine changes, bench records |
| L3 | `stack/3-fixes` | L2b | Small engine fixes, each an upstream candidate | Surgical edits under `crates/*`, `packs/cuda/src/moe/offload.cuh`, with their tests | Features, config, docs |
| L4 | `stack/4-serving` | L3 | Serving: TTFT metrics, shared checkpoints, over-window refusals, `[prefix_resume]`, slot-cache planning | The paths listed for L4 in `fork/layers` | Model-family internals (L5), SSD (S) |
| L5 | `stack/5-hostkv` | L4 | Qwen 4 host K/V planes under `[kv_offload]`, the `[moe_offload] slot_cache` key | `qwen4exp/*`, `gpu/qwen4exp.rs`, `kv_plan.rs`, `tests/gpu_qwen4exp_*`, runner `config.rs` | Host constants (they become config keys) |
| L6 | `stack/6-asus` | L5 | Empty by design | Nothing: asus values are nixos-config keys and experiment arms | asus tomls, scripts, lab notes |
| S | `pool/cli-08d03546f2b7ede8` | L3 | SSD-backed MoE experts (#66), held, off the deploy chain | The SSD paths in `fork/layers` | Anything the deploy needs |
| D | `asus/integration-<L6 tip>` | L6 | What nixos-config pins | Merges from the top layer only | Any direct commit |

Fork `main` is not a layer: it cannot fast-forward to upstream and must not be force-pushed.

## Where a new change goes

1. An engine bug fix: L3, one commit with its test, then an upstream candidate.
2. Nix packaging or the flake: L1.
3. The dev shell, devenv tasks, this stack's tooling: L2.
4. Bench, compare, profiling: L2b.
5. Serving behaviour (scheduler, metrics, prefix cache, refusals): L4.
6. Qwen 4 host K/V and the slot cache switch: L5.
7. An asus value (budget, margin, model, arm): a config key in the owning layer, its value in nixos-config. L6 stays
   empty.
8. SSD expert backing: S.

Branch from that layer, not from the deploy branch, and run `FORK_BASE=<that layer's branch> devenv tasks run
fork:check-layer` on the branch before every push: it checks HEAD (or `FORK_HEAD`) as that layer.

## Integration rules (#65)

1. **Each change has one home layer.** New work branches from its layer, not from the deploy branch. The deploy
   branch only receives merges from the top layer and is never committed to directly.
2. **Prefer new files to edits.** Our Nix, devenv, perf and asus config go in files upstream doesn't have. Edits to
   upstream files are only the engine fixes in L3, kept surgical.
3. **Shrink L3 by upstreaming.** Each L3 fix is a squash copy on L0 for an owner-approved upstream PR. Once upstream
   has it, the next re-stack drops it from L3.
4. **Re-stack on every upstream release tag** (about weekly): merge upstream into L0, then each layer into the one
   above, in order. Conflicts land in the layer that owns them.
5. **Delta metric per re-stack:** files and lines vs upstream for each layer, posted on #65. A hot-file count above
   about 9, or a growing L3, is the signal to upstream or rework.
6. **Gate:** the GPU correctness tests plus `perf:bench` against the last receipt, then the nixos-config pin PR with
   a live reading. Rollback is the previous pin.

Mechanics: a layer branch moves only by `git merge` of the layer below or by new commits. Never rebase, never
force-push. Every merge is tried first with `git merge-tree --write-tree`, and the pushed tree equals the trial tree
plus that layer's own resolution. Upstream submissions are squash copies onto L0 (`upstream-<layer>-squash`), never
merged back; the L2 squash copy leaves out `fork/` and `docs/fork/`.

## Re-stack on an upstream release

1. Fast-forward `upstream/main-mirror` to the release; check `git merge-base --is-ancestor <old tip> <release>`.
2. For each layer in order (L1, L2, L2b, L3, L4, L5, L6, then S on L3): trial
   `git merge-tree --write-tree <layer> <layer below>`, merge, resolve conflicts only in files the layer owns, run
   `fork:check-layer` and the layer's gates (`fmt`, `clippy`, CPU tests on acer; GPU tests on asus), push.
3. Point a new `asus/integration-<L6 tip>` at the top, and open the nixos-config pin PR with the before/after
   readings. Old deploy branches stay as they are.
4. Post the delta metric on #65.

## Delta metric and budget

Per re-stack, for each layer: `fork:check-layer` (files and lines against its base, conflicted files against the
mirror) and `git diff --shortstat upstream/main-mirror...<D>`. Hot files are upstream's release file list
intersected with our delta. Budget: at most 2 conflicted files per upstream release, D at most 50 files and 7k
lines, at most 10 hot files. Over budget is the next cleanup item.

## Archived branches

Kept, never moved or deleted, no longer built on: `asus/integration-b898c8d` (deployed until the stack's first pin),
`asus/biggest-moe`, `fix/q4x-family-without-nvf4`, `pool/*` other than S, `upstream/moe-ssd-*`.
