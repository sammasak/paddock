# Review rubric for fork pull requests

Every review of a `sammasak/paddock` pull request follows this rubric
(paddock#22, in force from 27 November 2026). The reviewer is not the author
and states each numbered line in the review comment.

This file is fork-only. It is never carried on a track or
upstream-candidate branch, and never proposed to `truespar/paddock`.

1. **Track and position.** One of: `track 1 T1-n`, `track 2 T2-n`,
   `upstream-candidate <branch>`, `supporting`, `homelab-only`. The base
   branch is the one the branch model names: T1-1 and T2-1 against `main`;
   each later stack PR against the branch below it; integration work against
   `asus/biggest-moe`. Track 1 is tracked in #32, track 2 in #33.
2. **Upstream idiom.** Name the nearest upstream module the change follows
   and say whether it fits:
   - typed config through the runner's `[section]` and one `OnceLock` armed
     by the runner, as `set_moe_offload` in
     `crates/paddock-engine/src/gpu/moe_cache.rs`;
   - development switches only through `paddock_models::dev_var!`
     (`crates/paddock-models/src/hardening.rs`);
   - budgets, not knobs: the engine elects;
   - refusals at startup that name the key; no warn-and-continue;
   - `expect` names its invariant;
   - every `unsafe` has a `// SAFETY:` invariant;
   - no new `set_var`.
3. **Data model.** Illegal states are unrepresentable (an enum over flag plus
   option combinations). Parse at the edge, not deep in the engine.
4. **No homelab content on track and candidate branches.** No host names,
   paths, power caps, links to `sammasak/nixos-config` or devenv-platform,
   `docs/` progress notes, or `PADDOCK_*` recipes. One change per PR.
   Upstream subject style (`area: ...`, as in `CONTRIBUTING.md`) on track
   branches.
5. **Tests at the right level.** CPU unit tests for logic, with fakes at the
   seam (`SlotCopier`, `ExpertRecordSource` on the track 2 stack); GPU gates
   for device paths, run on asus with `PADDOCK_STRICT_GATES=1`. A bug fix
   carries a test that fails without it.
6. **Evidence.** CPU gate output for the exact head: `cargo fmt --all
   --check`, `cargo clippy --workspace --all-targets`, and the touched
   crates' tests. Measured numbers (GPU, driver, model, config, before and
   after) are required for serving-path, kernel and planner changes, and not
   required for docs, Nix, config parsing or tests. Missing output is
   unknown, never a pass.
7. **Size.** Within the stack row's target in the tracking issue (#33 R5:
   about 1,100 lines, reviewable in one sitting), or split.
8. **Last lines, exactly:**

   ```
   Grade: N/10 (head <sha>)
   upstream-ready: yes/no, because <reason>
   ```

A head merges on the fork at an independent 9/10 on that exact head with its
narrow gate green. `upstream-ready: yes` is evidence for the owner, not a
decision to open anything on `truespar/paddock`.
