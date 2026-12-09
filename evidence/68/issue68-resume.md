## Resume note (asus powers off at 21:00 CET, 8 Dec)

State when asus went down:
- Sync candidate `sync/upstream-0.1.23` pushed to the fork at `ea40d8e13e4e0e6ee8591d5f77ebffb0da83d96c` (merge, no rebase, no force; fork
  main untouched; nothing upstream). CPU gate: cargo check rc 0; qwen4 engine unit tests 2/2 and runner lib tests 840/840 pass.
- Model download: ~/paddock-runs/models/q4-35b/ on asus, resumable: `nohup ~/paddock-runs/w/q4/dl.sh >>
  ~/paddock-runs/w/q4/dl.log 2>&1 &` (wget -c, 25 MB/s cap, sha256 at the end against the LFS oids in
  ~/paddock-runs/w/q4/expected-sha.txt). State at shutdown: complete, both sha256 match (shard 1 d37d1909..., shard 2 419b9385...), 35.18 GB in ~/paddock-runs/models/q4-35b/.
- Nothing ran on the GPU; paddock.service was never stopped or changed.

To resume, in this order, on the next power-on:
1. Download: done (dl.log has both sha256 lines).
2. Decision taken 8 Dec in the asus session (answer "Window next power-on"; the session did not say whose answer it was). The window: about 3 h with paddock.service stopped (by the coordinator or the
   monitor; this worker cannot and does not stop it), then restarted unchanged.
3. In the window: `~/paddock-runs/w/q4/win/window.sh` on asus (copy in evidence/68/win/ on the fork branch
   evidence/68-qwen4). It refuses to start while paddock.service is active or the card holds 1 GiB or more,
   never stops or starts the service, and runs the phases pack, runner, gate, q4, q36, lane4, lane36, disk
   (one engine at a time, loopback 127.0.0.1:11551, a 26G memory scope like the service, max_batch 1;
   max_ctx 4096 for the bench, 16384 for the Pi lane tasks; vision and spec off). Each phase writes
   win/out/<phase>/ and a line to win/out/phases.txt. A phase can be run alone: `window.sh gate`.
   Dry check 8 Dec 19:48: it aborted with rc 2 because the service was active (as intended).
   The release runner of ea40d8e is already built (19:49 to 20:03, rc 0, ~/paddock-runs/w/t2/target/release),
   so the runner phase is a no-op rebuild, and the disk phase is answered (refused, see the comment). The
   window needs: pack, gate, q4, q36, lane4, lane36 (`window.sh pack gate q4 q36 lane4 lane36`).
4. Post the measured table and the adopt/retain/fix recommendation here.

Answers in the asus session, 8 Dec about 20:05, verbatim (the session did not say they were the owner's): on accepting the GPU-window blocker as terminal,
"Do not accept; keep goal open"; on a gh login on asus, "No, coordinator posts". So the goal stays open: the
next session runs the window (window.sh pack gate q4 q36 lane4 lane36) and posts the measured recommendation.

9 Dec: the window ran 07:36 to 09:36 (service stopped and started by the lenovo coordinator over the deploy user, restored and verified). The
measured result and recommendation are in issue68-comment-2.md (retain Qwen3.6; Qwen4 fix path). Nothing left
for a GPU window on this issue unless the fix path (dense_host for qwen4exp) is taken.
