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
2. Owner decision taken 8 Dec: "Window next power-on". The window: about 3 h with paddock.service stopped (by the owner or the
   monitor; this worker cannot and does not stop it), then restarted unchanged.
3. In the window: the steps under "Window plan" in the comment above, one engine at a time, loopback only.
4. Post the measured table and the adopt/retain/fix recommendation here.
