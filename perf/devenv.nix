# The perf:* tasks (perf/paddock_perf.py): the bench client, perf plus inferno for CPU flamegraphs, Nsight for the
# GPU. devenv.nix imports this module; everything perf adds to the shell lives here.
{ pkgs, ... }:
let
  cuda = import ../nix/cuda-packages.nix { inherit pkgs; };
  perf = "python3 perf/paddock_perf.py";
in
{
  packages = [
    pkgs.python3
    pkgs.ruff
    pkgs.perf
    pkgs.inferno
    pkgs.cargo-flamegraph
    cuda.nsight_systems
    cuda.nsight_compute
  ];

  # One JSON record per bench run in perf/runs (PADDOCK_ENDPOINT, PADDOCK_BENCH_* select the target and sizes), a
  # regression diff, and CPU/GPU profiles; `perf:gpu` and `perf:ncu` run PADDOCK_PROFILE_CMD on a free GPU,
  # `perf:cpu` samples the serving runner's PID. `devenv tasks run` reports any failure as 1; run the script directly
  # where compare's exit 2 (not comparable) must stay distinct from 1.
  tasks = {
    "perf:bench".exec = "${perf} bench";
    "perf:compare".exec = ''${perf} compare "$PADDOCK_BENCH_BASE" "$PADDOCK_BENCH_NEW"'';
    "perf:cpu".exec = "${perf} cpu";
    "perf:gpu".exec = "${perf} gpu";
    "perf:ncu".exec = "${perf} ncu";
    "perf:lint".exec = "ruff check perf && ruff format --check --line-length 120 perf";
    "perf:test".exec = "python3 -m unittest discover -s perf";
  };
}
