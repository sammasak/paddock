{ pkgs, ... }:
let
  # The flake's toolchain (rust-toolchain.toml) and native build inputs.
  support = import ./nix/support.nix { inherit pkgs; };
  cuda = import ./nix/cuda-packages.nix { inherit pkgs; };
  perf = "python3 perf/paddock_perf.py";
in
{
  packages = [
    support.toolchain
    pkgs.nodejs
    # perf/paddock_perf.py: the bench client, perf plus inferno for CPU flamegraphs, Nsight for the GPU.
    pkgs.python3
    pkgs.ruff
    pkgs.perf
    pkgs.inferno
    pkgs.cargo-flamegraph
    cuda.nsight_systems
    cuda.nsight_compute
  ]
  ++ support.nativeBuildInputs;

  # NixOS keeps the GPU driver's libraries here; without them GPU tests skip.
  env.LD_LIBRARY_PATH = "/run/opengl-driver/lib";

  # paddock-pdfium's build needs the pdfium prebuilt; the flake's pinned copy.
  enterShell = ''
    [ -f packs/pdfium/linux-x64/libpdfium.a ] ||
      install -Dm644 ${support.pdfium} packs/pdfium/linux-x64/libpdfium.a
  '';

  # CONTRIBUTING's checks as `nix flake check` runs them, the kernel pack
  # (through the flake: the shell has no CUDA toolkit) and the pdfium fetch.
  tasks = {
    "paddock:fmt".exec = "cargo fmt --all --check";
    "paddock:clippy".exec = "cargo clippy --workspace --all-targets -- -D warnings";
    "paddock:test".exec = ''
      cargo test --workspace -- \
        --skip engine_elected_env_names_have_live_readers \
        --skip embeddinggemma2_refuses_mismatched_media
    '';
    "paddock:studio".exec = "cd studio && npm ci && npm run build && npm test";
    "paddock:pack".exec = "nix build .#paddock-cuda-pack";
    "paddock:pdfium".exec = "bash packs/pdfium/fetch.sh";
    # Performance: one JSON record per bench run in perf/runs (PADDOCK_ENDPOINT, PADDOCK_BENCH_* select the
    # target and sizes), a regression diff, and CPU/GPU profiles; `perf:gpu` and `perf:ncu` run
    # PADDOCK_PROFILE_CMD on a free GPU, `perf:cpu` samples the serving runner's PID. `devenv tasks run` reports
    # any failure as 1; run the script directly where compare's exit 2 (not comparable) must stay distinct from 1.
    "perf:bench".exec = "${perf} bench";
    "perf:compare".exec = ''${perf} compare "$PADDOCK_BENCH_BASE" "$PADDOCK_BENCH_NEW"'';
    "perf:cpu".exec = "${perf} cpu";
    "perf:gpu".exec = "${perf} gpu";
    "perf:ncu".exec = "${perf} ncu";
    "perf:lint".exec = "ruff check perf && ruff format --check --line-length 120 perf";
    "perf:test".exec = "python3 -m unittest discover -s perf";
  };
}
