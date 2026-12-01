{ pkgs, ... }:
let
  # The flake's toolchain (rust-toolchain.toml) and native build inputs.
  support = import ./nix/support.nix { inherit pkgs; };
in
{
  packages = [
    support.toolchain
    pkgs.nodejs
  ]
  ++ support.nativeBuildInputs;

  # CONTRIBUTING's checks, the kernel pack (through the flake: the shell has no
  # CUDA toolkit) and the pdfium prebuilt.
  tasks = {
    "paddock:fmt".exec = "cargo fmt --all --check";
    "paddock:clippy".exec = "cargo clippy --workspace --all-targets";
    "paddock:test".exec = "cargo test --workspace";
    "paddock:studio".exec = "cd studio && npm ci && npm run build && npm test";
    "paddock:pack".exec = "nix build .#paddock-cuda-pack";
    "paddock:pdfium".exec = "bash packs/pdfium/fetch.sh";
  };
}
