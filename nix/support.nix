{ pkgs }:
let
  manifest = builtins.fromJSON (builtins.readFile ../packs/pdfium/prebuilt.json);
  asset = builtins.head (builtins.filter (file: file.platform == "linux-x64") manifest.files);
in
{
  toolchain = pkgs.rust-bin.fromRustupToolchainFile ../rust-toolchain.toml;
  # The git dependencies' hashes, shared by the runner and the manager.
  cargoLock = {
    lockFile = ../Cargo.lock;
    outputHashes = {
      "rav1d-1.1.0" = "sha256-HTucSd0i+OVMHSBce6LoxjxpwaUSB0CaXan6Ik8qYQU=";
      "scriptor-crdt-0.1.0" = "sha256-zztBhts1nt3GL0+2hJQ1uJe+GioO6oxKE4ByLDRVT5I=";
      "truespar-siftx-0.1.0" = "sha256-ELVOece+gfmJ6R3Ug+mtM666Wy0YU99oih8KPCSu1iI=";
    };
  };
  nativeBuildInputs = with pkgs; [
    cmake
    pkg-config
    nasm
  ];
  pdfium = pkgs.fetchurl {
    inherit (asset) url sha256;
  };
}
