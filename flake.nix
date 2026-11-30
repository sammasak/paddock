{
  description = "Paddock, paddock-runner and the CUDA kernel pack";
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/6774f7bc253789b113a4f39285dc0fa100abeacc";
    rust-overlay = {
      url = "github:oxalica/rust-overlay/b88764907c1b2de6c0e206d8d9d9634d91c81334";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };
  outputs =
    {
      self,
      nixpkgs,
      rust-overlay,
    }:
    let
      # x86_64-linux is the supported and tested system. pdfium's prebuilt manifest
      # and both build scripts also cover aarch64-linux, but it is not declared here:
      # untested.
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        overlays = [ rust-overlay.overlays.default ];
        config.allowUnfree = true;
      };
      inherit (pkgs) lib;
      version = (lib.importTOML ./Cargo.toml).workspace.package.version;
      # The Nix files do not affect the build; leaving them out keeps the source
      # hash, and so the packages, unchanged by edits to them.
      source = lib.cleanSourceWith {
        src = self;
        name = "paddock-source";
        filter =
          path: _:
          let
            relative = lib.removePrefix "${self}/" path;
          in
          !(builtins.elem relative [
            "flake.nix"
            "flake.lock"
            "nix"
          ])
          && !(lib.hasPrefix "nix/" relative);
      };
      support = import ./nix/support.nix { inherit pkgs; };
      cudaPackages = import ./nix/cuda-packages.nix { inherit pkgs; };
      rustPlatform = pkgs.makeRustPlatform {
        cargo = support.toolchain;
        rustc = support.toolchain;
      };
      # The runner is CPU-only and needs no CUDA toolkit; the CUDA kernel pack is a
      # separate output loaded at runtime over a C ABI, so each builds on its own.
      runner = pkgs.callPackage ./nix/runner.nix {
        inherit rustPlatform support version;
        src = source;
      };
      studio = pkgs.callPackage ./nix/studio.nix {
        inherit version;
        src = source;
      };
      manager = pkgs.callPackage ./nix/manager.nix {
        inherit
          rustPlatform
          support
          studio
          version
          ;
        src = source;
      };
      # Other architectures: cudaPack.override { cudaArches = [ "120" ]; }
      cudaPack = pkgs.callPackage ./nix/cuda-pack.nix {
        inherit cudaPackages version;
        src = source;
      };
    in
    {
      packages.${system} = {
        default = manager;
        paddock = manager;
        paddock-runner = runner;
        paddock-cuda-pack = cudaPack;
      };
      formatter.${system} = pkgs.nixfmt-tree;
    };
}
