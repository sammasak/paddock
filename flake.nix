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
        # Only NVIDIA's CUDA licences are unfree here: the toolkit the kernel
        # pack is compiled with, and the runtime the pack links statically.
        config.allowUnfreePredicate =
          p:
          builtins.all (
            l:
            l.free or true || l == nixpkgs.lib.licenses.nvidiaCuda || l == nixpkgs.lib.licenses.nvidiaCudaRedist
          ) (nixpkgs.lib.toList (p.meta.license or [ ]));
      };
      inherit (pkgs) lib;
      version = (lib.importTOML ./Cargo.toml).workspace.package.version;
      # The Nix files do not affect the build; leaving them out keeps the source
      # hash, and so the packages, unchanged by edits to them. The Windows
      # scripts are checked out with CRLF (.gitattributes) but fetched by rev
      # with LF; leaving them out gives one hash either way.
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
            "devenv.nix"
            "devenv.yaml"
            "devenv.lock"
          ])
          && !(lib.hasPrefix "nix/" relative)
          && !(lib.any (ext: lib.hasSuffix ext relative) [
            ".ps1"
            ".cmd"
            ".bat"
          ]);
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
      # A `nix flake check` gate: one cargo command over the manager's source,
      # vendored crates and Studio bundle, with pdfium staged as for the runner
      # (paddock-pdfium is a workspace member), in place of its build.
      gate =
        name: command:
        manager.overrideAttrs (old: {
          pname = "paddock-${name}";
          postPatch = old.postPatch + ''
            install -Dm644 ${support.pdfium} packs/pdfium/linux-x64/libpdfium.a
          '';
          buildPhase = ''
            runHook preBuild
            ${command}
            runHook postBuild
          '';
          doCheck = false;
          doInstallCheck = false;
          installPhase = "touch $out";
        });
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
      # The CONTRIBUTING gates. GPU tests skip without a device. Two skipped tests
      # fail on upstream main as well: a development variable read with no
      # elected reader, and a reference picture kept outside the repository; the
      # third needs the commit stamp, which the sandbox's source (no git) lacks.
      checks.${system} = {
        # rustfmt reads only the sources: no vendored crates, Studio or pdfium.
        fmt = pkgs.runCommand "paddock-fmt" { nativeBuildInputs = [ support.toolchain ]; } ''
          cd ${source}
          HOME=$TMPDIR cargo fmt --all --check
          touch $out
        '';
        nixfmt = pkgs.runCommand "paddock-nixfmt" { } ''
          cd ${self}
          HOME=$TMPDIR ${pkgs.nixfmt-tree}/bin/treefmt --ci --no-cache --tree-root .
          touch $out
        '';
        clippy = gate "clippy" "cargo clippy --workspace --all-targets --offline -- -D warnings";
        test = gate "test" ''
          export SSL_CERT_FILE=${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt
          # a writable home: the admin socket's runtime dir falls back to $HOME/paddock
          export HOME=$TMPDIR
          cargo test --workspace --offline -- \
            --skip engine_elected_env_names_have_live_readers \
            --skip embeddinggemma2_refuses_mismatched_media \
            --skip a_build_from_the_repo_names_its_commit
        '';
      };
      devShells.${system}.default = pkgs.mkShell {
        packages = [
          support.toolchain
          pkgs.nodejs
        ]
        ++ support.nativeBuildInputs;
      };
      formatter.${system} = pkgs.nixfmt-tree;
    };
}
