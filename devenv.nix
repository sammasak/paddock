{ pkgs, ... }:
let
  # The flake's toolchain (rust-toolchain.toml) and native build inputs.
  support = import ./nix/support.nix { inherit pkgs; };
  # NixOS keeps the GPU driver's libraries here; without them GPU tests skip.
  # Prepended once to the caller's own LD_LIBRARY_PATH, never replacing it.
  driverLibs = ''
    case ":''${LD_LIBRARY_PATH:-}:" in
      *:/run/opengl-driver/lib:*) ;;
      *) export LD_LIBRARY_PATH=/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} ;;
    esac
  '';
in
{
  packages = [
    support.toolchain
    pkgs.nodejs
  ]
  ++ support.nativeBuildInputs;

  # paddock-pdfium's build needs the pdfium prebuilt; the flake's pinned copy.
  enterShell = driverLibs + ''
    [ -f packs/pdfium/linux-x64/libpdfium.a ] ||
      install -Dm644 ${support.pdfium} packs/pdfium/linux-x64/libpdfium.a
  '';

  # CONTRIBUTING's checks as `nix flake check` runs them, the kernel pack
  # (through the flake: the shell has no CUDA toolkit) and the pdfium fetch.
  tasks = {
    "paddock:fmt".exec = "cargo fmt --all --check";
    "paddock:clippy".exec = "cargo clippy --workspace --all-targets -- -D warnings";
    "paddock:test".exec = driverLibs + ''
      cargo test --workspace -- \
        --skip engine_elected_env_names_have_live_readers \
        --skip embeddinggemma2_refuses_mismatched_media
    '';
    "paddock:studio".exec = "cd studio && npm ci && npm run build && npm test";
    "paddock:pack".exec = "nix build .#paddock-cuda-pack";
    "paddock:pdfium".exec = "bash packs/pdfium/fetch.sh";
  };
}
