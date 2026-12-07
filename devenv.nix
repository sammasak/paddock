{ pkgs, lib, ... }:
let
  # The flake's toolchain (rust-toolchain.toml) and native build inputs.
  support = import ./nix/support.nix { inherit pkgs; };
  # NixOS keeps the GPU driver's libraries here; without them GPU tests skip.
  # When available, prepend once without replacing the caller's LD_LIBRARY_PATH.
  # Only the driver comes from there; it must match the running kernel module.
  driverLibs = ''
    if [ -d /run/opengl-driver/lib ]; then
      case ":''${LD_LIBRARY_PATH:-}:" in
        *:/run/opengl-driver/lib:*) ;;
        *) export LD_LIBRARY_PATH=/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} ;;
      esac
    fi
  '';
in
{
  packages = [
    support.toolchain
    pkgs.nodejs
  ]
  ++ support.nativeBuildInputs;

  # paddock-pdfium's build needs the pdfium prebuilt; the flake's pinned copy
  # (linux-x64 only, as the flake). A missing copy is staged, a differing one
  # (e.g. a local build) is kept and named.
  enterShell =
    driverLibs
    + lib.optionalString (pkgs.stdenv.hostPlatform.system == "x86_64-linux") ''
      pdfium="$DEVENV_ROOT/packs/pdfium/linux-x64/libpdfium.a"
      if [ ! -e "$pdfium" ]; then
        install -Dm644 ${support.pdfium} "$pdfium"
      elif ! cmp -s ${support.pdfium} "$pdfium"; then
        echo "devenv: $pdfium differs from the pinned prebuilt; kept (delete it to restage)" >&2
      fi
    '';

  # CONTRIBUTING's checks as `nix flake check` runs them, the kernel pack
  # (through the flake: the shell has no CUDA toolkit) and the pdfium fetch.
  tasks = {
    "paddock:fmt".exec = "cargo fmt --all --check";
    "paddock:clippy".exec = "cargo clippy --workspace --all-targets -- -D warnings";
    # The same known-failing skips as the flake's checks.test; the commit-stamp
    # test is skipped only in the git-less Nix sandbox, not here.
    "paddock:test".exec = driverLibs + ''
      cargo test --workspace -- \
        --skip engine_elected_env_names_have_live_readers \
        --skip embeddinggemma2_refuses_mismatched_media
    '';
    "paddock:studio".exec = "cd studio && npm ci && npm run build && npm test";
    "paddock:pack".exec = "nix build .#paddock-cuda-pack";
  };
}
