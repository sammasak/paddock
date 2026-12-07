{
  lib,
  rustPlatform,
  support,
  src,
  version,
}:
rustPlatform.buildRustPackage {
  pname = "paddock-runner";
  inherit version;
  inherit src;
  inherit (support) cargoLock nativeBuildInputs;
  postPatch = ''
    install -Dm644 ${support.pdfium} packs/pdfium/linux-x64/libpdfium.a
  '';
  cargoBuildFlags = [
    "-p"
    "paddock-runner"
  ];
  cargoTestFlags = [
    "-p"
    "paddock-runner"
  ];
  doInstallCheck = true;
  installCheckPhase = ''
    runHook preInstallCheck
    $out/bin/paddock-runner --help > "$TMPDIR/runner-help"
    grep -F -- --kernel-pack "$TMPDIR/runner-help"
    runHook postInstallCheck
  '';
  meta = {
    description = "Native Paddock inference runner; CUDA kernel pack supplied separately";
    # pdfium (BSD-3-Clause) is linked in statically.
    license = with lib.licenses; [
      mit
      asl20
      bsd3
    ];
    platforms = [ "x86_64-linux" ];
    mainProgram = "paddock-runner";
  };
}
