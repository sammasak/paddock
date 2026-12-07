{
  lib,
  cacert,
  rustPlatform,
  support,
  studio,
  src,
  version,
}:
rustPlatform.buildRustPackage {
  pname = "paddock";
  inherit version src;
  inherit (support) cargoLock nativeBuildInputs;
  # rust-embed takes the Studio from static/, which `npm run build` fills.
  postPatch = ''
    mkdir -p crates/paddock-manager/static
    cp -r ${studio}/. crates/paddock-manager/static/
  '';
  cargoBuildFlags = [
    "-p"
    "paddock-manager"
  ];
  cargoTestFlags = [
    "-p"
    "paddock-manager"
  ];
  # The tests build HTTP clients, which load the system CA store; the sandbox
  # has none.
  nativeCheckInputs = [ cacert ];
  preCheck = ''
    export SSL_CERT_FILE=${cacert}/etc/ssl/certs/ca-bundle.crt
  '';
  doInstallCheck = true;
  installCheckPhase = ''
    runHook preInstallCheck
    $out/bin/paddock --help > /dev/null
    runHook postInstallCheck
  '';
  meta = {
    description = "Paddock, the local AI server and its Studio web UI";
    license = with lib.licenses; [
      mit
      asl20
    ];
    platforms = [ "x86_64-linux" ];
    mainProgram = "paddock";
  };
}
