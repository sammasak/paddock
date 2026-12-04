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
  cargoLock = {
    lockFile = ../Cargo.lock;
    outputHashes = {
      "rav1d-1.1.0" = "sha256-HTucSd0i+OVMHSBce6LoxjxpwaUSB0CaXan6Ik8qYQU=";
      "scriptor-crdt-0.1.0" = "sha256-zztBhts1nt3GL0+2hJQ1uJe+GioO6oxKE4ByLDRVT5I=";
      "truespar-siftx-0.1.0" = "sha256-ELVOece+gfmJ6R3Ug+mtM666Wy0YU99oih8KPCSu1iI=";
    };
  };
  inherit (support) nativeBuildInputs;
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
