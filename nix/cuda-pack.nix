{
  lib,
  stdenv,
  cudaPackages,
  binutils,
  util-linux,
  src,
  version,
  # Compute capabilities to compile SASS for, without the "sm_" prefix.
  # Default: the set a release passes to build.sh (`--static 86,100,120`).
  cudaArches ? [
    "86"
    "100"
    "120"
  ],
}:
assert lib.assertMsg (
  lib.versions.major cudaPackages.cuda_nvcc.version == "13"
) "Paddock requires a CUDA 13.x kernel compiler";
assert lib.assertMsg (cudaArches != [ ]) "cudaArches must name at least one architecture";
assert lib.assertMsg (lib.all (a: builtins.match "[0-9]+" a != null)
  cudaArches
) "cudaArches are bare compute capabilities such as \"120\", not \"sm_120\" or \"12.0\"";
assert lib.assertMsg (
  lib.unique cudaArches == cudaArches
) "cudaArches must not repeat an architecture";
let
  tag = "sm" + lib.concatStringsSep "-sm" cudaArches;
  pack = "$out/lib/paddock/pd-cuda-${tag}.so";
in
stdenv.mkDerivation {
  pname = "paddock-cuda-pack";
  inherit version;
  inherit src;
  nativeBuildInputs = [
    cudaPackages.cuda_nvcc
    cudaPackages.cuda_cuobjdump
    binutils
    util-linux
  ];
  buildInputs = [ cudaPackages.cuda_cudart ];
  # Keep the build bounded; no GPU or display driver is needed to compile SASS.
  PD_BUILD_THREADS = "1";
  buildPhase = ''
    runHook preBuild
    # scratch: ASLR off for nvcc and ptxas, to test whether ptxas's code for one
    # kernel depends on addresses (sammasak/paddock#44 reproducibility)
    setarch "$(uname -m)" -R bash packs/cuda/build.sh ${lib.concatStringsSep "," cudaArches}
    runHook postBuild
  '';
  # build.sh always names its output pd-cuda-sm120.so, whatever the arch list.
  installPhase = ''
    runHook preInstall
    install -Dm755 packs/cuda/build/pd-cuda-sm120.so ${pack}
    runHook postInstall
  '';
  # build.sh silently skips arches the toolkit does not know, so prove each one landed.
  doInstallCheck = true;
  installCheckPhase = ''
    runHook preInstallCheck
    readelf -h ${pack}
    cuobjdump --list-elf ${pack} > "$TMPDIR/pack-elf"
    ${lib.concatMapStrings (arch: ''
      grep -E "sm_${arch}([^0-9a-z]|$)" "$TMPDIR/pack-elf"
    '') cudaArches}
    runHook postInstallCheck
  '';
  meta = {
    description = "Paddock CUDA kernel pack compiled for ${
      lib.concatMapStringsSep ", " (a: "sm_${a}") cudaArches
    }";
    license = with lib.licenses; [
      mit
      asl20
    ];
    platforms = [ "x86_64-linux" ];
  };
}
