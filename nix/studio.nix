{
  lib,
  buildNpmPackage,
  src,
  version,
}:
# The Studio SPA the manager embeds (crates/paddock-manager/static). vite.config.ts
# reads ../assets and writes ../crates/paddock-manager/static, so the source is the
# repository and the build runs in studio/ with its output redirected.
buildNpmPackage {
  pname = "paddock-studio";
  inherit version src;
  sourceRoot = "${src.name}/studio";
  npmDepsHash = "sha256-YMaNfeWKh7WJNNr+xkQMDI56v1Kef4nyk6TAxhhXa1Q=";
  # The lockfile's vendor/ packages are local and live in the source.
  npmBuildScript = "build";
  postPatch = ''
    substituteInPlace vite.config.ts \
      --replace-fail "outDir: '../crates/paddock-manager/static'" "outDir: 'dist'"
  '';
  installPhase = ''
    runHook preInstall
    cp -r dist $out
    runHook postInstall
  '';
  meta = {
    description = "Paddock Studio, the web UI the paddock manager serves";
    license = with lib.licenses; [
      mit
      asl20
    ];
  };
}
