{
  description = "A flake for Termstat (package, shell, module, and overlay)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    rust-overlay.url = "github:oxalica/rust-overlay";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, rust-overlay, flake-utils, ... }:
    (flake-utils.lib.eachDefaultSystem (system:
      let
        overlays = [ (import rust-overlay) ];
        pkgs = import nixpkgs { inherit system overlays; };

      in {

        devShells.default = with pkgs; mkShell {
            buildInputs = [
              rust-bin.stable.latest.default
              rust-analyzer
              raylib
              cmake

              glfw
              cmake
              clang
              wayland
            ];

            LD_LIBRARY_PATH = with pkgs;
              lib.makeLibraryPath [
                libGL
                xorg.libXrandr
                xorg.libXinerama
                xorg.libXcursor
                xorg.libXi
              ];
            LIBCLANG_PATH = "${pkgs.libclang.lib}/lib";
          };
      }));
}
