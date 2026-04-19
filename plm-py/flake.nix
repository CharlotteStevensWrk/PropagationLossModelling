{
  description = "Elephant Island Propagation Loss Model — Viewer + Sobol";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; };
        python = pkgs.python312;
        isLinux = pkgs.stdenv.isLinux;
        isDarwin = pkgs.stdenv.isDarwin;

        nixPythonPkgs = ps: with ps; [
          numpy
          scipy
          matplotlib
          xarray
          netcdf4
          pillow
          pyqt6
          pytest
          setuptools
        ];

        sobolPythonPkgs = ps: with ps; [
          numpy
          scipy
          xarray
          netcdf4
          setuptools
        ];

        pipDeps = [
          "chaospy>=4.3"
        ];

        sobolPipDeps = [
          "chaospy>=4.3"
          "SALib>=1.4"
        ];

        systemDeps = with pkgs; [
          qt6.qtbase
          hdf5
          netcdf
          pkg-config
        ] ++ pkgs.lib.optionals isLinux [
          qt6.qtwayland
          libGL
          libxkbcommon
          wayland
        ];

        qtPluginPath = builtins.concatStringsSep ":" ([
          "${pkgs.qt6.qtbase}/${pkgs.qt6.qtbase.qtPluginPrefix}"
        ] ++ pkgs.lib.optionals isLinux [
          "${pkgs.qt6.qtwayland}/${pkgs.qt6.qtbase.qtPluginPrefix}"
        ]);

        ldPathEntries = pkgs.lib.makeLibraryPath ([
          pkgs.stdenv.cc.cc.lib
          pkgs.zlib
        ] ++ pkgs.lib.optionals isLinux [
          pkgs.libGL
          pkgs.libxkbcommon
          pkgs.wayland
        ]);

      in {
        devShells = {
          # ── Original viewer shell (unchanged) ──
          default = pkgs.mkShell {
            name = "plm-viewer";

            buildInputs = [
              (python.withPackages nixPythonPkgs)
            ] ++ systemDeps;

            env = {
              QT_PLUGIN_PATH = qtPluginPath;
              QT_QPA_PLATFORM_PLUGIN_PATH =
                "${pkgs.qt6.qtbase}/${pkgs.qt6.qtbase.qtPluginPrefix}/platforms";
            };

            shellHook = ''
              export LD_LIBRARY_PATH="${ldPathEntries}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

              if [ ! -d .venv ]; then
                echo "Creating venv with --system-site-packages..."
                python -m venv .venv --system-site-packages
              fi
              source .venv/bin/activate

              pip install --quiet ${builtins.concatStringsSep " " (map (d: "'${d}'") pipDeps)}
              pip install --quiet -e '.[test]' --no-deps

              echo "PLM viewer shell ready"
            '';
          };

          # ── Sobol shell — M2 Mac optimised ──
          sobol = pkgs.mkShell {
            name = "plm-sobol";

            buildInputs = [
              (python.withPackages sobolPythonPkgs)
              pkgs.hdf5
              pkgs.netcdf
              pkgs.pkg-config
            ];

            shellHook = ''
              export VECLIB_MAXIMUM_THREADS=10
              export OMP_NUM_THREADS=10
              export OPENBLAS_NUM_THREADS=10
              export MKL_NUM_THREADS=10
              export SCIPY_FFT_WORKERS=6

              if [ ! -d .venv-sobol ]; then
                echo "Creating sobol venv..."
                python -m venv .venv-sobol --system-site-packages
              fi
              source .venv-sobol/bin/activate

              pip install --quiet ${builtins.concatStringsSep " " (map (d: "'${d}'") sobolPipDeps)}
              pip install --quiet -e '.[test]' --no-deps

              echo ""
              echo "══════════════════════════════════════════════════"
              echo "  PLM Sobol Pipeline (M2 Mac optimised)"
              echo "  CPU threads:  OMP=$OMP_NUM_THREADS"
              echo "  FFT workers:  $SCIPY_FFT_WORKERS"
              echo ""
              echo "  Run pipeline: python plm/run_sobol.py"
              echo "══════════════════════════════════════════════════"
              echo ""
            '';
          };
        };
      }
    );
}
