# config.example.sh — machine-specific paths for run.sh.
#
# Copy this to config.sh (which is git-ignored) and edit OPTIC_GPU_ROOT for your
# machine:
#     cp config.example.sh config.sh
#     # edit config.sh: set OPTIC_GPU_ROOT to your optic-gpu checkout
#
# run.sh sources config.sh and derives the rest. You normally only need to set
# OPTIC_GPU_ROOT; the other variables default sensibly relative to it.

# Root of your optic-gpu checkout (contains .envrc, edep-simphony-plugin/, etc.)
export OPTIC_GPU_ROOT=/path/to/optic-gpu

# --- optional overrides (uncomment only if your layout differs) --------------
# Base environment script (ROOT, gegede, edep-sim on PATH):
# export BASE_ENV="${OPTIC_GPU_ROOT}/.envrc"
#
# eic-opticks GPU plugin environment:
# export PLUGIN_ENV="${OPTIC_GPU_ROOT}/edep-simphony-plugin/setup_env.sh"
#
# LD_PRELOAD G4Scintillation override (prints per-step MeanNumberOfPhotons):
# export SCINT_OVERRIDE="${OPTIC_GPU_ROOT}/g4scint_override/libG4ScintOverride.so"
#
# Geometry GDML (default: ./benchmark_ggd/benchmark.gdml inside this dir):
# export GDML="${OPTIC_GPU_ROOT}/tests_benchmark/benchmark_ggd/benchmark.gdml"
