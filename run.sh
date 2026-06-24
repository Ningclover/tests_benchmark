#!/bin/bash
# run.sh — drive CPU-only and GPU-plugin edep-sim on the benchmark geometry
#          and produce the comparison plot.
#
# Usage:
#   ./run.sh                  # 100 events, both runs + analysis
#   ./run.sh <N>              # N events, both runs + analysis
#   ./run.sh <N> cpu          # CPU only
#   ./run.sh <N> gpu          # GPU only
#   ./run.sh <N> dual         # DEBUG: CPU + GPU light sim in ONE run -> dual.root
#   ./run.sh <N> analyze      # just rerun analysis from existing ROOT files
#
# Outputs go to ./output/.

set -e
cd "$(dirname "$0")"

N=${1:-100}
WHAT=${2:-both}

HERE=$(pwd)
OUT=${HERE}/output
mkdir -p "${OUT}"

# ── machine-specific paths come from config.sh (NOT tracked by git) ──────────
# config.sh defines OPTIC_GPU_ROOT (+ optional overrides). Copy the template
# and edit it once per machine:   cp config.example.sh config.sh
if [ -f "${HERE}/config.sh" ]; then
    source "${HERE}/config.sh"
elif [ -n "${OPTIC_GPU_ROOT}" ]; then
    :   # OPTIC_GPU_ROOT supplied via the environment is fine too
else
    echo "ERROR: no config.sh and OPTIC_GPU_ROOT is unset." >&2
    echo "       Run: cp config.example.sh config.sh   (then edit it)" >&2
    exit 1
fi

# Derive the rest from OPTIC_GPU_ROOT unless config.sh set them explicitly.
GDML=${GDML:-${HERE}/benchmark_ggd/benchmark.gdml}
PLUGIN_ENV=${PLUGIN_ENV:-${OPTIC_GPU_ROOT}/edep-simphony-plugin/setup_env.sh}
BASE_ENV=${BASE_ENV:-${OPTIC_GPU_ROOT}/.envrc}
# LD_PRELOAD a locally-built G4Scintillation override whose PostStepDoIt prints
# the pre-sampling MeanNumberOfPhotons and post-sampling NumPhotons (gated on
# EDEP_PRINT_MEANPHOTONS). The shared Geant4 install is read-only, so we
# interpose the one patched symbol instead of rebuilding libG4processes.so.
# This gives the CPU per-step generated-photon counts for the per-event
# generation plot (plot_numphotons.py), matching the tests_larbox setup.
SCINT_OVERRIDE=${SCINT_OVERRIDE:-${OPTIC_GPU_ROOT}/g4scint_override/libG4ScintOverride.so}

if [ ! -f "${GDML}" ]; then
    echo "ERROR: GDML not found: ${GDML}" >&2
    echo "       Build it: cd benchmark_ggd && python build_geo.py" >&2
    exit 1
fi

run_cpu() {
    echo "[run.sh] === CPU-only path, ${N} events ==="
    source "${BASE_ENV}" > /dev/null
    time env \
        LD_PRELOAD="${SCINT_OVERRIDE}${LD_PRELOAD:+:${LD_PRELOAD}}" \
        EDEP_PRINT_MEANPHOTONS=1 \
        edep-sim \
        -g "${GDML}" \
        -o "${OUT}/cpu.root" \
        -e "${N}" \
        "${HERE}/run_cpu.mac" \
        > "${OUT}/cpu.log" 2>&1
    echo "[run.sh] CPU done: $(ls -lh ${OUT}/cpu.root | awk '{print $5}')"
}

run_gpu() {
    echo "[run.sh] === GPU plugin path, ${N} events ==="
    source "${PLUGIN_ENV}" > /dev/null
    # Disable the instrumented Cerenkov in the plugin so the GPU path matches
    # the CPU path (scintillation-only comparison, as in tests_larbox).
    export EDEP_SIMPHONY_CERENKOV=0
    time edep-sim \
        -p QGSP_BERT \
        -g "${GDML}" \
        -o "${OUT}/gpu.root" \
        -e "${N}" \
        "${HERE}/run_gpu.mac" \
        > "${OUT}/gpu.log" 2>&1
    echo "[run.sh] GPU done: $(ls -lh ${OUT}/gpu.root | awk '{print $5}')"
}

run_dual() {
    echo "[run.sh] === DUAL path (CPU + GPU in one run), ${N} events ==="
    source "${PLUGIN_ENV}" > /dev/null
    # EDEP_SIMPHONY_DUAL=1  -> plugin adds stock G4Scintillation (stacking on)
    #                          and leaves KillOpticalPhotons=false, so the CPU
    #                          tracks photons -> PhotonDetectors while the GPU
    #                          path fills GPUPhotonHits in the same dual.root.
    # EDEP_SIMPHONY_CERENKOV=0 keeps it scintillation-only.
    # LD_PRELOAD override + EDEP_PRINT_MEANPHOTONS=1 print the CPU per-step
    #                          NumPhotons= lines (CPU generated count is not
    #                          stored in the ROOT file).
    export EDEP_SIMPHONY_DUAL=1
    export EDEP_SIMPHONY_CERENKOV=0
    time env \
        LD_PRELOAD="${SCINT_OVERRIDE}${LD_PRELOAD:+:${LD_PRELOAD}}" \
        EDEP_PRINT_MEANPHOTONS=1 \
        edep-sim \
        -p QGSP_BERT \
        -g "${GDML}" \
        -o "${OUT}/dual.root" \
        -e "${N}" \
        "${HERE}/run_dual.mac" \
        > "${OUT}/dual.log" 2>&1
    echo "[run.sh] DUAL done: $(ls -lh ${OUT}/dual.root | awk '{print $5}')"
}

run_photon() {
    echo "[run.sh] === PHOTON path (100 pure 128nm photons, CPU+GPU one run), ${N} events ==="
    source "${PLUGIN_ENV}" > /dev/null
    # EDEP_SIMPHONY_DUAL=1          -> CPU also tracks photons (KillOpticalPhotons
    #                                  off) so primaries reach the SurfaceSD.
    # EDEP_SIMPHONY_INPUT_PHOTONS=1 -> plugin captures the SAME primary optical
    #                                  photons and injects them into Opticks as
    #                                  input photons (the GPU has no genstep
    #                                  source when firing pure photons).
    # EDEP_SIMPHONY_CERENKOV=0      -> no Cerenkov (irrelevant for photons).
    # EDEP_SIMPHONY_MAXRECORD       -> length of the GPU per-photon trajectory.
    export EDEP_SIMPHONY_DUAL=1
    export EDEP_SIMPHONY_INPUT_PHOTONS=1
    export EDEP_SIMPHONY_CERENKOV=0
    # 128 nm photons Rayleigh-scatter heavily in LAr, so they need a high
    # bounce budget; MaxRecord-1 = MaxBounce. Too low and many photons hit the
    # bounce cap ("Scatter cap") before being absorbed/detected, artificially
    # lowering the GPU detection efficiency. 128 keeps the cap fraction small.
    export EDEP_SIMPHONY_MAXRECORD=${EDEP_SIMPHONY_MAXRECORD:-128}
    time edep-sim \
        -p QGSP_BERT \
        -g "${GDML}" \
        -o "${OUT}/photon.root" \
        -e "${N}" \
        "${HERE}/run_photon.mac" \
        > "${OUT}/photon.log" 2>&1
    echo "[run.sh] PHOTON done: $(ls -lh ${OUT}/photon.root | awk '{print $5}')"
}

run_dualtraj() {
    # ONE 1 MeV e-, DUAL (CPU+GPU) scintillation transport, with FULL per-photon
    # trajectory + fate recording on BOTH sides (DebugHeavy). For inspecting the
    # scintillation light the same way as the pure-photon test. Output:
    #   ${OUT}/dual_traj.root  + dual_traj.log
    # MaxBounce default 1000; MaxSlot sized for ~8000 photons from one electron.
    local MB=${EDEP_SIMPHONY_MAXBOUNCE:-1000}
    echo "[run.sh] === DUALTRAJ: 1x 1MeV e-, ${N} event(s), MaxBounce=${MB}, full traj+fate both sides ==="
    source "${PLUGIN_ENV}" > /dev/null
    export EDEP_SIMPHONY_DUAL=1          # CPU tracks photons too
    export EDEP_SIMPHONY_DEBUGHEAVY=1    # GPU records all photons + full trajectory
    export EDEP_SIMPHONY_CERENKOV=0      # scintillation only
    export EDEP_SIMPHONY_MAXBOUNCE=${MB}
    export EDEP_SIMPHONY_MAXRECORD=$(( MB + 1 ))
    # One 1 MeV e- ~ 8000 photons; give generous slot headroom (record alloc =
    # max_slot*max_record, kept modest by the small photon count).
    export EDEP_SIMPHONY_MAXSLOT=${EDEP_SIMPHONY_MAXSLOT:-20000}
    time edep-sim \
        -p QGSP_BERT \
        -g "${GDML}" \
        -o "${OUT}/dual_traj.root" \
        -e "${N}" \
        "${HERE}/run_dual_traj.mac" \
        > "${OUT}/dual_traj.log" 2>&1
    echo "[run.sh] DUALTRAJ done: $(ls -lh ${OUT}/dual_traj.root | awk '{print $5}')"
}

run_photon1() {
    # ONE pure 128nm photon per event, CPU+GPU, with an explicit transport
    # bounce cap. Used (twice) for the MaxBounce=1000 vs 32 record comparison
    # after raising sseq::SLOTS to 112. Output name + MaxBounce come from env:
    #   EDEP_SIMPHONY_MAXBOUNCE  (default 1000)
    #   PHOTON1_OUT              (default ${OUT}/photon1.root)
    local MB=${EDEP_SIMPHONY_MAXBOUNCE:-1000}
    local OUTF=${PHOTON1_OUT:-${OUT}/photon1.root}
    echo "[run.sh] === PHOTON1 path: 1 photon/event, ${N} events, MaxBounce=${MB} -> ${OUTF} ==="
    source "${PLUGIN_ENV}" > /dev/null
    export EDEP_SIMPHONY_DUAL=1
    export EDEP_SIMPHONY_INPUT_PHOTONS=1
    export EDEP_SIMPHONY_CERENKOV=0
    # Record buffer must be >= MaxBounce+1 so long paths are stored; the GPU
    # record array is now backed by sseq::SLOTS=112, so keep MaxRecord just
    # above the bounce cap (capped at 112 by the slot buffer regardless).
    export EDEP_SIMPHONY_MAXRECORD=$(( MB + 1 ))
    export EDEP_SIMPHONY_MAXBOUNCE=${MB}
    time edep-sim \
        -p QGSP_BERT \
        -g "${GDML}" \
        -o "${OUTF}" \
        -e "${N}" \
        "${HERE}/run_photon1.mac" \
        > "${OUTF%.root}.log" 2>&1
    echo "[run.sh] PHOTON1 done: $(ls -lh ${OUTF} | awk '{print $5}')"
}

run_analyze() {
    echo "[run.sh] === analysis ==="
    source "${BASE_ENV}" > /dev/null
    python3 "${HERE}/analyze.py"
}

case "${WHAT}" in
    both)    run_cpu; run_gpu; run_analyze ;;
    cpu)     run_cpu ;;
    gpu)     run_gpu ;;
    dual)    run_dual ;;
    photon)  run_photon ;;
    photon1) run_photon1 ;;
    dualtraj) run_dualtraj ;;
    analyze) run_analyze ;;
    *) echo "Unknown mode: ${WHAT}" >&2; exit 2 ;;
esac

echo "[run.sh] all done. artifacts in ${OUT}/"
