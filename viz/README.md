# Dual CPU/GPU event display — benchmark LArTPC

Builds the **whole particle flow** of one dual-mode event (a single 1 MeV e⁻
fired at the detector centre) — **charge** (the electron + secondaries + dE/dx)
and **light** (scintillation photons transported BOTH by edep-sim on the CPU and
by eic-opticks on the GPU) — and shows it in a self-contained 3D viewer.

## Pipeline

```
output/dual_traj.root              (DUAL run: 1 MeV e-, full traj+fate both sides)
        │
        │  python3 extract_event.py
        ▼
output/light_cpu.root              geometry + charge + CPU light tracks
output/light_gpu.root              geometry + charge + GPU light tracks
output/event_view.json(.gz)        viewer payload (geometry + charge + ALL light, both paths)
        │
        │  viewer.html  (open via serve.sh)
        ▼
   interactive 3D display
```

## 1. (Re)generate the source data — only if you change the geometry/macro

```bash
cd $OPTIC_GPU_ROOT/tests_benchmark
bash run.sh 1 dualtraj          # -> output/dual_traj.root (~7 s, 103 MB)
```
The benchmark geometry now carries a `SegmentDetector "lar"` aux (charge dE/dx
readout) and `run_dual_traj.mac` saves every charged trajectory (`saveAllTraj 0
MeV`), so the charge half of the event is fully recorded.

## 2. Extract the particle flow + write the output files

```bash
cd $OPTIC_GPU_ROOT && source .envrc
cd tests_benchmark
python3 viz/extract_event.py            # reads output/dual_traj.root
```
Writes:
- **`output/light_cpu.root`**, **`output/light_gpu.root`** — slimmed, canonical,
  ready for the next step. Each = `EDepSimGeometry` + `Charge` tree (charged
  trajectories) + `ChargeSegments` tree (LAr dE/dx) + `Light` tree (that path's
  full light tracks).
- **`output/event_view.json`** (+ `.json.gz`) — the viewer payload (both CPU and
  GPU light, so re-rolling the % shown never touches the ROOT files again).

CPU light is reconstructed as **whole-life paths**: Geant4 wavelength-shifting
makes a new TrackId for the re-emitted daughter, so each original photon's WLS
chain (parent→daughter via ParentId) is folded into ONE continuous polyline that
starts at the photon's scintillation birth in the LAr bulk — never a fragment
that begins at the wavelength shifter. (Verified: all 575 detected CPU photons
start at median r≈700 mm near the e⁻ track, end at the 6500 mm detector shell.)

## 3. View it

```bash
bash viz/serve.sh               # serves output/ at http://localhost:8000/viewer.html
```
Open the printed URL. (A static server is needed because browsers block
`fetch()` of local files over `file://`. Alternatively, open `viewer.html`
directly and **drag `event_view.json` or `event_view.json.gz` onto it** — the
viewer has a built-in gunzip.)

### Controls
- **Light source** — toggle CPU (edep-sim) vs GPU (eic-opticks) light.
- **Light shown** — slider (default **1 %**, adjustable 0–100 %). Detected
  photons are ALWAYS shown (the few hits stay visible); the % samples the lost
  photons.
- **🎲 Re-roll** — redraw a fresh random subset at the current %.
- **only detected photons** — show just the photons that reached a sensor.
- **Charge** — toggle charged tracks and dE/dx segments independently.
- **Geometry** — per-layer checkboxes (Active LAr / pTP / TPB / Detector shell /
  World) + axes.
- **View** — auto-rotate, reset camera, load a different JSON file.
- Mouse: drag = orbit, wheel = zoom, right-drag or shift-drag = pan.

### Colours (Geant4 convention)
negative (e⁻/μ⁻) = **red**, positive (e⁺/μ⁺) = **blue**, neutral (γ) = **green**;
optical photons: **gold** = detected, **cool blue** = WLS-shifted but lost,
**dim slate** = un-shifted lost; dE/dx = **orange**.

## Files
- `extract_event.py` — the extractor (ROOT → slim ROOT + JSON).
- `viewer.html` — the self-contained WebGL viewer (no external dependencies;
  inlined WebGL renderer + gzip inflate).
- `serve.sh` — one-line static server launcher.
