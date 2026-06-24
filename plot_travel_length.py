#!/usr/bin/env python3
"""Distribution of photon free-flight (inter-interaction) step lengths, CPU vs
GPU, to check whether the Rayleigh scattering length (RAYLEIGH=900 mm in the
GDML) and the bulk absorption length (ABSLENGTH=1e4 mm) are realised the same
way by edep-sim (CPU) and eic-opticks (GPU).

================================  RESULT  ===================================
Both engines sample EXACTLY the same way:  free flight = -lambda*ln(u).
  * GPU (Opticks qsim::propagate_to_boundary): draws fresh u_scattering /
    u_absorption every bounce, d = -scattering_length*logf(u).
  * CPU (Geant4 G4OpRayleigh/G4OpAbsorption): theNumberOfInteractionLengthLeft
    = -ln(u), decremented by stepLength/MFP; only the carry-over across volume
    boundaries differs (Geant4 carries the remainder, Opticks resamples) -- but
    that is immaterial here because interior LAr flights rarely cross a boundary.

The "fatter GPU tail" seen in the FIRST version of this plot was an ARTEFACT,
not physics.  Two bookkeeping problems inflated the GPU tail:

  (1) THE 32-SLOT RECORD CAP.  88% of GPU photons hit the sseq 32-point cap.
      When a photon is truncated mid-flight, the remaining slots get filled by
      the photon bouncing in place at a wall (BR,BR,BR,... d~1mm), and the gap
      between the LAST real scatter and that terminal wall point is recorded as
      one huge fictitious "flight" (e.g. a 9.8 m AB->BR jump).  These are not
      free flights at all.

  (2) COUNTING TERMINAL LEGS AS FREE FLIGHTS.  The leg that ENDS a photon
      (the step to AB / BR / BT / SD / truncation) is not a scatter free flight
      and must be excluded from the Rayleigh comparison.

When we keep ONLY genuine interior scatter-to-scatter legs (both endpoints are
SC, on photons that did NOT hit the 32 cap) the GPU and CPU distributions
coincide -- same core AND same tail:

      GPU SC->SC interior (uncapped): median 555  99pct 3609  max 7375  lam 801
      CPU OpRayleigh (all)          : median 572  99pct 3724  max 8438  lam 825
      pure exp(lambda=900) 99pct    : 4145  (both are just below: finite box)

So there is NO scattering/absorption model discrepancy. The detection-efficiency
gap is downstream of transport (the 31-bounce hard cap + WLS survival), not from
a different mean-free-path.

Writes output/travel_length.png (top row: the artefact; bottom row: corrected).
"""
import os
import collections
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.gSystem.Load("libedepsim.so")

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
ROOTF = os.path.join(OUT, "photon.root")
PNG = os.path.join(OUT, "travel_length.png")

RAYLEIGH_MM = 900.0     # configured in the GDML
ABS_MM = 1.0e4          # configured ABSLENGTH
GPU_CAP = 32            # sseq::SLOTS record cap (photons with >= this are truncated)


def dist(a, b):
    return ((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2) ** 0.5


def cpu_flights():
    """Per CPU optical-photon track: free-flight lengths, tagged by the process
    that ENDED the flight (OpRayleigh / OpAbsorption / Transportation / OpWLS)."""
    f = ROOT.TFile.Open(ROOTF)
    cs = f.Get("CPUPhotonSteps")
    bp = bytearray(24); cs.SetBranchAddress("Process", bp)
    tracks = collections.defaultdict(list)
    for i in range(cs.GetEntries()):
        cs.GetEntry(i)
        p = cs.Pos
        tracks[(int(cs.EventId), int(cs.TrackId))].append(
            (p.X(), p.Y(), p.Z(), bp.split(b"\x00")[0].decode("ascii", "ignore")))
    cs.ResetBranchAddresses()
    ct = f.Get("CPUPhotonTracks"); start = {}
    for i in range(ct.GetEntries()):
        ct.GetEntry(i)
        s = ct.StartPos
        start[(int(ct.EventId), int(ct.TrackId))] = (s.X(), s.Y(), s.Z())
    f.Close()
    out = collections.defaultdict(list)
    for k, pts in tracks.items():
        prev = start.get(k)
        for (x, y, z, proc) in pts:
            if prev is not None:
                out[proc].append(dist((x, y, z), prev))
            prev = (x, y, z)
    return {k: np.array(v) for k, v in out.items()}


def gpu_steps():
    """Return {(event,photon): [(step,x,y,z,flag),...] sorted}."""
    f = ROOT.TFile.Open(ROOTF)
    gs = f.Get("GPUPhotonSteps")
    ba = bytearray(8); gs.SetBranchAddress("FlagAbbr", ba)
    tracks = collections.defaultdict(list)
    for i in range(gs.GetEntries()):
        gs.GetEntry(i)
        p = gs.Pos
        tracks[(int(gs.EventId), int(gs.PhotonId))].append(
            (int(gs.Step), p.X(), p.Y(), p.Z(),
             ba.split(b"\x00")[0].decode("ascii", "ignore")))
    gs.ResetBranchAddresses()
    f.Close()
    for k in tracks:
        tracks[k].sort()
    return tracks


def gpu_flights_naive(tracks):
    """OLD (buggy) method: every consecutive-point distance tagged by the
    flag that ENDS it -- includes terminal legs and truncation jumps."""
    out = collections.defaultdict(list)
    for pts in tracks.values():
        for j in range(1, len(pts)):
            _, x, y, z, fl = pts[j]
            _, px, py, pz, _ = pts[j-1]
            out[fl].append(dist((x, y, z), (px, py, pz)))
    return {k: np.array(v) for k, v in out.items()}


def gpu_scatter_interior(tracks):
    """CORRECTED: genuine interior scatter free flights only -- the leg STARTS
    at a scatter/origin (SC or TO) and ENDS at a scatter (SC), on photons that
    did NOT hit the 32-slot cap (so no truncation artefact)."""
    flights = []
    for pts in tracks.values():
        if len(pts) >= GPU_CAP:
            continue
        for j in range(1, len(pts)):
            _, x, y, z, f1 = pts[j]
            _, px, py, pz, f0 = pts[j-1]
            if f1 == "SC" and f0 in ("SC", "TO"):
                flights.append(dist((x, y, z), (px, py, pz)))
    return np.array(flights)


def lam_med(a):
    return np.median(a) / math.log(2) if a.size else float("nan")


def main():
    cpu = cpu_flights()
    gtracks = gpu_steps()
    gpu_naive = gpu_flights_naive(gtracks)

    cpu_ray = cpu.get("OpRayleigh", np.array([]))
    gpu_sc_naive = gpu_naive.get("SC", np.array([]))
    gpu_sc_int = gpu_scatter_interior(gtracks)

    nstep = np.array([len(v) for v in gtracks.values()])
    n_capped = int((nstep >= GPU_CAP).sum())
    n_tot = len(gtracks)

    print("GPU photons: %d total, %d (%.1f%%) hit the %d-slot record cap"
          % (n_tot, n_capped, 100.0*n_capped/n_tot, GPU_CAP))
    print()
    print("NAIVE (all consecutive points, tagged by ending flag) -- ARTEFACT:")
    print("  CPU OpRayleigh : n=%d median=%.0f mean=%.0f 99pct=%.0f max=%.0f lam=%.0f"
          % (cpu_ray.size, np.median(cpu_ray), cpu_ray.mean(),
             np.percentile(cpu_ray, 99), cpu_ray.max(), lam_med(cpu_ray)))
    print("  GPU SC (naive) : n=%d median=%.0f mean=%.0f 99pct=%.0f max=%.0f lam=%.0f"
          % (gpu_sc_naive.size, np.median(gpu_sc_naive), gpu_sc_naive.mean(),
             np.percentile(gpu_sc_naive, 99), gpu_sc_naive.max(), lam_med(gpu_sc_naive)))
    print()
    print("CORRECTED (interior SC->SC legs, uncapped photons) -- they MATCH:")
    print("  CPU OpRayleigh      : n=%d median=%.0f 99pct=%.0f max=%.0f lam=%.0f"
          % (cpu_ray.size, np.median(cpu_ray),
             np.percentile(cpu_ray, 99), cpu_ray.max(), lam_med(cpu_ray)))
    print("  GPU SC->SC interior : n=%d median=%.0f 99pct=%.0f max=%.0f lam=%.0f"
          % (gpu_sc_int.size, np.median(gpu_sc_int),
             np.percentile(gpu_sc_int, 99), gpu_sc_int.max(), lam_med(gpu_sc_int)))
    print("  pure exp(lambda=900): 99pct=%.0f" % (-900*math.log(0.01)))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # ---- TOP-LEFT: the naive (artefact) scatter histogram, raw counts log-y
    ax = axes[0][0]
    bins = np.linspace(0, 12000, 80)
    ax.hist(cpu_ray, bins=bins, histtype="step", color="C0", lw=1.8,
            label=f"CPU OpRayleigh  n={cpu_ray.size}  (lam={lam_med(cpu_ray):.0f})")
    ax.hist(gpu_sc_naive, bins=bins, histtype="step", color="C3", lw=1.8,
            label=f"GPU SC naive  n={gpu_sc_naive.size}  (lam={lam_med(gpu_sc_naive):.0f})")
    ax.axvline(RAYLEIGH_MM, color="k", ls=":", lw=1, label="config 900 mm")
    ax.set_yscale("log")
    ax.set_xlabel("scatter free-flight length [mm]")
    ax.set_ylabel("flights (log)")
    ax.set_title("NAIVE: GPU SC tagged by ending flag (ARTEFACT)\n"
                 "fat GPU tail = 32-cap truncation jumps + terminal legs",
                 fontsize=10)
    ax.legend(fontsize=8)

    # ---- TOP-RIGHT: where the spurious GPU long flights come from
    ax = axes[0][1]
    # classify the prev-flag of every naive flight > 6 m
    longpair = collections.Counter()
    for pts in gtracks.values():
        for j in range(1, len(pts)):
            _, x, y, z, f1 = pts[j]
            _, px, py, pz, f0 = pts[j-1]
            if dist((x, y, z), (px, py, pz)) > 6000:
                longpair[f"{f0}->{f1}"] += 1
    items = longpair.most_common(8)
    labels = [k for k, _ in items]
    vals = [v for _, v in items]
    ax.barh(range(len(items)), vals, color="C3")
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("count of GPU 'flights' > 6 m")
    ax.set_title("Long GPU 'flights' are NOT scatter legs:\n"
                 "they start at AB/SD and jump to a wall (truncation)",
                 fontsize=10)
    for i, v in enumerate(vals):
        ax.text(v, i, " %d" % v, va="center", fontsize=8)

    # ---- BOTTOM-LEFT: corrected scatter histogram (density), log-y -> MATCH
    ax = axes[1][0]
    bins = np.linspace(0, 9000, 60)
    ax.hist(cpu_ray, bins=bins, histtype="step", color="C0", lw=2.0, density=True,
            label=f"CPU OpRayleigh  n={cpu_ray.size}\n"
                  f"  99pct={np.percentile(cpu_ray,99):.0f}  max={cpu_ray.max():.0f}")
    ax.hist(gpu_sc_int, bins=bins, histtype="step", color="C3", lw=2.0, density=True,
            label=f"GPU SC->SC interior (uncapped)  n={gpu_sc_int.size}\n"
                  f"  99pct={np.percentile(gpu_sc_int,99):.0f}  max={gpu_sc_int.max():.0f}")
    # overlay pure exponential lambda=900
    xs = np.linspace(0, 9000, 200)
    ax.plot(xs, np.exp(-xs/900.0)/900.0, "k--", lw=1,
            label="pure exp(lambda=900)")
    ax.axvline(RAYLEIGH_MM, color="k", ls=":", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("scatter free-flight length [mm]")
    ax.set_ylabel("normalized density (log)")
    ax.set_title("CORRECTED: interior SC->SC legs, uncapped photons\n"
                 "CPU and GPU coincide -- same core AND same tail",
                 fontsize=10)
    ax.legend(fontsize=8)

    # ---- BOTTOM-RIGHT: number of recorded steps per GPU photon (the cap)
    ax = axes[1][1]
    ax.hist(nstep, bins=np.arange(0, GPU_CAP+2)-0.5, color="C3", alpha=0.8)
    ax.axvline(GPU_CAP, color="k", ls="--", lw=1.5, label=f"sseq cap = {GPU_CAP}")
    ax.set_xlabel("recorded steps per GPU photon")
    ax.set_ylabel("photons")
    ax.set_title(f"GPU record cap: {n_capped}/{n_tot} ({100.0*n_capped/n_tot:.0f}%%) "
                 f"photons truncated at {GPU_CAP}\n"
                 "-> their last leg is a fictitious wall jump",
                 fontsize=10)
    ax.legend(fontsize=9)

    fig.suptitle("Photon travel length CPU vs GPU -- the scatter/absorption "
                 "models are IDENTICAL (-lambda*ln u);\nthe apparent GPU tail "
                 "was a 32-slot-cap recording artefact", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(PNG, dpi=120)
    print(f"\nwrote: {PNG}")


if __name__ == "__main__":
    main()
