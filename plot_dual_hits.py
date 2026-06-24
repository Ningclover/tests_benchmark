#!/usr/bin/env python3
"""Comparison plots of CPU vs GPU detected-hit distributions from one DUAL run.

Reads output/dual.root:
  CPU : Event.PhotonDetectors["PhotonDetector"]  (TG4PhotonHit)
  GPU : GPUPhotonHits TTree

Plots Time [ns], Energy [eV], Wavelength [nm] as RAW COUNTS (not normalised),
aggregated over ALL events in the run. CopyNo skipped — the benchmark detector
is a single continuous shell, no tile index. Writes output/dual_hits_compare.png.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.gSystem.Load("libedepsim.so")

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
ROOTF = os.path.join(OUT, "dual.root")
PNG = os.path.join(OUT, "dual_hits_compare.png")


def ks_2samp(a, b):
    a = np.sort(np.asarray(a, float))
    b = np.sort(np.asarray(b, float))
    allv = np.concatenate([a, b])
    ca = np.searchsorted(a, allv, side="right") / a.size
    cb = np.searchsorted(b, allv, side="right") / b.size
    return np.abs(ca - cb).max()


def load():
    """Aggregate detected hits over ALL events (the run is 100 events of 1 MeV
    e-). CPU hits come from each EDepSimEvents entry's PhotonDetectors; GPU hits
    from the GPUPhotonHits tree (one row per hit, all events)."""
    f = ROOT.TFile.Open(ROOTF)
    t = f.Get("EDepSimEvents")
    c_t, c_e, c_wl = [], [], []
    nev = t.GetEntries()
    for ievt in range(nev):
        t.GetEntry(ievt)
        ev = t.Event
        for k in ev.PhotonDetectors:
            for h in k.second:
                e = h.GetEnergyDeposit()
                if e <= 0:
                    continue
                c_e.append(e * 1e6)               # MeV -> eV
                c_wl.append(1239.84 / (e * 1e6))  # nm
                c_t.append(h.GetStart().T())      # ns

    gt = f.Get("GPUPhotonHits")
    g_t, g_e, g_wl = [], [], []
    for i in range(gt.GetEntries()):
        gt.GetEntry(i)
        wl = gt.Wavelength
        g_wl.append(wl)
        g_e.append(1239.84 / wl if wl else 0.0)
        g_t.append(gt.HitPos.T())
    f.Close()
    return (nev,
            np.array(c_t), np.array(c_e), np.array(c_wl),
            np.array(g_t), np.array(g_e), np.array(g_wl))


def main():
    nev, c_t, c_e, c_wl, g_t, g_e, g_wl = load()

    panels = [
        ("Time", "ns", c_t, g_t),
        ("Energy", "eV", c_e, g_e),
        ("Wavelength", "nm", c_wl, g_wl),
    ]

    # Single row: RAW COUNTS only (not normalised) — shows both the per-bin
    # shape AND the GPU/CPU hit-count deficit directly.
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for col, (name, unit, cpu, gpu) in enumerate(panels):
        lo = min(cpu.min(), gpu.min())
        hi = max(cpu.max(), gpu.max())
        # Time has a long tail -> clip the x-range to the bulk for readability
        if name == "Time":
            hi = np.percentile(np.concatenate([cpu, gpu]), 99)
        bins = np.linspace(lo, hi, 60)
        d = ks_2samp(cpu, gpu)

        ax = axes[col]
        ax.hist(cpu, bins=bins, histtype="step", lw=1.8, color="C0",
                label=f"CPU (n={cpu.size})")
        ax.hist(gpu, bins=bins, histtype="step", lw=1.8, color="C3",
                label=f"GPU (n={gpu.size})")
        ax.axvline(np.median(cpu), color="C0", ls="--", lw=1, alpha=.7)
        ax.axvline(np.median(gpu), color="C3", ls="--", lw=1, alpha=.7)
        ax.set_ylabel("hits")
        xlab = "Time [ns]  (x clipped at 99th pct)" if name == "Time" \
            else f"{name} [{unit}]"
        ax.set_xlabel(xlab)
        ax.legend(fontsize=9)
        ax.set_title(f"{name}   KS D={d:.3f}\n"
                     f"med CPU={np.median(cpu):.1f} / "
                     f"GPU={np.median(gpu):.1f} {unit}  [counts]",
                     fontsize=10)

    fig.suptitle(
        f"Benchmark DUAL ({nev} events, 1 MeV e-, MaxBounce=1000): "
        "CPU edep-sim vs GPU eic-opticks detected hits "
        f"— hit ratio GPU/CPU = {g_t.size/max(c_t.size,1):.3f}  (raw counts)",
        fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(PNG, dpi=130)
    print(f"wrote: {PNG}")
    print(f"events={nev}  CPU hits={c_t.size}  GPU hits={g_t.size}  "
          f"ratio={g_t.size/max(c_t.size,1):.3f}")


if __name__ == "__main__":
    main()
