#!/usr/bin/env python3
"""Per-event CPU vs GPU light comparison from a single DUAL-mode run.

A DUAL run (EDEP_SIMPHONY_DUAL=1) writes BOTH light simulations into one
ROOT file (output/dual.root):
  CPU : edep-sim tracks stock-G4Scintillation photons to the SurfaceSD
        -> EDepSimEvents.Event.PhotonDetectors          (detected)
  GPU : the plugin emits gensteps, eic-opticks propagates them
        -> GPUPhotonHits TTree                           (detected)

Generated-photon counts are NOT stored in the ROOT file, so they come from
output/dual.log:
  CPU generated : sum of "[G4Scintillation] ... NumPhotons=N" per event
                  (printed by the LD_PRELOAD override, EDEP_PRINT_MEANPHOTONS=1)
  GPU generated : sum of "[SimphonyScintProcess] ... NumTracks=N" per event

Because both light sims share the SAME primaries, RNG seed and DokeBirks visE
within one run, the CPU and GPU paths see (statistically) the same generation
and differ only in optical transport/detection.

Writes a per-event table + summary to output/dual_per_event.txt, and prints
GPU-log-style "EndOfEvent: nphoton=.. nhit=.." lines for both paths.
"""
import os
import re
import sys
from collections import Counter

import numpy as np
import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.gSystem.Load("libedepsim.so")

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
LOG = os.path.join(OUT, "dual.log")
ROOTF = os.path.join(OUT, "dual.root")
TXT = os.path.join(OUT, "dual_per_event.txt")

EVENT_RE = re.compile(r"\[Event\] Begin Event:")
CPU_GEN_RE = re.compile(r"\[G4Scintillation\].*NumPhotons=([1-9]\d*)")
GPU_GEN_RE = re.compile(r"\[SimphonyScintProcess\] step .*NumTracks=([1-9]\d*)")


def per_event_sum(path, count_re):
    """Sum of matched per-step counts per event, delimited by Begin Event."""
    sums, cur = [], None
    with open(path, "r", errors="ignore") as f:
        for line in f:
            if EVENT_RE.search(line):
                if cur is not None:
                    sums.append(cur)
                cur = 0
                continue
            if cur is None:
                continue
            m = count_re.search(line)
            if m:
                cur += int(m.group(1))
    if cur is not None:
        sums.append(cur)
    return np.array(sums, dtype=int)


def cpu_detected(path):
    f = ROOT.TFile.Open(path)
    t = f.Get("EDepSimEvents")
    out = []
    for i in range(t.GetEntries()):
        t.GetEntry(i)
        ev = t.Event
        out.append(sum(1 for k in ev.PhotonDetectors for h in k.second
                       if h.GetEnergyDeposit() > 0))
    n = t.GetEntries()
    f.Close()
    return np.array(out, dtype=int), n


def gpu_detected(path, nev):
    f = ROOT.TFile.Open(path)
    gt = f.Get("GPUPhotonHits")
    c = Counter()
    if gt:
        for i in range(gt.GetEntries()):
            gt.GetEntry(i)
            c[int(gt.EventId)] += 1
    f.Close()
    return np.array([c.get(i, 0) for i in range(nev)], dtype=int)


def main():
    for p in (LOG, ROOTF):
        if not os.path.exists(p):
            print(f"ERROR: missing {p}", file=sys.stderr); sys.exit(2)

    cpu_det, nev = cpu_detected(ROOTF)
    gpu_det = gpu_detected(ROOTF, nev)
    cpu_gen = per_event_sum(LOG, CPU_GEN_RE)
    gpu_gen = per_event_sum(LOG, GPU_GEN_RE)

    n = min(nev, len(cpu_gen), len(gpu_gen))
    cpu_gen, gpu_gen = cpu_gen[:n], gpu_gen[:n]
    cpu_det, gpu_det = cpu_det[:n], gpu_det[:n]

    def eff(d, g):
        return np.where(g > 0, d / g, 0.0)

    cpu_eff, gpu_eff = eff(cpu_det, cpu_gen), eff(gpu_det, gpu_gen)

    lines = [
        "# DUAL-mode per-event CPU vs GPU light comparison (one run, one file)",
        "# generated from dual.log (CPU NumPhotons / GPU NumTracks), "
        "detected from dual.root",
        f"# {'event':>5} {'CPUgen':>8} {'CPUdet':>7} {'CPUeff':>8}  "
        f"{'GPUgen':>8} {'GPUdet':>7} {'GPUeff':>8}",
    ]
    for i in range(n):
        lines.append(
            f"  {i:>5} {cpu_gen[i]:>8} {cpu_det[i]:>7} {cpu_eff[i]:>8.5f}  "
            f"{gpu_gen[i]:>8} {gpu_det[i]:>7} {gpu_eff[i]:>8.5f}")

    summary = [
        "",
        f"===== DUAL summary ({n} events) =====",
        f"  CPU : gen={cpu_gen.sum():>9}  det={cpu_det.sum():>7}  "
        f"eff={cpu_det.sum()/cpu_gen.sum():.5f} ({100*cpu_det.sum()/cpu_gen.sum():.3f}%)",
        f"  GPU : gen={gpu_gen.sum():>9}  det={gpu_det.sum():>7}  "
        f"eff={gpu_det.sum()/gpu_gen.sum():.5f} ({100*gpu_det.sum()/gpu_gen.sum():.3f}%)",
        f"  gen ratio  GPU/CPU = {gpu_gen.sum()/cpu_gen.sum():.4f}",
        f"  det ratio  GPU/CPU = {gpu_det.sum()/cpu_det.sum():.4f}",
        f"  eff ratio  GPU/CPU = "
        f"{(gpu_det.sum()/gpu_gen.sum())/(cpu_det.sum()/cpu_gen.sum()):.4f}",
    ]

    text = "\n".join(lines + summary) + "\n"
    with open(TXT, "w") as fh:
        fh.write(text)

    print("Per-event EndOfEvent lines (first 10):")
    for i in range(min(n, 10)):
        print(f"[CPU] event {i}: nphoton={cpu_gen[i]} nhit={cpu_det[i]}    "
              f"[GPU] nphoton={gpu_gen[i]} nhit={gpu_det[i]}")
    print("\n".join(summary))
    print(f"\nwrote: {TXT}")


if __name__ == "__main__":
    main()
