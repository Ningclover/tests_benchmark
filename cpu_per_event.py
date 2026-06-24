#!/usr/bin/env python3
"""Per-event CPU generated vs detected photon counts.

Mirrors the GPU plugin's per-event log lines:
    [SimphonyPlugin] EndOfEvent: nphoton=<generated>
    [SimphonyPlugin] EndOfEvent: nhit=<detected>

For the CPU edep-sim path these two numbers come from two different places,
because the CPU ROOT file stores ONLY detected hits (PhotonDetectors) — the
optical photons that miss the detector are tracked and killed, never saved:

  generated/event : summed from the cpu.log "[G4Scintillation] ... NumPhotons=N"
                    lines printed by our LD_PRELOAD G4Scintillation override
                    (EDEP_PRINT_MEANPHOTONS=1), delimited by "[Event] Begin Event:".
  detected/event  : counted from cpu.root EDepSimEvents.Event.PhotonDetectors.

Writes a per-event table and a summary to output/cpu_per_event.txt, and prints
GPU-log-style "EndOfEvent: nphoton=.. nhit=.." lines for direct comparison.
"""
import os
import re
import sys

import numpy as np
import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.gSystem.Load("libedepsim.so")

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
CPU_LOG = os.path.join(OUT, "cpu.log")
CPU_ROOT = os.path.join(OUT, "cpu.root")
TXT = os.path.join(OUT, "cpu_per_event.txt")

EVENT_RE = re.compile(r"\[Event\] Begin Event:")
# post-sampling realized photon count for one scint step (>0 only)
NPH_RE = re.compile(r"\[G4Scintillation\].*NumPhotons=([1-9]\d*)")


def generated_per_event(path):
    """Sum of realized NumPhotons per event, from the CPU log."""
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
            m = NPH_RE.search(line)
            if m:
                cur += int(m.group(1))
    if cur is not None:
        sums.append(cur)
    return np.array(sums, dtype=int)


def detected_per_event(path):
    """Detected photon hits per event, from PhotonDetectors in the ROOT file."""
    f = ROOT.TFile(path)
    t = f.Get("EDepSimEvents")
    out = []
    for i in range(t.GetEntries()):
        t.GetEntry(i)
        ev = t.Event
        n = 0
        for k in ev.PhotonDetectors:
            for h in k.second:
                if h.GetEnergyDeposit() > 0:
                    n += 1
        out.append(n)
    f.Close()
    return np.array(out, dtype=int)


def main():
    if not os.path.exists(CPU_LOG):
        print(f"ERROR: missing {CPU_LOG}", file=sys.stderr); sys.exit(2)
    if not os.path.exists(CPU_ROOT):
        print(f"ERROR: missing {CPU_ROOT}", file=sys.stderr); sys.exit(2)

    gen = generated_per_event(CPU_LOG)
    det = detected_per_event(CPU_ROOT)

    n = min(len(gen), len(det))
    if len(gen) != len(det):
        print(f"WARNING: {len(gen)} events in log vs {len(det)} in ROOT; "
              f"using first {n}", file=sys.stderr)
    gen, det = gen[:n], det[:n]

    eff = np.where(gen > 0, det / gen, 0.0)

    lines = []
    lines.append("# CPU per-event generated vs detected photons")
    lines.append("# generated = sum(G4Scintillation NumPhotons) from cpu.log")
    lines.append("# detected  = PhotonDetectors hits from cpu.root")
    lines.append(f"# {'event':>5}  {'nphoton':>9}  {'nhit':>7}  {'det/gen':>8}")
    for i in range(n):
        lines.append(f"  {i:>5}  {gen[i]:>9}  {det[i]:>7}  {eff[i]:>8.5f}")

    tot_gen, tot_det = int(gen.sum()), int(det.sum())
    summary = [
        "",
        "===== CPU summary (100 events) =====",
        f"  total generated photons : {tot_gen}",
        f"  total detected photons   : {tot_det}",
        f"  overall detection eff    : {tot_det/tot_gen:.5f}  ({100*tot_det/tot_gen:.3f}%)",
        f"  mean generated / event   : {gen.mean():.1f}",
        f"  mean detected  / event   : {det.mean():.1f}",
        f"  mean per-event det eff   : {eff.mean():.5f}",
        f"  det eff  min..max        : {eff.min():.5f} .. {eff.max():.5f}",
    ]

    text = "\n".join(lines + summary) + "\n"
    with open(TXT, "w") as fh:
        fh.write(text)

    # GPU-log-style lines for the first few events
    print("CPU EndOfEvent lines (GPU-log style):")
    for i in range(min(n, 10)):
        print(f"[CPU] EndOfEvent {i}: nphoton={gen[i]} nhit={det[i]}")
    print("  ...")
    print("\n".join(summary))
    print(f"\nwrote: {TXT}")


if __name__ == "__main__":
    main()
