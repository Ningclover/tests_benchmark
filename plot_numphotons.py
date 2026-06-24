#!/usr/bin/env python3
"""Plot the per-event distribution of sum(NumPhotons) for CPU vs GPU.

Generation-side comparison (independent of optical transport/detection):
  CPU  log line:  [G4Scintillation]   ... NumPhotons=<N>   (our LD_PRELOAD override)
  GPU  log line:  [SimphonyScintProcess] step ... NumTracks=<N>  (plugin)

Both <N> are the realized (post Gauss/Poisson sampling) scintillation photon
count for one charged-particle step. We sum them per event (events delimited by
"[Event] Begin Event:") and histogram the per-event totals.

Reads : output/cpu.log, output/gpu.log
Writes: output/numphotons_per_event.png, output/numphotons_stats.txt
"""
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
CPU_LOG = os.path.join(OUT, "cpu.log")
GPU_LOG = os.path.join(OUT, "gpu.log")
PNG = os.path.join(OUT, "numphotons_per_event.png")
TXT = os.path.join(OUT, "numphotons_stats.txt")

EVENT_RE = re.compile(r"\[Event\] Begin Event:")
# Count only photon-PRODUCING scint steps so CPU and GPU are compared on the
# same basis. The CPU override prints "NumPhotons=0" for steps where sampling
# rounded to zero (before its fNumPhotons<=0 cut); the GPU only prints its
# "NumTracks=" line after the NumTracks<=0 cut. Excluding NumPhotons=0 lines
# makes both count productive steps only. [1-9]\d* matches 1,2,... not 0.
CPU_RE = re.compile(r"\[G4Scintillation\].*NumPhotons=([1-9]\d*)")
GPU_RE = re.compile(r"\[SimphonyScintProcess\] step .*NumTracks=([1-9]\d*)")


def per_event(path, count_re):
    """Per-event (sum of matched photon counts, number of matched scint steps).

    Returns two numpy arrays of equal length (one entry per event).
    """
    sums, steps = [], []
    cur_sum = cur_steps = None
    with open(path, "r", errors="ignore") as f:
        for line in f:
            if EVENT_RE.search(line):
                if cur_sum is not None:
                    sums.append(cur_sum)
                    steps.append(cur_steps)
                cur_sum = 0
                cur_steps = 0
                continue
            if cur_sum is None:
                continue
            m = count_re.search(line)
            if m:
                cur_sum += int(m.group(1))
                cur_steps += 1
    if cur_sum is not None:
        sums.append(cur_sum)
        steps.append(cur_steps)
    return np.array(sums, dtype=float), np.array(steps, dtype=float)


def describe(name, photons, steps):
    if len(photons) == 0:
        return f"{name}: NO DATA\n"
    return (f"{name}:\n"
            f"  events                  : {len(photons)}\n"
            f"  mean sum NumPhotons      : {photons.mean():.1f}\n"
            f"  std  sum NumPhotons      : {photons.std(ddof=1):.1f}\n"
            f"  median sum NumPhotons    : {np.median(photons):.1f}\n"
            f"  total photons            : {photons.sum():.0f}\n"
            f"  mean scint steps / event : {steps.mean():.2f}\n"
            f"  std  scint steps / event : {steps.std(ddof=1):.2f}\n"
            f"  min..max scint steps     : {steps.min():.0f} .. {steps.max():.0f}\n"
            f"  mean photons / step      : {photons.sum()/max(steps.sum(),1):.1f}\n")


def _hist_pair(ax, cpu, gpu, bins, xlabel, title, density=False):
    if len(cpu):
        ax.hist(cpu, bins=bins, alpha=0.55, color="C0", density=density,
                edgecolor="k", linewidth=0.3,
                label=(f"CPU (mu={cpu.mean():.0f})" if not density else "CPU"))
    if len(gpu):
        ax.hist(gpu, bins=bins, alpha=0.55, color="C3", density=density,
                edgecolor="k", linewidth=0.3,
                label=(f"GPU (mu={gpu.mean():.0f})" if not density else "GPU"))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("PDF" if density else "events")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)


def main():
    cpu_ph, cpu_st = per_event(CPU_LOG, CPU_RE)
    gpu_ph, gpu_st = per_event(GPU_LOG, GPU_RE)

    summary = describe("CPU (G4Scintillation)", cpu_ph, cpu_st) + "\n" \
            + describe("GPU (SimphonyScintProcess)", gpu_ph, gpu_st)
    if len(cpu_ph) and len(gpu_ph):
        summary += (f"\nmean ratio GPU/CPU  photons = "
                    f"{gpu_ph.mean()/cpu_ph.mean():.4f}\n"
                    f"mean ratio GPU/CPU  steps   = "
                    f"{gpu_st.mean()/cpu_st.mean():.4f}\n")
    print(summary)
    with open(TXT, "w") as fh:
        fh.write(summary)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # row 0: per-event generated photons
    plo = min(cpu_ph.min() if len(cpu_ph) else 0, gpu_ph.min() if len(gpu_ph) else 0)
    phi = max(cpu_ph.max() if len(cpu_ph) else 1, gpu_ph.max() if len(gpu_ph) else 1)
    pbins = np.linspace(plo * 0.95, phi * 1.05, 40)
    _hist_pair(axes[0, 0], cpu_ph, gpu_ph, pbins,
               "sum of NumPhotons per event",
               "Per-event generated scintillation photons")
    _hist_pair(axes[0, 1], cpu_ph, gpu_ph, pbins,
               "sum of NumPhotons per event",
               "Photons — shape (normalized)", density=True)

    # row 1: per-event scintillation step count
    slo = min(cpu_st.min() if len(cpu_st) else 0, gpu_st.min() if len(gpu_st) else 0)
    shi = max(cpu_st.max() if len(cpu_st) else 1, gpu_st.max() if len(gpu_st) else 1)
    sbins = np.arange(slo - 0.5, shi + 1.5, 1)
    _hist_pair(axes[1, 0], cpu_st, gpu_st, sbins,
               "scintillation steps per event",
               "Per-event number of scintillation steps")
    _hist_pair(axes[1, 1], cpu_st, gpu_st, sbins,
               "scintillation steps per event",
               "Steps — shape (normalized)", density=True)

    fig.suptitle("Benchmark nested-shell geo, 1 MeV e-, 100 events: per-event "
                 "generated photons & scint steps (CPU G4Scintillation vs GPU plugin)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(PNG, dpi=140)
    print(f"wrote: {PNG}")
    print(f"wrote: {TXT}")


if __name__ == "__main__":
    main()
