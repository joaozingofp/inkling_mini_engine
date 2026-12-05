# Inkling Mini Engine

Inkling Mini Engine is an experimental inference-engine project for running
large sparse language models on constrained consumer hardware. Its active
implementation target is **Qwen4-35B-A3B** on an AMD Radeon RX 7600
(`gfx1102`) paired with a Ryzen 5 5600X and 16 GB of system memory.

The goal is to make inference practical on this class of machine by combining
hardware-specific GPU kernels, CPU execution for cold experts, and deliberate
management of VRAM, system RAM, and storage. The work prioritizes measured
latency and bandwidth, numerical parity, predictable memory use, and long
context support over theoretical peak throughput.

## Architecture

The target model has 40 unlooped layers: 30 Gated DeltaNet layers and 10
Qwen Sparse Attention (QSA) layers, with top-8 routing across its sparse
Mixture-of-Experts layers. The planned decode path also includes four-stream
HyperConnections, the model's Engram lookup, and parameterized multi-token
prediction (MTP).

The planned runtime is a hybrid CPU/GPU system:

- **GPU:** C++20 and Vulkan compute shaders, compiled to SPIR-V and run through
  Mesa RADV. Native NVFP4 weights are prioritized for hot VRAM residents;
  GPU kernels cover recurrent state updates, sparse attention, and expert
  computation.
- **CPU:** Zen 3 AVX2 executes selected cold, lower-bit experts from system
  RAM when that is faster than transferring them to the GPU.
- **Memory and storage:** Expert residency is designed across VRAM, RAM, and
  NVMe. Asynchronous `io_uring` reads and a bounded Engram page cache are part
  of the planned runtime; the primary long-context mode aims to avoid NVMe
  expert misses.
- **Validation:** Hardware probes, ACO ISA inspection, and numerical parity
  gates are used to evaluate kernels and runtime milestones.

## Current state

The project has completed hardware characterization and documented the
Phase 0.8D micro-gate results in
[`EMPIRICAL_BASELINE.md`](.agents/context/EMPIRICAL_BASELINE.md). The
documented GPU kernel/ISA gates pass. CPU AVX2 probes establish a useful
execution range for cold experts. Engram I/O at the default MTP depth is a
soft pass rather than a hard latency pass, so the plan calls for a host-RAM
page cache and uses MTP depth 2 as the default.

The Phase 1 architecture and acceptance criteria are recorded in the
[Qwen4 implementation plan](IMPLEMENTATION_PLAN_QWEN4.md). The repository
currently contains Phase 0 probes, selected GPU kernels, and upstream Qwen4
model metadata. The planned packers, general runtime, end-to-end parity
harnesses, and full 40-layer decode bring-up are not yet represented as a
complete runnable engine; Milestones 1A–1D remain implementation work.
Throughput figures in the plan are projections, not end-to-end benchmark
results.

## Project notes

The material in [`.agents/context`](.agents/context) includes research that
originally focused on the Inkling 2 Mini model. That work informs the
hardware and optimization background, while the active model scope and
implementation decisions are defined by `IMPLEMENTATION_PLAN_QWEN4.md`.
The machine-specific measurements should not be read as general performance
claims for other GPUs or systems.
