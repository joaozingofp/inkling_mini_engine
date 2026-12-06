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

The project has completed hardware characterization and Gate 0.8D, and
Milestones 1A, 1B, and 1C have passed and been signed off. These milestones
deliver the Python oracle and packers, Vulkan/`io_uring`/AVX2 runtime, and
single-layer DeltaNet/Engram and QSA parity slices. Milestone 1D is ready to
start; it covers full 40-layer real-checkpoint bring-up and long-context
validation. Throughput figures in the plan are projections, not full-model
end-to-end benchmark results.

## Roadmap and projected progress

The effort weights below are planning estimates. On that basis, completed
work through Milestone 1C represents about **55% of the planned effort**; the
remaining phases are future work, not delivery-date commitments.

| Phase | Effort | Status | Core deliverables | Exit gate |
| --- | ---: | --- | --- | --- |
| **Phase 0 + Gate 0.8D: Silicon and spec lock** | 25% | **100% done** | Hardware characterization; ACO ISA and roofline probes; locked Qwen4 implementation plan and upstream model metadata. | `gate-0.8d-passed`; hardware assumptions validated on the target machine. |
| **Phase 1A–1C: Core engine and dual slices** | 30% | **100% done** | **1A:** HF-locked Python M0 oracle, streaming `.q4k` and `.engram` packers, quantization and quality guards. **1B:** Vulkan runtime, BDA arena, ReBAR, ERT, `io_uring`, AVX2 expert execution, and startup self-tests. **1C:** DeltaNet/Engram/MoE Slice A and QSA/MoE Slice B. | `ctest -L 1A/1B/1C` passes on target hardware; no ACO spills or scratch; MTP rollback is bit-exact. |
| **Phase 1D: 40-layer real-checkpoint bring-up** | 20% | **0% — ready to start** | Pack the Qwen4-35B-A3B checkpoint and Engram data; validate quality; bring up headless 32k/264k and Wayland 32k decode, `.kvc` v2 save/restore, and MTP. | Coherent generation with zero headless disk-expert misses, repeatable output, quality gates met, and bit-exact restore. |
| **Phase 2: Prefill, serving, and polish** | 15% | **0%** | Chunked long-context prefill, CLI and OpenAI-compatible HTTP serving, and stability/performance validation. | Sustained multi-turn sessions at 32k–264k without OOM, TDR, or swap drift. |
| **Phase 3: Qwen 4.x ecosystem** | 10% | **0%** | Config-driven support for additional Qwen 4.x checkpoints; optional vision and Multi-LoRA support; automated benchmark and quality-regression suite. | Bring up a second Qwen 4.x checkpoint without engine-code changes. |

## Project notes

The material in [`.agents/context`](.agents/context) includes research that
originally focused on the Inkling 2 Mini model. That work informs the
hardware and optimization background, while the active model scope and
implementation decisions are defined by `IMPLEMENTATION_PLAN_QWEN4.md`.
The machine-specific measurements should not be read as general performance
claims for other GPUs or systems.
