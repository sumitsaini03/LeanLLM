# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

static HTML/CSS/JS (no build step; easy to host or serve locally)

## Users

General local LLM users on consumer hardware (4–8 GB VRAM) who need to fit, benchmark, and tune quantized models within tight GPU memory limits.

## Product Purpose

Provide reproducible VRAM, RAM, and throughput benchmarking, engine comparisons, and launch configurations for running local LLMs on 6 GB GPUs (reference baseline: RTX 3050 6 GB Laptop GPU).

## Positioning

Grounded in reproducible hardware baselines, measured memory/throughput runs, and concrete local launch configs tuned for consumer 4–8 GB GPUs rather than cloud-scale assumptions or unverified estimates.

## Operating Context

- Local repository layout: `engine/`, `configs/`, `benchmarks/`, `scripts/`, `models/`, `docs/`
- Large artifacts and runtime directories are excluded from git (`.gitignore`: `models/`, `engine/`, `*.gguf`, `*.bin`, `*.safetensors`, `*.zip`, `__pycache__/`, `.venv/`, `*.log`)
- Hardware reference baseline captured on Windows with `nvidia-smi` and system RAM inspection

## Capabilities and Constraints

- Target hardware envelope: consumer 4–8 GB VRAM GPUs; primary reference machine is 6 GB VRAM (`6144 MiB`) and ~23.7 GiB system RAM
- Web interface must stay plain static HTML/CSS/JS with no build step
- No UI implementation, engine binaries, downloaded models, launch configs, or benchmark results exist in the repo yet
- Any future simulated or placeholder numbers must be clearly labeled and never presented as measured results

## Brand Commitments

- Working project name: `LeanLLM-6GB`
- No visual brand assets, palette, or typography commitments established yet

## Evidence on Hand

- [docs/hardware_baseline.txt](docs/hardware_baseline.txt):
  - GPU: `NVIDIA GeForce RTX 3050 6GB Laptop GPU`, `6144 MiB` total VRAM, `5112 MiB` free at capture, driver `621.40`, compute cap `8.6`
  - RAM: `TotalPhysicalMemory=25439199232` bytes (~23.7 GiB)
- No benchmark logs, evaluation scores, screenshots, model configs, or live engine outputs are present in the repo yet — do not fabricate them.

## Product Principles

- Anchor every configuration and claim to reproducible hardware measurements.
- Keep memory headroom and OOM risk transparent for 4–8 GB GPU budgets.
- Prefer simple, inspectable local tooling and zero-build web assets.
- Clearly distinguish real imported measurements from sample or estimated values.
