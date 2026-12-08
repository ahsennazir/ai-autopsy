<div align="center">

# AI Autopsy

**A browser-based ONNX inspection workbench for profiling model execution, inspecting graph internals, and validating deterministic graph rewrites before export.**

<br>

<img src="docs/ai-autopsy-pipeline.svg" alt="AI Autopsy pipeline: upload model, inspect graph, inspect operators, edit graph, export model" width="100%">

<br>

<a href="https://ahsennazir.github.io/ai-autopsy/"><img src="https://img.shields.io/badge/Live_Portal-Open_AI_Autopsy-2563eb?style=for-the-badge&logo=githubpages&logoColor=white" alt="Open AI Autopsy live portal" height="36"></a>

<br><br>

![React](https://img.shields.io/badge/React-19-61dafb?style=flat-square&logo=react&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-6-3178c6?style=flat-square&logo=typescript&logoColor=white)
![Vite](https://img.shields.io/badge/Vite-8-646cff?style=flat-square&logo=vite&logoColor=white)
![ONNX Runtime Web](https://img.shields.io/badge/ONNX%20Runtime-Web-8b5cf6?style=flat-square)

[Live Portal](https://ahsennazir.github.io/ai-autopsy/) · [Features](#key-features) · [Getting Started](#getting-started) · [How It Works](#how-it-works)

</div>

---

## Introduction

AI Autopsy is a client-side tool for understanding what an ONNX model actually does at runtime. Load a `.onnx` file, and it parses the graph, executes the model in the browser with ONNX Runtime Web (WebGPU or WASM), and maps the profiler's per-kernel timings back onto the graph's operators.

On top of that inspection layer sits a **rewrite workbench**: it detects safe, deterministic graph optimizations, lets you stage them, re-runs the rewritten model against the baseline, and exports the optimized ONNX file with measured latency and graph deltas.

Everything runs locally in the browser. No model, input, or result ever leaves your machine.

### Test Environment

All development, testing, and benchmark figures in this project were produced on the following setup:

| | |
| --- | --- |
| **Hardware** | Apple M4 (Apple Silicon) |
| **Memory** | 16 GB unified memory |
| **Execution provider** | ONNX Runtime Web — WebGPU |
| **Reference model** | ResNet-18 (ONNX) |

ResNet-18 serves as the reference workload because its residual blocks (`Conv` → `Add` skip connection → `Relu`) exercise kernel fusion in ONNX Runtime. AI Autopsy surfaces these fused residual paths in the timing chart, marking operators that have no standalone runtime event as **Fused** instead of reporting misleading zero-time bars. Latency figures will differ on other hardware, browsers, and execution providers.

## Interface

<p align="center">
  <img src="docs/ai-autopsy-overview.png" alt="AI Autopsy workflow (left) and the inspection console UI (right)" width="100%">
</p>

## Why AI Autopsy

Debugging and optimizing ONNX models usually means switching between tools that each show half the picture:

- **Graph viewers** show structure but say nothing about runtime cost.
- **Raw profiler output** shows kernel timings but is too low-level to tie back to the model, especially once ops are fused.
- **Graph-editing scripts** apply rewrites blindly, with no immediate check on correctness or speed.

AI Autopsy connects these into one workflow: static graph structure, runtime profiling, intermediate feature maps, and verified rewrites, side by side.

## Key Features

### Graph Inspection
- Parses the ONNX protobuf directly: nodes, inputs, outputs, initializers, and tensor shapes.
- Reports operator count, parameter count, and estimated FLOPs.
- Interactive execution graph with PNG export.

### Runtime Profiling
- Detects the available accelerator (Apple Silicon, NVIDIA, AMD via **WebGPU**; Intel CPU via **WASM**).
- Runs the model in-browser and reports mean latency ± standard deviation, P95 latency, throughput, and runtime overhead.
- Per-operator timing chart with two modes:
  - **Runtime events** — only operators with measured kernel events.
  - **Full graph** — every operator; fused ops are shown as markers rather than misleading zero-time bars.

### Feature Map Inspection
- Select any operator in the graph or timing chart to visualize its intermediate output, computed from a sample input image.
- Shows input/output shapes, share of total runtime, and timing source.

### Rewrite Workbench
- Automatically identifies rewrite opportunities and classifies each as **editable**, **locked**, **skipped**, or **applied**, with an explanation for anything blocked.
- Stage rewrites, update a copy of the model, and preview the changed path in a minimal graph view.
- **Execute & Compare** runs baseline and rewritten models back-to-back and reports the difference.
- Export the rewritten model as a new `.onnx` file.

## Supported Rewrites

| Rewrite | Description |
| --- | --- |
| Remove inference `Dropout` | Drops `Dropout` nodes, which are no-ops at inference time. |
| `MatMul` + bias `Add` → `Gemm` | Fuses a matrix multiply and bias add into a single `Gemm` op. |
| Fold `Conv` bias `Add` | Folds a trailing bias add into the convolution. Locked automatically when the bias broadcast shape is incompatible. |

## Reported Metrics

| Category | Metrics |
| --- | --- |
| Latency | Mean execution time ± std. dev., P95 latency, time saved per inference and per 1,000 inferences |
| Throughput | Inferences/sec, before and after rewrite |
| Rewrites | Applied and skipped counts |
| Graph delta | Estimated FLOPs, parameter count, input/output file size |

> **Note:** FLOPs are static estimates derived from operator type and shape metadata, not hardware counter measurements.

## How It Works

The pipeline shown at the top of this page runs in five stages:

1. **Upload model** — Load a `.onnx` file. The protobuf is decoded into operators, tensors, and initializers.
2. **Inspect graph** — Explore the execution graph with tensor shapes, parameter counts, and estimated FLOPs.
3. **Inspect operators** — Profile the model on WebGPU or WASM, attribute kernel timings to individual operators, and view their feature maps.
4. **Edit graph** — Stage safe rewrites such as fusing `MatMul` + `Add` into `Gemm` or removing inference-time `Dropout`, then re-profile and compare against the baseline.
5. **Export model** — Download the optimized `.onnx` model.

## Getting Started

### Prerequisites

- **Node.js** 22 or newer
- A browser with **WebGPU** support (recent Chrome, Edge, or Safari) for GPU profiling. Other browsers fall back to WASM.

### Installation

```bash
git clone https://github.com/ahsennazir/ai-autopsy.git
cd ai-autopsy
npm install
```

### Development

```bash
npm run dev
```

Then open the local URL printed by Vite and load an `.onnx` model.

### Production Build

```bash
npm run build     # type-check and build to dist/
npm run preview   # serve the production build locally
```

### Linting

```bash
npm run lint
```

## Deployment

The app is deployed to GitHub Pages by the workflow in [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml), which builds and publishes on every push to `main`. The Vite `base` path is set to `/ai-autopsy/` in [`vite.config.ts`](vite.config.ts); change it if you deploy under a different path.

## Project Structure

```
ai-autopsy/
├── .github/workflows/   # GitHub Pages deployment
├── docs/                # README images
├── public/              # Static assets (favicon, sample input image)
├── src/
│   ├── App.tsx          # ONNX parsing, profiling, feature maps, rewrite engine, UI
│   ├── App.css          # Application styles
│   ├── index.css        # Global styles
│   └── main.tsx         # Entry point
├── index.html
└── vite.config.ts
```

## Tech Stack

- **[React 19](https://react.dev/)** and **[TypeScript](https://www.typescriptlang.org/)** for the UI
- **[Vite](https://vite.dev/)** for development and builds
- **[ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/)** for in-browser inference and profiling (WebGPU and WASM)
- **[protobuf.js](https://github.com/protobufjs/protobuf.js)** for low-level ONNX graph decoding and rewriting

## Limitations

- Profiling accuracy depends on the browser's WebGPU implementation; WASM runs do not report per-kernel GPU timings.
- Model inputs are generated from a bundled sample image, so the tool targets vision models with an image-shaped tensor input.
- Rewrites are limited to the deterministic patterns listed above.
