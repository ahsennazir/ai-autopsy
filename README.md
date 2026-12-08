<div align="center">

# AI Autopsy

**A browser-based ONNX inspection workbench for profiling model execution, inspecting graph internals, and validating deterministic graph rewrites before export.**

<p>
<a href="https://ahsennazir.github.io/ai-autopsy/"><img src="https://img.shields.io/badge/Live_Portal-Open_AI_Autopsy-2563eb?style=for-the-badge&logo=githubpages&logoColor=white" alt="Open AI Autopsy live portal"></a>&nbsp;<img src="https://img.shields.io/badge/React-19-61dafb?style=for-the-badge&logo=react&logoColor=white" alt="React 19">&nbsp;<img src="https://img.shields.io/badge/TypeScript-6-3178c6?style=for-the-badge&logo=typescript&logoColor=white" alt="TypeScript 6">&nbsp;<img src="https://img.shields.io/badge/Vite-8-646cff?style=for-the-badge&logo=vite&logoColor=white" alt="Vite 8">&nbsp;<img src="https://img.shields.io/badge/ONNX_Runtime-Web-7c3aed?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX Runtime Web">
</p>

<img src="docs/ai-autopsy-pipeline.svg" alt="AI Autopsy pipeline: upload model, inspect graph, inspect operators, edit graph, export model" width="100%">

[Live Portal](https://ahsennazir.github.io/ai-autopsy/) · [Architecture](#3-architecture) · [Rewrite Catalog](#5-rewrite-catalog) · [Methodology](#6-measurement-methodology) · [Getting Started](#7-getting-started)

</div>

---

## Contents

1. [Overview](#1-overview)
2. [Test Environment](#2-test-environment)
3. [Architecture](#3-architecture)
4. [Features](#4-features)
5. [Rewrite Catalog](#5-rewrite-catalog)
6. [Measurement Methodology](#6-measurement-methodology)
7. [Getting Started](#7-getting-started)
8. [Deployment](#8-deployment)
9. [Project Structure](#9-project-structure)
10. [Tech Stack](#10-tech-stack)
11. [Limitations](#11-limitations)

---

## 1. Overview

AI Autopsy is a client-side workbench for analyzing what an ONNX model does at runtime. It decodes the model's protobuf graph, executes it in the browser with **ONNX Runtime Web** on **WebGPU**, and attributes per-kernel profiler events back to individual graph operators.

On top of this inspection layer, a **rewrite workbench** detects deterministic graph optimizations, applies the selected ones to a copy of the model, benchmarks the rewritten model against the baseline, and exports the result as a new `.onnx` file.

| Property | Value |
| --- | --- |
| Input | Any `.onnx` model with an image-shaped tensor input |
| Execution | ONNX Runtime Web, WebGPU execution provider |
| Output | Profiling report, feature maps, graph PNG, rewritten `.onnx` |
| Data handling | Fully local: models, inputs, and results never leave the browser |

### Motivation

Existing tooling covers each part of the optimization loop in isolation:

| Tool category | Provides | Missing |
| --- | --- | --- |
| Graph viewers | Static topology and tensor shapes | Any notion of runtime cost |
| Raw profilers | Per-kernel timings | Mapping back to model operators, especially after kernel fusion |
| Graph-editing scripts | Programmatic rewrites | Immediate verification of correctness and latency impact |

AI Autopsy unifies these into a single loop: **inspect → profile → rewrite → re-profile → export**.

## 2. Test Environment

All development, validation, and benchmark figures were produced on the following configuration:

| Component | Specification |
| --- | --- |
| Hardware | Apple M4 (Apple Silicon) |
| Memory | 16 GB unified memory |
| Execution provider | ONNX Runtime Web, WebGPU |
| Reference model | ResNet-18 (ONNX, 51 operators, 11.7 M parameters, ~3.6 GFLOPs est.) |

**Why ResNet-18.** Its residual blocks (`Conv` → `Add` skip connection → `Relu`) are fused by ONNX Runtime into combined kernels. This makes it a good stress test for operator-to-kernel attribution: operators absorbed into a fused kernel have no standalone profiler event, and AI Autopsy marks them as **Fused** instead of reporting a misleading 0 ms.

> Latency figures are hardware-, browser-, and driver-specific. Results on other systems will differ.

### Interface

<p align="center">
  <img src="docs/ai-autopsy-overview.png" alt="AI Autopsy workflow (left) and the inspection console with ResNet-18 loaded (right)" width="100%">
</p>

## 3. Architecture

The application runs as a single-page client with no backend. Processing is organized into five stages:

| # | Stage | Operation | Produces |
| --- | --- | --- | --- |
| 1 | **Upload model** | Decode the ONNX protobuf (`ModelProto` → `GraphProto`) | Nodes, initializers, value shapes |
| 2 | **Inspect graph** | Build execution order, group nodes into layers, compute static statistics | Operator / parameter counts, estimated FLOPs |
| 3 | **Inspect operators** | Run a profiled inference session, map kernel events to nodes, extract intermediate outputs | Per-operator latency, feature maps |
| 4 | **Edit graph** | Detect rewrite candidates, apply staged rewrites to a model copy, re-benchmark | Rewritten graph, baseline vs. variant comparison |
| 5 | **Export model** | Re-serialize the rewritten graph | Optimized `.onnx` file |

## 4. Features

### 4.1 Graph Inspection

- Direct protobuf decoding of nodes, inputs, outputs, initializers, and tensor shapes.
- Static statistics: operator count, editable-rewrite count, parameter count, estimated FLOPs.
- Linear execution-graph view with node selection and **PNG export**.

### 4.2 Runtime Profiling

- WebGPU adapter detection, with the device class (Apple Silicon, NVIDIA, AMD, Intel) resolved from adapter info.
- Profiled execution reporting mean latency ± standard deviation, P95 latency, and unattributed runtime overhead.
- Per-operator timing chart with two views:

| View | Shows |
| --- | --- |
| **Runtime events** | Only operators that produced a measured kernel event |
| **Full graph** | Every operator; fused operators appear as markers rather than zero-length bars |

### 4.3 Feature Map Inspection

- Selecting an operator in the graph or timing chart renders its intermediate output for the sample input.
- Detail panel: latency, input / output shapes, share of total runtime, timing source, and layer name.

### 4.4 Rewrite Workbench

- Automatic detection of rewrite candidates, each classified as **editable**, **locked**, **staged**, or **applied**.
- Locked candidates show the precondition that blocked them.
- Staged rewrites are applied to a model copy and previewed in a minimal graph view with changed operators highlighted.
- **Execute & Compare** benchmarks baseline and rewritten models under the same protocol.
- **Export ONNX** downloads the rewritten model.

## 5. Rewrite Catalog

### 5.1 Editable rewrites

| Rewrite | Pattern | Preconditions |
| --- | --- | --- |
| Remove inference `Dropout` | `X → Dropout → Y` ⇒ `X → Y` | Dropout output is not a graph output; mask output is unused |
| `MatMul` + bias `Add` → `Gemm` | `MatMul → Add(bias)` ⇒ `Gemm` | `MatMul` has a single consumer; bias is an initializer |
| Fold `Conv` bias `Add` | `Conv → Add(bias)` ⇒ `Conv(bias)` | `Conv` has a single consumer and no existing bias; bias is 1-D `[out_channels]` |

### 5.2 Detected, currently locked

These candidates are detected and reported, but are not yet editable:

| Candidate | Pattern | Blocking reason |
| --- | --- | --- |
| Remove unreachable nodes | Nodes not contributing to any graph output | Requires whole-graph value pruning |
| Bypass `Identity` | `X → Identity → Y` | Identity bypass editor not enabled |
| Fold input normalization | `Sub → Div → Conv` | Requires rewriting first-layer weight and bias tensors |

## 6. Measurement Methodology

### 6.1 Benchmark protocol

| Parameter | Value |
| --- | --- |
| Warm-up runs | 1 (excluded from statistics) |
| Measured runs | 500 |
| Timer | `performance.now()` around each `session.run()` |
| Input | Bundled sample image, resized to the model's input resolution (224 × 224 if dynamic), NCHW or NHWC |
| Kernel timing | ONNX Runtime WebGPU profiler (`env.webgpu.profiling`) |

### 6.2 Reported metrics

| Metric | Definition |
| --- | --- |
| Execution time | Mean ± standard deviation over the measured runs |
| P95 latency | 95th percentile of the measured runs |
| Throughput | Inferences per second, `1000 / mean_ms` |
| Latency saved | Baseline − variant mean, per inference and per 1,000 inferences |
| Runtime overhead | Total latency minus the sum of kernel times mapped to operators |
| Graph delta | Change in estimated FLOPs, parameter count, and model file size |

### 6.3 FLOPs estimation

FLOPs are **static estimates** computed from operator type and shape metadata, not hardware counter measurements:

| Operator | Estimate |
| --- | --- |
| `Conv` | `2 × output_elements × (C_in / groups) × K_h × K_w` |
| `Gemm`, `MatMul` | `2 × K × N` (from weight shape) |
| `Add`, `Sub`, `Mul`, `Div`, `Relu` | `output_elements` |
| Other operators | Not counted |

## 7. Getting Started

### 7.1 Prerequisites

| Requirement | Version |
| --- | --- |
| Node.js | 22 or newer |
| Browser | WebGPU-capable: Chrome / Edge 113+, or a recent Safari with WebGPU enabled |

### 7.2 Install and run

```bash
git clone https://github.com/ahsennazir/ai-autopsy.git
cd ai-autopsy
npm install
npm run dev
```

Open the local URL printed by Vite and drop a `.onnx` model onto the page.

### 7.3 Scripts

| Command | Description |
| --- | --- |
| `npm run dev` | Start the Vite development server |
| `npm run build` | Type-check with `tsc` and build to `dist/` |
| `npm run preview` | Serve the production build locally |
| `npm run lint` | Run ESLint |

## 8. Deployment

The app is published to **GitHub Pages** by [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml) on every push to `main`.

| Setting | Value |
| --- | --- |
| Pages source | GitHub Actions (Settings → Pages) |
| Vite `base` | `/ai-autopsy/`, set in [`vite.config.ts`](vite.config.ts) |
| Live URL | https://ahsennazir.github.io/ai-autopsy/ |

When deploying under a different repository name or path, update `base` accordingly.

## 9. Project Structure

```
ai-autopsy/
├── .github/workflows/
│   └── deploy-pages.yml   # Build and publish to GitHub Pages
├── docs/                  # README figures
├── public/                # Static assets (favicon, sample input image)
├── src/
│   ├── App.tsx            # ONNX decoding, profiling, feature maps, rewrite engine, UI
│   ├── App.css            # Application styles
│   ├── index.css          # Global tokens and base styles
│   └── main.tsx           # Entry point
├── index.html
└── vite.config.ts
```

## 10. Tech Stack

| Layer | Technology |
| --- | --- |
| UI | [React 19](https://react.dev/), [TypeScript](https://www.typescriptlang.org/) |
| Build | [Vite](https://vite.dev/) |
| Inference and profiling | [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) (WebGPU) |
| Graph decoding and rewriting | [protobuf.js](https://github.com/protobufjs/protobuf.js) (low-level reader) |
| Hosting | GitHub Pages via GitHub Actions |

## 11. Limitations

- **WebGPU is required.** Profiling and execution depend on a WebGPU adapter; browsers without WebGPU cannot run models.
- **Vision inputs only.** Inputs are generated from a bundled sample image, so models must accept an image-shaped tensor (`[N, C, H, W]` or `[N, H, W, C]`).
- **Profiler fidelity.** Kernel timings depend on the browser's WebGPU implementation and on ONNX Runtime's kernel naming. Unmatched time is reported as runtime overhead.
- **Rewrite coverage.** Only the patterns in [§5.1](#51-editable-rewrites) are editable. The candidates in [§5.2](#52-detected-currently-locked) are detected but locked.
- **FLOPs are estimates.** See [§6.3](#63-flops-estimation).
