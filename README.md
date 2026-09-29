# AI Autopsy

Browser-based ONNX inspection workbench for profiling model execution, inspecting graph internals, and validating deterministic graph rewrites before export.

![AI Autopsy UI](docs/ai-autopsy-ui.png)

## Use Case

AI Autopsy helps debug and optimize ONNX models when raw profiler output is too low-level and graph viewers do not explain runtime behavior. It connects static graph structure with ONNX Runtime Web profiling so fused ops, hot kernels, tensor shapes, feature maps, and rewrite candidates can be reviewed in one workflow.

![AI Autopsy Flow](docs/ai-autopsy-flow.png)

## Salient Features

- **ONNX graph inspection:** parse model graph, inputs, outputs, initializers, tensor shapes, parameters, and estimated FLOPs.
- **Runtime profiling:** execute the model in-browser through ONNX Runtime Web and report mean latency, standard deviation, P95, throughput, and runtime overhead.
- **Timing chart modes:** view measured `Runtime events` only, or switch to `Full graph` where fused ops are shown as markers instead of fake zero-time bars.
- **Feature map inspection:** select graph/timing rows and inspect intermediate outputs using the sample input image.
- **Deterministic rewrite workbench:** stage safe graph edits, update a model copy, compare baseline vs rewritten output, then export ONNX.
- **Rewrite safety states:** editable, locked, skipped, and applied rewrites are visually separated with blocking reasons.
- **Export artifacts:** export graph PNGs and rewritten ONNX models.

## Supported Rewrite Examples

- Remove inference-only `Dropout`
- Rewrite `MatMul + bias Add` into `Gemm`
- Lock unsafe Conv bias folds when broadcast shape is incompatible

## Metrics

- Mean execution time with standard deviation
- P95 latency
- Throughput delta
- Applied/skipped rewrite count
- Estimated FLOPs delta
- Parameter delta
- Input/output ONNX file size

`FLOPs` are static graph estimates from op type and shape metadata, not hardware counter measurements.

## Run Locally

```bash
npm install
npm run dev
```

Build:

```bash
npm run build
```

Preview:

```bash
npm run preview
```

## Stack

React, TypeScript, Vite, ONNX Runtime Web, protobuf-based ONNX graph parsing.
