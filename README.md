# AI Autopsy

AI Autopsy is a browser-based ONNX inspection workbench for understanding model execution, finding runtime bottlenecks, and safely testing deterministic graph rewrites before export.

It combines static ONNX graph analysis with ONNX Runtime Web profiling so you can see both what the model contains and how it actually behaves on the detected runtime.

## Why It Helps

- **Find bottlenecks faster:** profile operator timing, identify measured runtime events, and separate fused graph ops from real standalone kernels.
- **Keep graph context visible:** inspect the execution graph, tensor shapes, feature maps, operator families, parameters, estimated FLOPs, and tensor sizes in one place.
- **Avoid fake timing data:** fused ops are shown as fused markers, not zero-time bars.
- **Test safe rewrites:** stage deterministic edits such as inference Dropout removal or MatMul plus bias Add fusion, then compare baseline vs rewritten ONNX output.
- **Export with confidence:** review latency, throughput, graph delta, file size changes, and skipped rewrites before downloading the updated model.

## Core Workflow

1. Upload an `.onnx` model.
2. Run the baseline profile.
3. Inspect the graph, operator timings, feature maps, and tensor metadata.
4. Open the ONNX Workbench.
5. Stage editable deterministic rewrites.
6. Update the graph copy.
7. Execute and compare baseline vs rewritten model.
8. Export the updated ONNX file when the result is acceptable.

## Runtime Views

The timing chart has two modes:

- **Runtime events:** shows only measured profiler rows from ONNX Runtime.
- **Full graph:** shows the complete graph path; fused ops appear as thin `Fused` markers with no fabricated duration.

Runtime overhead is excluded from the operator timing chart and summarized in the chart header when present.

## Rewrite Safety

AI Autopsy only marks a rewrite editable when the local graph pattern is safe for the current editor. Locked rows remain visible with the reason they are blocked.

Examples:

- Remove inference-only `Dropout`
- Rewrite `MatMul + bias Add` into `Gemm`
- Lock Conv bias folding when the Add bias shape is not compatible

## Metrics

The app reports:

- Mean execution time and standard deviation
- P95 latency in rewrite comparisons
- Throughput change
- Applied and skipped rewrite counts
- Estimated FLOPs delta
- Parameter delta
- Input and output ONNX file sizes

FLOPs are static graph estimates based on op type and shape metadata. They are not hardware counter measurements.

## Development

```bash
npm install
npm run dev
```

Build:

```bash
npm run build
```

Preview production build:

```bash
npm run preview
```

## Stack

- React
- TypeScript
- Vite
- ONNX Runtime Web
- Protobuf parsing for ONNX graph inspection

## Notes

- The sample input image is `public/sample.jpeg`.
- Feature map previews are tinted with the app accent; the original sample image is displayed unfiltered.
- WebGPU is used when available; CPU/WASM fallback behavior depends on browser and ONNX Runtime Web support.
