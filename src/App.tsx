import { useEffect, useMemo, useRef, useState } from 'react'
import * as ort from 'onnxruntime-web'
import { Reader } from 'protobufjs/minimal'
import './App.css'

type GraphNode = {
  id: string
  name: string
  opType: string
  inputs: string[]
  outputs: string[]
}

type ModelGraph = {
  modelName: string
  inputs: string[]
  nodes: GraphNode[]
  outputs: string[]
  initializers: string[]
  valueShapes: Record<string, string>
}

type LoadState = 'idle' | 'loading' | 'ready' | 'error'
type RunState = 'idle' | 'detecting' | 'running' | 'complete' | 'error'
type InspectionState = 'idle' | 'running' | 'complete' | 'error'
type HardwareState = 'idle' | 'detecting' | 'ready' | 'error'

type RuntimeDevice = {
  id: string
  label: string
  provider: 'wasm' | 'webgpu'
}

type TimingStatus = 'reported' | 'fused'
type OperatorFamily =
  | 'Conv'
  | 'Data movement'
  | 'Elementwise'
  | 'MatMul'
  | 'Other'
  | 'Pooling'
  | 'Runtime'
  | 'Shape'

type RankedGroupTime = {
  label: string
  times: Record<string, number>
  stds: Record<string, number>
  maxMs: number
  selectable?: boolean
  reported?: Record<string, boolean>
  status?: Record<string, TimingStatus>
  note?: Record<string, string>
}

type DeviceRun = {
  device: RuntimeDevice
  totalMs?: number
  totalStdMs?: number
  error?: string
  note?: string
  profileEvents?: WebGpuProfileEvent[]
}

type FusionExecutionItem = {
  debugTimes?: string
  groupLabel?: string
  id: string
  label: string
  nodeIds: string[]
  paths: string[]
  reason: string
  status: 'fused' | 'opportunity' | 'separate'
}

type OptimizerComparison = {
  baselineTotalMs: number
  deviceLabel: string
  error?: string
  stagedCount: number
  variantTotalMs?: number
}

type BenchmarkProgress = {
  current: number
  label: string
  total: number
}

type OptimizerStep = {
  id: string
  label: string
  status:
    | 'queued'
    | 'editing'
    | 'applied'
    | 'skipped'
    | 'running'
    | 'complete'
    | 'error'
}

type WebGpuProfileEvent = {
  kernelType: string
  kernelName: string
  programName: string
  startTime: number
  endTime: number
  sampleIndex: number
}

const MEASURED_RUNS = 500
const GLOBAL_OPS = {
  activations: ['relu', 'leakyrelu', 'gelu', 'sigmoid', 'tanh', 'silu'],
  compute: ['conv', 'gemm', 'matmul'],
  merge: ['add'],
  normalization: ['batchnormalization'],
  pooling: ['maxpool', 'averagepool', 'globalaveragepool'],
  structural: ['flatten', 'reshape', 'transpose'],
}

function readMessage<T>(
  reader: Reader,
  parse: (reader: Reader, end: number) => T,
) {
  const end = reader.uint32() + reader.pos
  const value = parse(reader, end)
  reader.pos = end

  return value
}

function parseShapeDimension(reader: Reader, end: number) {
  let dimension = '?'

  while (reader.pos < end) {
    const tag = reader.uint32()
    const field = tag >>> 3

    if (field === 1) {
      dimension = reader.int64().toString()
    } else if (field === 2) {
      dimension = reader.string()
    } else {
      reader.skipType(tag & 7)
    }
  }

  return dimension
}

function parseTensorShape(reader: Reader, end: number) {
  const dimensions: string[] = []

  while (reader.pos < end) {
    const tag = reader.uint32()

    if ((tag >>> 3) === 1) {
      dimensions.push(readMessage(reader, parseShapeDimension))
    } else {
      reader.skipType(tag & 7)
    }
  }

  return dimensions.length ? `[${dimensions.join(', ')}]` : 'unknown'
}

function parseTypeShape(reader: Reader, end: number) {
  let shape = 'unknown'

  while (reader.pos < end) {
    const tag = reader.uint32()

    if ((tag >>> 3) === 1) {
      const tensorEnd = reader.uint32() + reader.pos
      while (reader.pos < tensorEnd) {
        const tensorTag = reader.uint32()
        if ((tensorTag >>> 3) === 2) {
          shape = readMessage(reader, parseTensorShape)
        } else {
          reader.skipType(tensorTag & 7)
        }
      }
    } else {
      reader.skipType(tag & 7)
    }
  }

  return shape
}

function parseValueInfo(reader: Reader, end: number) {
  let name = ''
  let shape = 'unknown'

  while (reader.pos < end) {
    const tag = reader.uint32()
    const field = tag >>> 3

    if (field === 1) {
      name = reader.string()
    } else if (field === 2) {
      shape = readMessage(reader, parseTypeShape)
    } else {
      reader.skipType(tag & 7)
    }
  }

  return { name, shape }
}

function parseNode(reader: Reader, end: number, index: number): GraphNode {
  const inputs: string[] = []
  const outputs: string[] = []
  let name = ''
  let opType = 'Node'

  while (reader.pos < end) {
    const tag = reader.uint32()
    const field = tag >>> 3

    if (field === 1) inputs.push(reader.string())
    else if (field === 2) outputs.push(reader.string())
    else if (field === 3) name = reader.string()
    else if (field === 4) opType = reader.string()
    else reader.skipType(tag & 7)
  }

  return {
    id: `${opType}-${index}`,
    name: name || `${opType} ${index + 1}`,
    opType,
    inputs,
    outputs,
  }
}

function parseTensorInfo(reader: Reader, end: number) {
  let name = ''
  const dimensions: string[] = []

  while (reader.pos < end) {
    const tag = reader.uint32()
    const field = tag >>> 3

    if (field === 1) {
      dimensions.push(reader.int64().toString())
    } else if (field === 8) {
      name = reader.string()
    } else {
      reader.skipType(tag & 7)
    }
  }

  return {
    name,
    shape: dimensions.length ? `[${dimensions.join(', ')}]` : 'unknown',
  }
}

function parseGraph(reader: Reader, end: number, modelName: string): ModelGraph {
  const allInputs: string[] = []
  const initializers = new Set<string>()
  const nodes: GraphNode[] = []
  const outputs: string[] = []
  const valueShapes: Record<string, string> = {}

  while (reader.pos < end) {
    const tag = reader.uint32()
    const field = tag >>> 3

    if (field === 1) {
      nodes.push(
        readMessage(reader, (nodeReader, nodeEnd) =>
          parseNode(nodeReader, nodeEnd, nodes.length),
        ),
      )
    } else if (field === 5) {
      const tensor = readMessage(reader, parseTensorInfo)
      if (tensor.name) {
        initializers.add(tensor.name)
        valueShapes[tensor.name] = tensor.shape
      }
    } else if (field === 11) {
      const valueInfo = readMessage(reader, parseValueInfo)
      if (valueInfo.name) {
        allInputs.push(valueInfo.name)
        valueShapes[valueInfo.name] = valueInfo.shape
      }
    } else if (field === 12) {
      const valueInfo = readMessage(reader, parseValueInfo)
      if (valueInfo.name) {
        outputs.push(valueInfo.name)
        valueShapes[valueInfo.name] = valueInfo.shape
      }
    } else if (field === 13) {
      const valueInfo = readMessage(reader, parseValueInfo)
      if (valueInfo.name) valueShapes[valueInfo.name] = valueInfo.shape
    } else {
      reader.skipType(tag & 7)
    }
  }

  return {
    modelName,
    inputs: allInputs.filter((name) => !initializers.has(name)),
    nodes,
    outputs,
    initializers: [...initializers],
    valueShapes,
  }
}

function isNetLayer(node: GraphNode) {
  return node.name === '/net' || node.name.startsWith('/net/')
}

function isPreprocessLayer(node: GraphNode) {
  return node.opType === 'Sub' || node.opType === 'Div'
}

function netLayerPath(name: string) {
  if (name.startsWith('/net/')) return name.slice(5)
  if (name === '/net') return 'net'
  return name
}

function netLayerGroupName(name: string) {
  const path = netLayerPath(name)
  const [groupName] = path.split('/')

  return groupName || 'net'
}

type NodeGroup =
  | { kind: 'blocks'; nodes: GraphNode[] }
  | { kind: 'preprocess'; nodes: GraphNode[] }
  | { kind: 'layers'; label: string; nodes: GraphNode[] }

function groupGraphNodes(nodes: GraphNode[]): NodeGroup[] {
  const groups: NodeGroup[] = []

  for (const node of nodes) {
    const kind = isPreprocessLayer(node)
      ? 'preprocess'
      : isNetLayer(node)
        ? 'layers'
        : 'blocks'
    const label = kind === 'layers' ? netLayerGroupName(node.name) : undefined
    const last = groups.at(-1)

    if (last?.kind === 'blocks' && kind === 'blocks') {
      last.nodes.push(node)
    } else if (last?.kind === 'preprocess' && kind === 'preprocess') {
      last.nodes.push(node)
    } else if (
      last?.kind === 'layers' &&
      kind === 'layers' &&
      last.label === label
    ) {
      last.nodes.push(node)
    } else {
      groups.push(
        kind === 'layers'
          ? { kind, label: label ?? 'net', nodes: [node] }
          : kind === 'preprocess'
            ? { kind, nodes: [node] }
          : { kind, nodes: [node] },
      )
    }
  }

  return groups
}

function escapeXml(value: string) {
  return value.replace(/[<>&"']/g, (character) => {
    if (character === '<') return '&lt;'
    if (character === '>') return '&gt;'
    if (character === '&') return '&amp;'
    if (character === '"') return '&quot;'
    return '&apos;'
  })
}

function truncateLabel(value: string, maxLength = 28) {
  return value.length > maxLength ? `${value.slice(0, maxLength - 1)}...` : value
}

function graphGroupLabel(group: NodeGroup) {
  if (group.kind === 'layers') return group.label
  if (group.kind === 'preprocess') return 'Preprocess'

  return group.nodes.length === 1 ? group.nodes[0].opType : 'Ops'
}

function rankedGroupLabels(groups: NodeGroup[]) {
  const seen = new Map<string, number>()

  return groups.map((group) => {
    const label = graphGroupLabel(group)
    const nextCount = (seen.get(label) ?? 0) + 1
    seen.set(label, nextCount)

    return nextCount === 1 ? label : `${label} ${nextCount}`
  })
}

function roundMs(value: number) {
  return Math.round(value * 10) / 10
}

function mean(values: number[]) {
  return values.length
    ? values.reduce((total, value) => total + value, 0) / values.length
    : 0
}

function standardDeviation(values: number[]) {
  if (values.length < 2) return 0

  const average = mean(values)
  const variance =
    values.reduce((total, value) => total + (value - average) ** 2, 0) /
    values.length

  return Math.sqrt(variance)
}

function normalizeProfileName(value: string) {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, '')
}

function profileSearchTerms(value: string) {
  const pieces = value
    .split(/[/_.:\s-]+/g)
    .map(normalizeProfileName)
    .filter((piece) => piece.length > 2)

  return [normalizeProfileName(value), ...pieces].filter(Boolean)
}

function opProfileAliases(opType: string) {
  const key = normalizeProfileName(opType)
  const aliases: Record<string, string[]> = {
    add: ['add', 'binaryop', 'binaryelementwise'],
    div: ['div', 'binaryop', 'binaryelementwise'],
    flatten: ['flatten', 'reshape'],
    gemm: ['gemm', 'matmul', 'matmuladd', 'matmulbias', 'matmulnbits'],
    globalaveragepool: ['globalaveragepool', 'averagepool', 'reduce', 'pool'],
    maxpool: ['maxpool', 'pool'],
    relu: ['relu', 'activation', 'unaryop', 'unaryelementwise', 'clip'],
    sub: ['sub', 'binaryop', 'binaryelementwise'],
  }

  return aliases[key] ?? [key]
}

function appendUniqueGroup(
  map: Map<string, number[]>,
  key: string,
  groupIndex: number,
) {
  const values = map.get(key) ?? []

  if (!values.includes(groupIndex)) {
    map.set(key, [...values, groupIndex])
  }
}

function buildActualProfileRows(
  graph: ModelGraph,
  deviceId: string,
  profileEvents: WebGpuProfileEvent[],
  sampleCount: number,
) {
  const groups = groupGraphNodes(graph.nodes)
  const labels = rankedGroupLabels(groups)
  const rows = labels.map((label): RankedGroupTime => ({
    label,
    times: {},
    stds: {},
    maxMs: 0,
    reported: {},
    status: {} as Record<string, TimingStatus>,
    note: {},
  }))
  const initializerNames = new Set(graph.initializers)
  const exactTerms = new Map<string, number[]>()
  const tokenTerms = new Map<string, number[]>()
  const opToGroups = new Map<string, number[]>()

  groups.forEach((group, groupIndex) => {
    for (const node of group.nodes) {
      const exactNodeTerms = [
        node.name,
        ...node.outputs,
        ...node.inputs.filter((input) => !initializerNames.has(input)),
      ]
        .flatMap(profileSearchTerms)
        .filter((term) => term.length > 3)

      for (const term of exactNodeTerms) {
        appendUniqueGroup(exactTerms, term, groupIndex)
      }

      for (const term of profileSearchTerms(netLayerPath(node.name))) {
        appendUniqueGroup(tokenTerms, term, groupIndex)
      }

      for (const opKey of opProfileAliases(node.opType)) {
        appendUniqueGroup(opToGroups, opKey, groupIndex)
      }
    }
  })

  const sampleGroupDurations = Array.from({ length: sampleCount }, () =>
    new Map<number, number>(),
  )

  for (const event of profileEvents) {
    const durationMs = (event.endTime - event.startTime) / 1_000_000
    const eventNames = [
      normalizeProfileName(event.kernelName),
      normalizeProfileName(event.programName),
    ]
    const eventText = eventNames.join(' ')
    let groupIndex: number | undefined

    for (const [term, candidateIndexes] of exactTerms) {
      if (
        term &&
        candidateIndexes.length === 1 &&
        eventNames.some((eventName) => eventName.includes(term))
      ) {
        groupIndex = candidateIndexes[0]
        break
      }
    }

    if (groupIndex === undefined) {
      const tokenMatches = new Set<number>()

      for (const [term, candidateIndexes] of tokenTerms) {
        if (!term || !eventText.includes(term)) continue
        for (const candidateIndex of candidateIndexes) {
          tokenMatches.add(candidateIndex)
        }
      }

      if (tokenMatches.size === 1) {
        groupIndex = [...tokenMatches][0]
      }
    }

    if (groupIndex === undefined) {
      const kernelType = normalizeProfileName(event.kernelType)
      const kernelNames = [
        kernelType,
        ...eventNames,
        ...profileSearchTerms(event.kernelName),
        ...profileSearchTerms(event.programName),
      ]

      for (const kernelName of kernelNames) {
        const candidates = opToGroups.get(kernelName)
        if (candidates?.length === 1) {
          groupIndex = candidates[0]
          break
        }
      }
    }

    if (groupIndex === undefined) continue

    const sampleDurations = sampleGroupDurations[event.sampleIndex]
    if (!sampleDurations) continue

    sampleDurations.set(
      groupIndex,
      (sampleDurations.get(groupIndex) ?? 0) + durationMs,
    )
  }

  rows.forEach((row, groupIndex) => {
    const samples = sampleGroupDurations.map(
      (durations) => durations.get(groupIndex) ?? 0,
    )
    const hasReportedSample = samples.some((sample) => sample > 0)

    if (!hasReportedSample) return

    row.times[deviceId] = roundMs(mean(samples))
    row.stds[deviceId] = standardDeviation(samples)
    row.maxMs = Math.max(row.maxMs, row.times[deviceId])
    row.reported = { ...row.reported, [deviceId]: true }
    row.status = { ...row.status, [deviceId]: 'reported' as TimingStatus }
  })

  return rows.map((row) => {
    if (row.reported?.[deviceId]) return row

    return {
      ...row,
      reported: { ...row.reported, [deviceId]: false },
      status: { ...row.status, [deviceId]: 'fused' as TimingStatus },
    }
  })
}

function appendRuntimeResidualRow(
  rows: RankedGroupTime[],
  deviceId: string,
  totalMs: number,
  totalStdMs: number,
) {
  const mappedMs = rows.reduce(
    (total, row) => total + (row.times[deviceId] ?? 0),
    0,
  )
  const residualMs = roundMs(totalMs - mappedMs)

  if (residualMs <= 0.1) return rows

  return [
    ...rows,
    {
      label: 'Runtime overhead',
      times: { [deviceId]: residualMs },
      stds: { [deviceId]: totalStdMs },
      maxMs: residualMs,
      selectable: false,
      reported: { [deviceId]: true },
      status: { [deviceId]: 'reported' as TimingStatus },
      note: { [deviceId]: 'unmapped profiler time' },
    },
  ]
}

function groupByLabel(graph: ModelGraph, label: string) {
  const groups = groupGraphNodes(graph.nodes)
  const labels = rankedGroupLabels(groups)
  const index = labels.indexOf(label)

  return index === -1 ? null : groups[index]
}

function groupTensorInfo(graph: ModelGraph, group: NodeGroup | null) {
  const initializerNames = new Set(graph.initializers)
  const firstNodeInputs = group?.nodes[0]?.inputs ?? []
  const lastNodeOutputs = group?.nodes.at(-1)?.outputs ?? []
  const input =
    group
      ? firstNodeInputs.find((name) => !initializerNames.has(name)) ??
        firstNodeInputs[0]
      : graph.inputs[0]
  const output = group ? lastNodeOutputs[0] : graph.outputs[0]
  const inputs = input ? [input] : []
  const outputs = output ? [output] : []

  return {
    inputs: inputs.map((name) => ({
      name,
      shape: graph.valueShapes[name] ?? 'unknown',
    })),
    outputs: outputs.map((name) => ({
      name,
      shape: graph.valueShapes[name] ?? 'unknown',
    })),
  }
}

function parseShapeValues(shape: string | undefined) {
  if (!shape || shape === 'unknown') return []

  const values = shape
    .replace(/^\[/, '')
    .replace(/\]$/, '')
    .split(',')
    .map((value) => value.trim())
    .map((value) => Number(value))

  return values.every((value) => Number.isFinite(value) && value > 0)
    ? values
    : []
}

function shapeElementCount(shape: string | undefined) {
  const values = parseShapeValues(shape)

  return values.length ? values.reduce((total, value) => total * value, 1) : 0
}

function formatInteger(value: number) {
  return Number.isFinite(value) ? Math.round(value).toLocaleString() : 'unknown'
}

function formatFlops(value: number) {
  if (!value) return 'unknown'

  if (value >= 1_000_000_000) {
    return `${(value / 1_000_000_000).toFixed(1)} GFLOPs`
  }

  if (value >= 1_000_000) {
    return `${(value / 1_000_000).toFixed(1)} MFLOPs`
  }

  if (value >= 1_000) {
    return `${(value / 1_000).toFixed(1)}k FLOPs`
  }

  return `${Math.round(value).toLocaleString()} FLOPs`
}

function formatBytes(value: number) {
  if (!value) return 'unknown'

  if (value >= 1024 * 1024) {
    return `${(value / 1024 / 1024).toFixed(2)} MiB`
  }

  if (value >= 1024) {
    return `${Math.round(value / 1024).toLocaleString()} KiB`
  }

  return `${Math.round(value).toLocaleString()} B`
}

function groupStats(graph: ModelGraph, group: NodeGroup | null) {
  const initializerNames = new Set(graph.initializers)
  const countedParameters = new Set<string>()
  const countedConstants = new Set<string>()
  const nodes = group?.nodes ?? graph.nodes
  let graphConstants = 0
  let parameters = 0
  let flops = 0

  for (const node of nodes) {
    const outputShape = graph.valueShapes[node.outputs[0]]
    const outputElements = shapeElementCount(outputShape)

    for (const input of node.inputs) {
      if (!initializerNames.has(input)) continue

      if (isPreprocessLayer(node) && !countedConstants.has(input)) {
        graphConstants += shapeElementCount(graph.valueShapes[input])
        countedConstants.add(input)
      } else if (!isPreprocessLayer(node) && !countedParameters.has(input)) {
        parameters += shapeElementCount(graph.valueShapes[input])
        countedParameters.add(input)
      }
    }

    if (node.opType === 'Conv') {
      const weightName = node.inputs.find((input) => initializerNames.has(input))
      const weightShape = parseShapeValues(graph.valueShapes[weightName ?? ''])
      const [, inputChannelsPerGroup = 0, kernelH = 0, kernelW = 0] =
        weightShape

      if (outputElements && inputChannelsPerGroup && kernelH && kernelW) {
        flops += outputElements * inputChannelsPerGroup * kernelH * kernelW * 2
      }
    } else if (node.opType === 'Gemm' || node.opType === 'MatMul') {
      const weightName = node.inputs.find((input) => initializerNames.has(input))
      const weightShape = parseShapeValues(graph.valueShapes[weightName ?? ''])
      const [dim0 = 0, dim1 = 0] = weightShape

      if (dim0 && dim1) {
        flops += dim0 * dim1 * 2
      }
    } else if (
      ['Add', 'Sub', 'Div', 'Mul', 'Relu'].includes(node.opType) &&
      outputElements
    ) {
      flops += outputElements
    }
  }

  const tensorInfo = groupTensorInfo(graph, group)
  const inputBytes =
    shapeElementCount(tensorInfo.inputs[0]?.shape) * 4
  const outputBytes =
    shapeElementCount(tensorInfo.outputs[0]?.shape) * 4

  return {
    graphConstants,
    parameters,
    flops,
    inputBytes,
    outputBytes,
  }
}

function operatorFamily(opType: string): OperatorFamily {
  if (opType === 'Conv') return 'Conv'
  if (opType === 'Gemm' || opType === 'MatMul') return 'MatMul'
  if (opType.includes('Pool')) return 'Pooling'
  if (['Concat', 'Transpose'].includes(opType)) return 'Data movement'
  if (opType === 'Flatten' || opType === 'Reshape') return 'Shape'
  if (['Add', 'Sub', 'Div', 'Mul', 'Relu', 'Sigmoid', 'Clip'].includes(opType)) {
    return 'Elementwise'
  }

  return 'Other'
}

function groupFamily(group: NodeGroup | null): OperatorFamily {
  if (!group) return 'Runtime'

  const families = group.nodes.map((node) => operatorFamily(node.opType))
  const priority: OperatorFamily[] = [
    'Conv',
    'MatMul',
    'Pooling',
    'Data movement',
    'Elementwise',
    'Shape',
  ]

  return priority.find((family) => families.includes(family)) ?? 'Other'
}

function smallOpFamily(family: string) {
  return family === 'Elementwise' || family === 'Shape'
}

function normalizedOpType(opType: string) {
  return opType.toLowerCase()
}

function isGlobalOp(opType: string, category: keyof typeof GLOBAL_OPS) {
  return GLOBAL_OPS[category].includes(normalizedOpType(opType))
}

function graphNodePath(node: GraphNode) {
  return netLayerPath(node.name) || node.name || node.opType
}

function isFusablePair(left: GraphNode, right: GraphNode) {
  if (isGlobalOp(left.opType, 'compute') && isGlobalOp(right.opType, 'normalization')) {
    return 'Compute followed by BatchNormalization can often be folded.'
  }

  if (isGlobalOp(left.opType, 'compute') && isGlobalOp(right.opType, 'activations')) {
    return 'Compute followed by activation is a common runtime fusion pattern.'
  }

  if (isGlobalOp(left.opType, 'merge') && isGlobalOp(right.opType, 'activations')) {
    return 'Add followed by activation is an elementwise fusion pattern.'
  }

  return ''
}

function isFusableTriple(first: GraphNode, second: GraphNode, third: GraphNode) {
  if (
    isGlobalOp(first.opType, 'compute') &&
    isGlobalOp(second.opType, 'merge') &&
    isGlobalOp(third.opType, 'activations')
  ) {
    return 'Compute followed by Add and activation is a common residual fusion pattern.'
  }

  return ''
}

function strictProfileTerms(node: GraphNode) {
  return [
    node.name,
    graphNodePath(node),
    ...node.outputs,
  ]
    .map(normalizeProfileName)
    .filter((term) => term.length > 6)
}

function eventProfileText(event: WebGpuProfileEvent) {
  return [
    event.kernelName,
    event.programName,
    event.kernelType,
  ]
    .map(normalizeProfileName)
    .join(' ')
}

function eventMatchesNode(event: WebGpuProfileEvent, node: GraphNode) {
  const terms = strictProfileTerms(node)

  if (!terms.length || event.sampleIndex < 0) return false

  const eventText = eventProfileText(event)

  return terms.some((term) => eventText.includes(term))
}

function nodeProfileEvents(
  node: GraphNode,
  profileEvents: WebGpuProfileEvent[],
  scopeNodes: GraphNode[] = [],
) {
  const scopedNodes = scopeNodes.filter((scopeNode) => scopeNode.id !== node.id)

  return profileEvents.filter((event) => {
    if (!eventMatchesNode(event, node)) return false

    return !scopedNodes.some((scopeNode) => eventMatchesNode(event, scopeNode))
  })
}

function nodeProfileTimeMs(
  node: GraphNode,
  profileEvents: WebGpuProfileEvent[],
  scopeNodes: GraphNode[] = [],
) {
  const events = nodeProfileEvents(node, profileEvents, scopeNodes)

  if (!events.length) return 0

  const sampleDurations = events.reduce((samples, event) => {
    samples.set(
      event.sampleIndex,
      (samples.get(event.sampleIndex) ?? 0) +
        (event.endTime - event.startTime) / 1_000_000,
    )

    return samples
  }, new Map<number, number>())

  return mean([...sampleDurations.values()])
}

function formatDebugTime(
  node: GraphNode,
  profileEvents: WebGpuProfileEvent[],
  scopeNodes: GraphNode[],
) {
  const events = nodeProfileEvents(node, profileEvents, scopeNodes)

  if (!events.length) return `${node.opType} not reported`

  return `${node.opType} ${nodeProfileTimeMs(node, profileEvents, scopeNodes).toFixed(2)} ms`
}

function nodeHasRuntimeKernel(
  node: GraphNode,
  profileEvents: WebGpuProfileEvent[],
  scopeNodes: GraphNode[],
) {
  const events = nodeProfileEvents(node, profileEvents, scopeNodes)

  return events.length > 0
}

function buildFusionExecutionItems(
  nodes: GraphNode[],
  profileEvents: WebGpuProfileEvent[],
  groupLabel?: string,
) {
  const items: FusionExecutionItem[] = []
  let index = 0

  while (index < nodes.length) {
    const node = nodes[index]
    const next = nodes[index + 1]
    const third = nodes[index + 2]
    const tripleReason = next && third ? isFusableTriple(node, next, third) : ''
    const fusionReason = next ? isFusablePair(node, next) : ''

    if (next && third && tripleReason) {
      const addHasKernel = nodeHasRuntimeKernel(next, profileEvents, nodes)
      const activationHasKernel = nodeHasRuntimeKernel(third, profileEvents, nodes)
      const status = addHasKernel || activationHasKernel ? 'opportunity' : 'fused'

      items.push({
        debugTimes:
          status === 'opportunity'
            ? [
                formatDebugTime(node, profileEvents, nodes),
                formatDebugTime(next, profileEvents, nodes),
                formatDebugTime(third, profileEvents, nodes),
              ].join(' / ')
            : undefined,
        id: `${node.id}-${next.id}-${third.id}`,
        groupLabel,
        label: `${node.opType} → ${next.opType} → ${third.opType}`,
        nodeIds: [node.id, next.id, third.id],
        paths: [graphNodePath(node), graphNodePath(next), graphNodePath(third)],
        reason:
          status === 'opportunity'
            ? tripleReason
            : 'Add/activation tail not emitted by profiler.',
        status,
      })
      index += 3
      continue
    }

    if (next && fusionReason) {
      const rightHasKernel = nodeHasRuntimeKernel(next, profileEvents, nodes)
      const status = rightHasKernel ? 'opportunity' : 'fused'

      items.push({
        debugTimes:
          status === 'opportunity'
            ? `${formatDebugTime(node, profileEvents, nodes)} / ${formatDebugTime(next, profileEvents, nodes)}`
            : undefined,
        id: `${node.id}-${next.id}`,
        groupLabel,
        label: `${node.opType} → ${next.opType}`,
        nodeIds: [node.id, next.id],
        paths: [graphNodePath(node), graphNodePath(next)],
        reason:
          status === 'opportunity'
            ? fusionReason
            : 'Follower op not emitted by profiler.',
        status,
      })
      index += 2
      continue
    }

    items.push({
      id: node.id,
      groupLabel,
      label: node.opType,
      nodeIds: [node.id],
      paths: [graphNodePath(node)],
      reason: isGlobalOp(node.opType, 'pooling')
        ? 'Pooling generally needs a separate kernel.'
        : isGlobalOp(node.opType, 'compute')
          ? 'Compute operation emitted as its own runtime kernel.'
          : 'No conservative fusion pattern applies.',
      status: nodeHasRuntimeKernel(node, profileEvents, nodes) ? 'separate' : 'fused',
    })
    index += 1
  }

  return items
}

function buildGraphFusionExecutionItems(
  graph: ModelGraph,
  profileEvents: WebGpuProfileEvent[],
) {
  const groups = groupGraphNodes(graph.nodes)
  const labels = rankedGroupLabels(groups)

  return groups.flatMap((group, index) =>
    buildFusionExecutionItems(group.nodes, profileEvents, labels[index]),
  )
}

function patchGraphForFusedConvRelu(graphBytes: Uint8Array, item: FusionExecutionItem) {
  const convIndex = parseNodeIndex(item.nodeIds[0] ?? '')
  const reluIndex = parseNodeIndex(item.nodeIds[1] ?? '')
  const graphFields = readRawProtoFields(graphBytes)
  const nodeBytes = graphFields
    .filter((field) => field.field === 1 && field.wireType === 2 && field.data)
    .map((field) => field.data!)
  const convNode = nodeBytes[convIndex]
  const reluNode = nodeBytes[reluIndex]

  if (!convNode || !reluNode) {
    return { applied: false, bytes: graphBytes, message: 'Target nodes missing.' }
  }

  const conv = parseNodeBytes(convNode)
  const relu = parseNodeBytes(reluNode)

  if (conv.opType !== 'Conv' || relu.opType !== 'Relu') {
    return { applied: false, bytes: graphBytes, message: 'Pattern is not Conv → Relu.' }
  }

  if (relu.inputs[0] !== conv.outputs[0]) {
    return { applied: false, bytes: graphBytes, message: 'Relu does not consume Conv output.' }
  }

  const convOutputConsumers = nodeBytes
    .map(parseNodeBytes)
    .filter((node, index) => index !== reluIndex && node.inputs.includes(conv.outputs[0]))

  if (convOutputConsumers.length) {
    return {
      applied: false,
      bytes: graphBytes,
      message: 'Conv output has additional consumers.',
    }
  }

  let nodeIndex = 0
  const parts: Uint8Array[] = []

  for (const field of graphFields) {
    if (field.field !== 1 || field.wireType !== 2 || !field.data) {
      parts.push(field.raw)
      continue
    }

    if (nodeIndex === convIndex) {
      parts.push(
        encodeMessageField(
          1,
          rewriteConvNodeAsFusedConv(convNode, relu.outputs, 'Relu'),
        ),
      )
    } else if (nodeIndex !== reluIndex) {
      parts.push(field.raw)
    }

    nodeIndex += 1
  }

  return {
    applied: true,
    bytes: concatBytes(parts),
    message: 'Conv and Relu replaced with com.microsoft.FusedConv.',
  }
}

function patchModelGraph(bytes: Uint8Array, item: FusionExecutionItem) {
  const modelFields = readRawProtoFields(bytes)
  const parts: Uint8Array[] = []
  let applied = false
  let message = 'No supported graph rewrite for this pattern.'
  let hasMicrosoftOpset = false

  for (const field of modelFields) {
    if (field.field === 8 && field.wireType === 2 && field.data) {
      const opsetFields = readRawProtoFields(field.data)
      hasMicrosoftOpset ||= opsetFields.some(
        (opsetField) =>
          opsetField.field === 1 &&
          opsetField.data &&
          readStringFromBytes(opsetField.data) === 'com.microsoft',
      )
    }
  }

  for (const field of modelFields) {
    if (field.field === 7 && field.wireType === 2 && field.data) {
      const edit = patchGraphForFusedConvRelu(field.data, item)
      applied = edit.applied
      message = edit.message
      parts.push(encodeMessageField(7, edit.bytes))
    } else {
      parts.push(field.raw)
    }
  }

  if (applied && !hasMicrosoftOpset) {
    parts.push(encodeMicrosoftOpsetImport())
  }

  return { applied, bytes: concatBytes(parts), message }
}

function isGraphEditableFusionItem(item: FusionExecutionItem) {
  return item.label === 'Conv → Relu' && item.nodeIds.length === 2
}

function applyQueuedGraphEdit(bytes: Uint8Array, item: FusionExecutionItem) {
  return patchModelGraph(bytes, item)
}

function isDataMovementNode(node: GraphNode) {
  return ['Concat', 'Flatten', 'Reshape', 'Squeeze', 'Transpose', 'Unsqueeze']
    .includes(node.opType)
}

function familyDisplayName(family: string) {
  if (family === 'Elementwise') return 'Elementwise ops'
  if (family === 'MatMul') return 'Matrix multiply'
  if (family === 'Shape') return 'Shape ops'

  return family
}

function familyContext(family: string) {
  if (family === 'Elementwise') return 'Add / Sub / Div / ReLU'
  if (family === 'Data movement') return 'Transpose / Concat'
  if (family === 'Shape') return 'Flatten / Reshape'
  if (family === 'Runtime') return 'ORT / WebGPU'

  return ''
}

function buildAnalysisRows(
  graph: ModelGraph,
  rows: RankedGroupTime[],
  deviceRun: DeviceRun | undefined,
) {
  const deviceId = deviceRun?.device.id
  if (!deviceId) return []

  return rows
    .map((row) => {
      const group = groupByLabel(graph, row.label)
      const timeMs = row.times[deviceId]
      const reported = row.reported?.[deviceId] !== false && timeMs !== undefined
      const stats =
        group || row.label !== 'Runtime overhead'
          ? groupStats(graph, group)
          : {
              graphConstants: 0,
              parameters: 0,
              flops: 0,
              inputBytes: 0,
              outputBytes: 0,
            }

      return {
        family: groupFamily(group),
        group,
        label: row.label,
        reported,
        stats,
        timeMs: timeMs ?? 0,
      }
    })
    .filter((row) => row.reported)
}

function formatPercent(value: number) {
  return `${value.toFixed(1)}%`
}

function formatThroughput(flops: number, timeMs: number) {
  if (!flops || !timeMs) return 'unknown'

  const gflops = flops / (timeMs / 1000) / 1_000_000_000

  if (gflops >= 1000) return `${(gflops / 1000).toFixed(1)} TFLOP/s`
  return `${gflops.toFixed(1)} GFLOP/s`
}

function diagnosisSignalClass(
  sharePercent: number,
  hotThreshold: number,
  warmThreshold: number,
) {
  if (sharePercent >= hotThreshold) return 'signal-hot'
  if (sharePercent >= warmThreshold) return 'signal-warm'

  return ''
}

function impactLabel(sharePercent: number) {
  if (sharePercent >= 15) return 'HIGH IMPACT'
  if (sharePercent >= 8) return 'MEDIUM IMPACT'

  return 'LOW IMPACT'
}

function median(values: number[]) {
  const sorted = [...values].sort((first, second) => first - second)
  const middle = Math.floor(sorted.length / 2)

  if (!sorted.length) return 0
  if (sorted.length % 2) return sorted[middle]

  return (sorted[middle - 1] + sorted[middle]) / 2
}

function nodeMainLayerName(node: GraphNode) {
  if (isNetLayer(node)) return netLayerGroupName(node.name)
  if (isPreprocessLayer(node)) return 'Preprocess'

  return node.name
}

function concatBytes(parts: Uint8Array[]) {
  const size = parts.reduce((total, part) => total + part.length, 0)
  const output = new Uint8Array(size)
  let offset = 0

  for (const part of parts) {
    output.set(part, offset)
    offset += part.length
  }

  return output
}

function encodeVarint(value: number) {
  const bytes: number[] = []
  let remaining = value

  while (remaining > 127) {
    bytes.push((remaining & 127) | 128)
    remaining = Math.floor(remaining / 128)
  }

  bytes.push(remaining)

  return Uint8Array.from(bytes)
}

function encodeMessageField(field: number, message: Uint8Array) {
  return concatBytes([
    encodeVarint((field << 3) | 2),
    encodeVarint(message.length),
    message,
  ])
}

function encodeStringField(field: number, value: string) {
  const encoded = new TextEncoder().encode(value)

  return concatBytes([
    encodeVarint((field << 3) | 2),
    encodeVarint(encoded.length),
    encoded,
  ])
}

function encodeVarintField(field: number, value: number) {
  return concatBytes([encodeVarint((field << 3) | 0), encodeVarint(value)])
}

function readStringFromBytes(bytes: Uint8Array) {
  return new TextDecoder().decode(bytes)
}

type RawProtoField = {
  data?: Uint8Array
  field: number
  raw: Uint8Array
  wireType: number
}

function readRawProtoFields(bytes: Uint8Array) {
  const reader = Reader.create(bytes)
  const fields: RawProtoField[] = []

  while (reader.pos < reader.len) {
    const start = reader.pos
    const tag = reader.uint32()
    const field = tag >>> 3
    const wireType = tag & 7
    let data: Uint8Array | undefined

    if (wireType === 2) {
      const length = reader.uint32()
      const dataStart = reader.pos
      const dataEnd = dataStart + length
      data = reader.buf.subarray(dataStart, dataEnd)
      reader.pos = dataEnd
    } else {
      reader.skipType(wireType)
    }

    fields.push({
      data,
      field,
      raw: reader.buf.subarray(start, reader.pos),
      wireType,
    })
  }

  return fields
}

function parseNodeIndex(id: string) {
  const match = id.match(/-(\d+)$/)

  return match ? Number(match[1]) : -1
}

function parseNodeBytes(bytes: Uint8Array) {
  const fields = readRawProtoFields(bytes)
  const inputs: string[] = []
  const outputs: string[] = []
  let name = ''
  let opType = ''

  for (const field of fields) {
    if (field.wireType !== 2 || !field.data) continue
    if (field.field === 1) inputs.push(readStringFromBytes(field.data))
    else if (field.field === 2) outputs.push(readStringFromBytes(field.data))
    else if (field.field === 3) name = readStringFromBytes(field.data)
    else if (field.field === 4) opType = readStringFromBytes(field.data)
  }

  return { fields, inputs, name, opType, outputs }
}

function encodeActivationAttribute(activation: string) {
  return encodeMessageField(
    5,
    concatBytes([
      encodeStringField(1, 'activation'),
      encodeStringField(4, activation),
      encodeVarintField(20, 3),
    ]),
  )
}

function rewriteConvNodeAsFusedConv(
  convBytes: Uint8Array,
  outputs: string[],
  activation: string,
) {
  const parsed = parseNodeBytes(convBytes)
  const parts: Uint8Array[] = []
  let wroteOpType = false
  let wroteDomain = false

  for (const field of parsed.fields) {
    if (field.field === 2) continue

    if (field.field === 4) {
      parts.push(encodeStringField(4, 'FusedConv'))
      wroteOpType = true
    } else if (field.field === 7) {
      parts.push(encodeStringField(7, 'com.microsoft'))
      wroteDomain = true
    } else {
      parts.push(field.raw)
    }
  }

  if (!wroteOpType) parts.push(encodeStringField(4, 'FusedConv'))
  if (!wroteDomain) parts.push(encodeStringField(7, 'com.microsoft'))

  for (const output of outputs) {
    parts.push(encodeStringField(2, output))
  }
  parts.push(encodeActivationAttribute(activation))

  return concatBytes(parts)
}

function encodeMicrosoftOpsetImport() {
  return encodeMessageField(
    8,
    concatBytes([encodeStringField(1, 'com.microsoft'), encodeVarintField(2, 1)]),
  )
}

function addOutputToOnnxModel(bytes: Uint8Array, tensorName: string) {
  const reader = Reader.create(bytes)
  const parts: Uint8Array[] = []
  let patchedGraph = false

  while (reader.pos < reader.len) {
    const fieldStart = reader.pos
    const tag = reader.uint32()
    const field = tag >>> 3
    const wireType = tag & 7

    if (field === 7 && wireType === 2) {
      const length = reader.uint32()
      const graphStart = reader.pos
      const graphEnd = graphStart + length
      const graphBytes = reader.buf.subarray(graphStart, graphEnd)
      const outputValueInfo = encodeStringField(1, tensorName)
      const outputField = encodeMessageField(12, outputValueInfo)

      parts.push(encodeMessageField(7, concatBytes([graphBytes, outputField])))
      reader.pos = graphEnd
      patchedGraph = true
    } else {
      reader.skipType(wireType)
      parts.push(reader.buf.subarray(fieldStart, reader.pos))
    }
  }

  if (!patchedGraph) {
    throw new Error('No graph found in ONNX model.')
  }

  return concatBytes(parts)
}

function tensorOutputName(group: NodeGroup | null) {
  return group?.nodes.at(-1)?.outputs.find(Boolean) ?? ''
}

function numberFromTensorData(data: ort.Tensor['data'], index: number) {
  const value = (data as ArrayLike<number | bigint>)[index]

  return typeof value === 'bigint' ? Number(value) : Number(value)
}

function tensorToFeatureMapUrl(tensor: ort.Tensor) {
  const dims = tensor.dims.map((dim) => Number(dim))
  const data = tensor.data
  let width = 1
  let height = 1
  let channels = 1
  let layout: 'chw' | 'hwc' | 'gray' = 'gray'
  let offsetFor = (_x: number, _y: number, _channel: number) => 0

  if (dims.length === 4) {
    const [, dim1, dim2, dim3] = dims
    const looksNhwc = dim1 === dim2 && dim3 !== dim2
    const looksImageNhwc = dim3 <= 4 && dim1 > 4

    if (looksNhwc || looksImageNhwc) {
      height = dim1
      width = dim2
      channels = dim3
      layout = 'hwc'
      offsetFor = (x, y, channel) => y * width * channels + x * channels + channel
    } else {
      channels = dim1
      height = dim2
      width = dim3
      layout = 'chw'
      offsetFor = (x, y, channel) => channel * height * width + y * width + x
    }
  } else if (dims.length === 3) {
    const [dim0, dim1, dim2] = dims
    const looksHwc = dim2 <= 4 && dim0 > 4

    if (looksHwc) {
      height = dim0
      width = dim1
      channels = dim2
      layout = 'hwc'
      offsetFor = (x, y, channel) => y * width * channels + x * channels + channel
    } else {
      channels = dim0
      height = dim1
      width = dim2
      layout = 'chw'
      offsetFor = (x, y, channel) => channel * height * width + y * width + x
    }
  } else if (dims.length === 2) {
    ;[height, width] = dims
    offsetFor = (x, y) => y * width + x
  } else if (dims.length === 1) {
    width = dims[0]
    height = 1
    offsetFor = (x) => x
  } else {
    throw new Error(`Cannot render tensor with shape [${dims.join(', ')}].`)
  }

  if (!width || !height || !Number.isFinite(width) || !Number.isFinite(height)) {
    throw new Error('Selected tensor has no renderable spatial shape.')
  }

  const values = new Float32Array(width * height)
  let min = Number.POSITIVE_INFINITY
  let max = Number.NEGATIVE_INFINITY

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let sum = 0

      for (let channel = 0; channel < channels; channel += 1) {
        const value = numberFromTensorData(data, offsetFor(x, y, channel))
        if (Number.isFinite(value)) sum += value
      }

      const index = y * width + x
      values[index] = sum
      min = Math.min(min, sum)
      max = Math.max(max, sum)
    }
  }

  const canvas = document.createElement('canvas')
  const context = canvas.getContext('2d')

  if (!context) {
    throw new Error('Could not render feature map.')
  }

  canvas.width = width
  canvas.height = height

  const pixels = context.createImageData(width, height)

  if ((layout === 'chw' || layout === 'hwc') && (channels === 1 || channels === 3 || channels === 4)) {
    const channelStats = Array.from({ length: Math.min(channels, 3) }, () => ({
      min: Number.POSITIVE_INFINITY,
      max: Number.NEGATIVE_INFINITY,
    }))

    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        for (let channel = 0; channel < channelStats.length; channel += 1) {
          const value = numberFromTensorData(data, offsetFor(x, y, channel))
          if (!Number.isFinite(value)) continue
          channelStats[channel].min = Math.min(channelStats[channel].min, value)
          channelStats[channel].max = Math.max(channelStats[channel].max, value)
        }
      }
    }

    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const pixelIndex = (y * width + x) * 4

        for (let channel = 0; channel < 3; channel += 1) {
          const sourceChannel = channels === 1 ? 0 : channel
          const stats = channelStats[sourceChannel]
          const value = numberFromTensorData(data, offsetFor(x, y, sourceChannel))
          const range = stats.max - stats.min || 1

          pixels.data[pixelIndex + channel] = Math.max(
            0,
            Math.min(255, Math.round(((value - stats.min) / range) * 255)),
          )
        }

        pixels.data[pixelIndex + 3] = 255
      }
    }

    context.putImageData(pixels, 0, 0)

    return canvas.toDataURL('image/png')
  }

  const range = max - min || 1

  for (let index = 0; index < values.length; index += 1) {
    const normalized = Math.max(
      0,
      Math.min(255, Math.round(((values[index] - min) / range) * 255)),
    )
    const pixelIndex = index * 4
    pixels.data[pixelIndex] = normalized
    pixels.data[pixelIndex + 1] = normalized
    pixels.data[pixelIndex + 2] = normalized
    pixels.data[pixelIndex + 3] = 255
  }

  context.putImageData(pixels, 0, 0)

  return canvas.toDataURL('image/png')
}

function buildGraphSvg(graph: ModelGraph) {
  const groups = groupGraphNodes(graph.nodes)
  const inputLabels = graph.inputs.length ? graph.inputs : ['input']
  const outputLabels = graph.outputs.length ? graph.outputs : ['output']
  const panel = '#ffffff'
  const bg = '#f8f8f5'
  const ink = '#111111'
  const muted = '#555555'
  const soft = '#d8d8d0'
  const groupGap = 46
  const padding = 44
  const endpointWidth = 190
  const blockWidth = 148
  const stackWidth = 280
  const preprocessWidth = 224
  const rowHeight = 28
  const cardHeight = 88
  const headerHeight = 34
  const maxRows = 18

  const measureGroup = (group: NodeGroup) => {
    if (group.kind === 'blocks') {
      return {
        width: Math.max(blockWidth, group.nodes.length * blockWidth + (group.nodes.length - 1) * 12),
        height: cardHeight,
      }
    }

    const visibleRows = Math.min(group.nodes.length, maxRows)
    const width = group.kind === 'preprocess' ? preprocessWidth : stackWidth
    const extraRow = group.nodes.length > maxRows ? rowHeight : 0

    return {
      width,
      height: headerHeight + 12 + visibleRows * rowHeight + extraRow + 18,
    }
  }

  const endpointHeight = (labels: string[]) => Math.max(54, labels.length * 48 + 22)
  const groupSizes = groups.map(measureGroup)
  const laneHeight = Math.max(
    endpointHeight(inputLabels),
    endpointHeight(outputLabels),
    ...groupSizes.map((size) => size.height),
  )
  const height = laneHeight + padding * 2
  const inputX = padding
  const laneStartX = inputX + endpointWidth + groupGap
  const outputX =
    laneStartX +
    groupSizes.reduce((total, size) => total + size.width + groupGap, 0)
  const width = outputX + endpointWidth + padding
  const centerY = height / 2

  const text = (content: string, x: number, y: number, extra = '') =>
    `<text x="${x}" y="${y}" ${extra}>${escapeXml(truncateLabel(content))}</text>`

  const rect = (
    x: number,
    y: number,
    width: number,
    height: number,
    fill = panel,
    strokeWidth = 2,
  ) =>
    `<rect x="${x}" y="${y}" width="${width}" height="${height}" rx="4" fill="${fill}" stroke="${ink}" stroke-width="${strokeWidth}"/>`

  const line = (x1: number, y1: number, x2: number, y2: number) =>
    `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${ink}" stroke-width="2" marker-end="url(#arrow)"/>`

  const endpoint = (labels: string[], x: number, title: string) => {
    const y = centerY - endpointHeight(labels) / 2
    const rows = labels
      .map((label, index) => {
        const rowY = y + 28 + index * 48
        return [
          rect(x, rowY, endpointWidth, 36),
          text(label, x + 12, rowY + 23, `font-size="12" font-weight="700" fill="${ink}"`),
        ].join('')
      })
      .join('')

    return [
      text(title, x, y + 12, `font-size="11" font-weight="800" fill="${muted}"`),
      rows,
    ].join('')
  }

  let currentX = laneStartX
  const groupSvg = groups
    .map((group, index) => {
      const size = groupSizes[index]
      const y = centerY - size.height / 2
      const label = graphGroupLabel(group)

      if (group.kind === 'blocks') {
        const cards = group.nodes
          .map((node, nodeIndex) => {
            const cardX = currentX + nodeIndex * (blockWidth + 12)
            return [
              rect(cardX, centerY - cardHeight / 2, blockWidth, cardHeight),
              text(node.opType, cardX + blockWidth / 2, centerY - 5, `font-size="16" font-weight="800" fill="${ink}" text-anchor="middle"`),
              text(node.name, cardX + blockWidth / 2, centerY + 16, `font-size="10" fill="${muted}" text-anchor="middle"`),
            ].join('')
          })
          .join('')

        currentX += size.width + groupGap
        return cards
      }

      const visibleNodes = group.nodes.slice(0, maxRows)
      const rows = visibleNodes
        .map((node, nodeIndex) => {
          const rowY = y + headerHeight + 10 + nodeIndex * rowHeight
          return [
            rect(currentX + 10, rowY, size.width - 20, 22, panel, 1),
            text(node.opType, currentX + 20, rowY + 15, `font-size="11" font-weight="800" fill="${ink}"`),
            text(
              group.kind === 'layers' ? netLayerPath(node.name) : node.name,
              currentX + size.width - 18,
              rowY + 15,
              `font-size="10" fill="${muted}" text-anchor="end"`,
            ),
          ].join('')
        })
        .join('')
      const more =
        group.nodes.length > maxRows
          ? text(
              `+${group.nodes.length - maxRows} more`,
              currentX + size.width / 2,
              y + headerHeight + 12 + maxRows * rowHeight + 16,
              `font-size="11" font-weight="800" fill="${muted}" text-anchor="middle"`,
            )
          : ''
      const stack = [
        rect(currentX, y, size.width, size.height, '#fbfbf8'),
        `<rect x="${currentX}" y="${y}" width="${size.width}" height="${headerHeight}" rx="4" fill="${panel}" stroke="${ink}" stroke-width="2"/>`,
        text(label, currentX + 12, y + 22, `font-size="11" font-weight="800" fill="${ink}"`),
        text(String(group.nodes.length), currentX + size.width - 14, y + 22, `font-size="11" font-weight="800" fill="${ink}" text-anchor="end"`),
        rows,
        more,
      ].join('')

      currentX += size.width + groupGap
      return stack
    })
    .join('')

  const connectorPoints = [
    inputX + endpointWidth,
    ...groupSizes.map((_, index) => {
      const groupX =
        laneStartX +
        groupSizes
          .slice(0, index + 1)
          .reduce((total, size, sizeIndex) => total + size.width + (sizeIndex < index ? groupGap : 0), 0)
      return groupX
    }),
  ]
  const connectorTargets = [
    laneStartX,
    ...groupSizes.slice(1).map((_, index) => {
      const prior = groupSizes
        .slice(0, index + 1)
        .reduce((total, size) => total + size.width + groupGap, 0)
      return laneStartX + prior
    }),
    outputX,
  ]
  const connectors = connectorTargets
    .map((target, index) => line(connectorPoints[index], centerY, target - 10, centerY))
    .join('')

  return `
    <svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="${ink}" />
        </marker>
        <pattern id="grid" width="28" height="28" patternUnits="userSpaceOnUse">
          <path d="M 28 0 L 0 0 0 28" fill="none" stroke="${soft}" stroke-width="1" opacity="0.45"/>
        </pattern>
      </defs>
      <rect width="100%" height="100%" fill="${bg}"/>
      <rect width="100%" height="100%" fill="url(#grid)"/>
      <g font-family="ui-monospace, SFMono-Regular, Consolas, monospace">
        ${endpoint(inputLabels, inputX, 'Inputs')}
        ${connectors}
        ${groupSvg}
        ${endpoint(outputLabels, outputX, 'Outputs')}
      </g>
    </svg>
  `
}

async function detectRuntimeDevices() {
  const devices: RuntimeDevice[] = []
  const navigatorWithGpu = navigator as Navigator & {
    gpu?: {
      requestAdapter(): Promise<
        | {
            info?: {
              architecture?: string
              description?: string
              device?: string
              vendor?: string
            }
            requestAdapterInfo?(): Promise<{
              architecture?: string
              description?: string
              device?: string
              vendor?: string
            }>
          }
        | null
      >
    }
  }

  if (navigatorWithGpu.gpu) {
    const adapter = await navigatorWithGpu.gpu.requestAdapter()
    if (adapter) {
      const adapterWithInfo = adapter as {
        info?: {
          architecture?: string
          description?: string
          device?: string
          vendor?: string
        }
        requestAdapterInfo?(): Promise<{
          architecture?: string
          description?: string
          device?: string
          vendor?: string
        }>
      }
      const info =
        adapterWithInfo.info ?? (await adapterWithInfo.requestAdapterInfo?.())
      const descriptor = [
        info?.vendor,
        info?.architecture,
        info?.device,
        info?.description,
      ]
        .filter(Boolean)
        .join(' ')
        .toLowerCase()

      if (descriptor.includes('apple')) {
        devices.push({
          id: 'apple-m',
          label: 'Apple M',
          provider: 'webgpu',
        })
      } else if (descriptor.includes('nvidia')) {
        devices.push({
          id: 'nvidia-cuda',
          label: 'NVIDIA (CUDA)',
          provider: 'webgpu',
        })
      } else if (descriptor.includes('amd')) {
        devices.push({
          id: 'amd',
          label: 'AMD',
          provider: 'webgpu',
        })
      } else if (descriptor.includes('intel')) {
        devices.push({
          id: 'intel-cpu',
          label: 'Intel CPU',
          provider: 'wasm',
        })
      }
    }
  }

  return devices
}

async function loadSampleImage() {
  const image = new Image()
  image.decoding = 'async'
  image.src = '/sample.jpeg'

  await image.decode()

  return image
}

function fixedDim(value: number | string | undefined, fallback: number) {
  return typeof value === 'number' && value > 0 ? value : fallback
}

function createImageTensor(
  image: HTMLImageElement,
  metadata: ort.InferenceSession.ValueMetadata,
) {
  if (!metadata.isTensor) {
    throw new Error('Model input is not a tensor.')
  }

  const shape = metadata.shape
  const channelsFirst = shape.length < 4 || shape[1] === 3 || shape[1] === 1
  const channels = fixedDim(channelsFirst ? shape[1] : shape[3], 3)
  const height = fixedDim(channelsFirst ? shape[2] : shape[1], 224)
  const width = fixedDim(channelsFirst ? shape[3] : shape[2], 224)
  const batch = fixedDim(shape[0], 1)
  const canvas = document.createElement('canvas')
  const context = canvas.getContext('2d', { willReadFrequently: true })

  if (!context) {
    throw new Error('Could not prepare sample image.')
  }

  canvas.width = width
  canvas.height = height
  context.drawImage(image, 0, 0, width, height)

  const pixels = context.getImageData(0, 0, width, height).data
  const dims = channelsFirst
    ? [batch, channels, height, width]
    : [batch, height, width, channels]
  const size = batch * channels * height * width

  if (metadata.type === 'uint8') {
    const data = new Uint8Array(size)

    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const pixelIndex = (y * width + x) * 4
        for (let channel = 0; channel < channels; channel += 1) {
          const value = pixels[pixelIndex + channel]
          const tensorIndex = channelsFirst
            ? channel * height * width + y * width + x
            : (y * width + x) * channels + channel
          data[tensorIndex] = value
        }
      }
    }

    return new ort.Tensor('uint8', data, dims)
  }

  const data = new Float32Array(size)

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const pixelIndex = (y * width + x) * 4
      for (let channel = 0; channel < channels; channel += 1) {
        const value = pixels[pixelIndex + channel]
        const tensorIndex = channelsFirst
          ? channel * height * width + y * width + x
          : (y * width + x) * channels + channel
        data[tensorIndex] = value
      }
    }
  }

  return new ort.Tensor('float32', data, dims)
}

async function measureDeviceRun(
  modelBytes: Uint8Array,
  device: RuntimeDevice,
  image: HTMLImageElement,
  sessionOptions: Partial<ort.InferenceSession.SessionOptions> = {},
  onProgress?: (completed: number, total: number) => void,
) {
  const profileEvents: WebGpuProfileEvent[] = []
  let currentSampleIndex = -1
  const webgpuEnv = ort.env.webgpu as typeof ort.env.webgpu & {
    profiling?: {
      mode?: 'off' | 'default'
      ondata?: (data: WebGpuProfileEvent) => void
    }
  }
  webgpuEnv.profiling ??= {}
  const previousProfilingMode = webgpuEnv.profiling.mode
  const previousProfilingHandler = webgpuEnv.profiling.ondata
  let session: ort.InferenceSession | null = null

  if (device.provider === 'webgpu') {
    webgpuEnv.profiling.mode = 'default'
    webgpuEnv.profiling.ondata = (data) => {
      profileEvents.push({
        kernelType: data.kernelType,
        kernelName: data.kernelName,
        programName: data.programName,
        startTime: data.startTime,
        endTime: data.endTime,
        sampleIndex: currentSampleIndex,
      })
    }
  }

  try {
    session = await ort.InferenceSession.create(modelBytes, {
      ...sessionOptions,
      executionProviders: [device.provider],
    })
    const inputMetadata = session.inputMetadata.find((input) => input.isTensor)

    if (!inputMetadata) {
      throw new Error('No tensor input found.')
    }

    const inputTensor = createImageTensor(image, inputMetadata)
    const feeds = { [inputMetadata.name]: inputTensor }

    await session.run(feeds)

    const samples: number[] = []
    profileEvents.length = 0
    for (let index = 0; index < MEASURED_RUNS; index += 1) {
      currentSampleIndex = index
      const startedAt = performance.now()
      await session.run(feeds)
      samples.push(performance.now() - startedAt)
      onProgress?.(index + 1, MEASURED_RUNS)
      await new Promise((resolve) => window.setTimeout(resolve, 0))
      currentSampleIndex = -1
    }

    await new Promise((resolve) => window.setTimeout(resolve, 0))

    return {
      totalMs: mean(samples),
      totalStdMs: standardDeviation(samples),
      profileEvents,
      sampleCount: samples.length,
    }
  } finally {
    await session?.release()
    if (device.provider === 'webgpu') {
      webgpuEnv.profiling.mode = previousProfilingMode
      webgpuEnv.profiling.ondata = previousProfilingHandler
    }
  }
}

function parseOnnxModel(bytes: Uint8Array, modelName: string): ModelGraph {
  const reader = Reader.create(bytes)

  while (reader.pos < reader.len) {
    const tag = reader.uint32()

    if ((tag >>> 3) === 7) {
      return readMessage(reader, (graphReader, graphEnd) =>
        parseGraph(graphReader, graphEnd, modelName),
      )
    }

    reader.skipType(tag & 7)
  }

  throw new Error('No graph found in ONNX model')
}

function App() {
  const [graph, setGraph] = useState<ModelGraph | null>(null)
  const [modelBytes, setModelBytes] = useState<Uint8Array | null>(null)
  const [status, setStatus] = useState<LoadState>('idle')
  const [message, setMessage] = useState('Drop an ONNX model to inspect it.')
  const [runState, setRunState] = useState<RunState>('idle')
  const [hardwareState, setHardwareState] = useState<HardwareState>('idle')
  const [runtimeDevices, setRuntimeDevices] = useState<RuntimeDevice[]>([])
  const [deviceMessage, setDeviceMessage] = useState('')
  const [activeGroup, setActiveGroup] = useState('')
  const [deviceRuns, setDeviceRuns] = useState<DeviceRun[]>([])
  const [rankedTimes, setRankedTimes] = useState<RankedGroupTime[]>([])
  const [selectedGroupLabel, setSelectedGroupLabel] = useState<string | null>(
    null,
  )
  const [selectedNode, setSelectedNode] = useState<GraphNode | null>(null)
  const [inspectionState, setInspectionState] =
    useState<InspectionState>('idle')
  const [inspectionMessage, setInspectionMessage] = useState(
    'Using sample.jpeg as the model input.',
  )
  const [featureMapUrl, setFeatureMapUrl] = useState<string | null>(null)
  const [stagedFusionIds, setStagedFusionIds] = useState<string[]>([])
  const [optimizerRunState, setOptimizerRunState] =
    useState<'idle' | 'running' | 'complete' | 'error'>('idle')
  const [optimizerComparison, setOptimizerComparison] =
    useState<OptimizerComparison | null>(null)
  const [benchmarkProgress, setBenchmarkProgress] =
    useState<BenchmarkProgress | null>(null)
  const [optimizerProgress, setOptimizerProgress] =
    useState<BenchmarkProgress | null>(null)
  const [optimizerSteps, setOptimizerSteps] = useState<OptimizerStep[]>([])
  const graphSegmentRefs = useRef(new Map<string, HTMLDivElement>())
  const graphStageRef = useRef<HTMLDivElement | null>(null)

  async function refreshRuntimeDevices() {
    setHardwareState('detecting')
    setDeviceMessage('Detecting NVIDIA, AMD, Intel CPU, and Apple M resources...')

    try {
      const devices = await detectRuntimeDevices()
      setRuntimeDevices(devices)
      setHardwareState(devices.length ? 'ready' : 'error')
      setDeviceMessage(
        devices.length
          ? `Found ${devices.map((device) => device.label).join(', ')}.`
          : 'No supported runtime found: NVIDIA, AMD, Intel CPU, or Apple M.',
      )

      return devices
    } catch (error) {
      setRuntimeDevices([])
      setHardwareState('error')
      setDeviceMessage(
        error instanceof Error
          ? error.message
          : 'Could not detect available hardware.',
      )

      return []
    }
  }

  useEffect(() => {
    void refreshRuntimeDevices()
  }, [])

  async function loadModel(file: File) {
    setStatus('loading')
    setMessage('Loading model...')

    try {
      const bytes = new Uint8Array(await file.arrayBuffer())
      const session = await ort.InferenceSession.create(bytes)
      await session.release()

      setGraph(parseOnnxModel(bytes, file.name))
      setModelBytes(bytes)
      setStatus('ready')
      setMessage('Graph loaded.')
      setRunState('idle')
      setActiveGroup('')
      setDeviceRuns([])
      setRankedTimes([])
      setSelectedGroupLabel(null)
      setSelectedNode(null)
      setInspectionState('idle')
      setInspectionMessage('Using sample.jpeg as the model input.')
      setFeatureMapUrl(null)
      setStagedFusionIds([])
      setOptimizerRunState('idle')
      setOptimizerComparison(null)
      setBenchmarkProgress(null)
      setOptimizerProgress(null)
      setOptimizerSteps([])
    } catch (error) {
      setGraph(null)
      setModelBytes(null)
      setStatus('error')
      setMessage(
        error instanceof Error ? error.message : 'Could not load ONNX model.',
      )
    }
  }

  async function inspectTensor(tensorName: string) {
    if (!graph || !modelBytes || !tensorName) return

    setInspectionState('running')
    setInspectionMessage(`Exposing ${tensorName} and running inspection...`)
    setFeatureMapUrl(null)

    try {
      let device = deviceRuns.find((run) => !run.error)?.device

      if (!device) {
        const devices = await detectRuntimeDevices()
        device = devices[0]
      }

      if (!device) {
        throw new Error(
          'No supported runtime found: NVIDIA (CUDA), AMD, Intel CPU, or Apple M.',
        )
      }

      const inspectionBytes = graph.outputs.includes(tensorName)
        ? modelBytes
        : addOutputToOnnxModel(modelBytes, tensorName)
      const image = await loadSampleImage()
      const session = await ort.InferenceSession.create(inspectionBytes, {
        executionProviders: [device.provider],
      })

      try {
        const inputMetadata = session.inputMetadata.find((input) => input.isTensor)

        if (!inputMetadata) {
          throw new Error('No tensor input found.')
        }

        const feeds = {
          [inputMetadata.name]: createImageTensor(image, inputMetadata),
        }
        const outputs = await session.run(feeds)
        const tensor = outputs[tensorName]

        if (!tensor) {
          throw new Error(`Runtime did not return ${tensorName}.`)
        }

        setFeatureMapUrl(tensorToFeatureMapUrl(tensor))
        setInspectionState('complete')
        setInspectionMessage('')
      } finally {
        await session.release()
      }
    } catch (error) {
      setInspectionState('error')
      setInspectionMessage(
        error instanceof Error ? error.message : 'Could not inspect tensor.',
      )
    }
  }

  function selectGroup(label: string) {
    if (!graph) return

    const group = groupByLabel(graph, label)
    const outputName = tensorOutputName(group)

    setSelectedNode(null)
    setSelectedGroupLabel(label)
    window.requestAnimationFrame(() => {
      const container = graphStageRef.current
      const segment = graphSegmentRefs.current.get(label)

      if (!container || !segment) return

      const containerRect = container.getBoundingClientRect()
      const segmentRect = segment.getBoundingClientRect()
      const nextTop =
        container.scrollTop +
        segmentRect.top -
        containerRect.top -
        container.clientHeight / 2 +
        segment.clientHeight / 2

      container.scrollTo({
        top: Math.max(0, nextTop),
        behavior: 'smooth',
      })
    })

    if (outputName) {
      void inspectTensor(outputName)
    } else {
      setInspectionState('error')
      setInspectionMessage('Selected group has no output tensor.')
      setFeatureMapUrl(null)
    }
  }

  async function executeModel() {
    if (!graph || !modelBytes) return

    setRunState(runtimeDevices.length ? 'running' : 'detecting')
    if (!runtimeDevices.length) {
      setDeviceMessage('Detecting NVIDIA, AMD, Intel CPU, and Apple M resources...')
    }
    setActiveGroup('')
    setDeviceRuns([])
    setRankedTimes([])
    setStagedFusionIds([])
    setOptimizerRunState('idle')
    setOptimizerComparison(null)
    setBenchmarkProgress(null)
    setOptimizerProgress(null)
    setOptimizerSteps([])

    try {
      const devices = runtimeDevices.length
        ? runtimeDevices
        : await refreshRuntimeDevices()
      if (!devices.length) {
        throw new Error(
          'No supported runtime found: NVIDIA (CUDA), AMD, Intel CPU, or Apple M.',
        )
      }
      setDeviceMessage(
        `Found ${devices.map((device) => device.label).join(', ')}.`,
      )
      setRunState('running')

      const sampleImage = await loadSampleImage()
      const runs: DeviceRun[] = []
      const rowsByLabel = new Map<string, RankedGroupTime>()

      for (const device of devices) {
        try {
          setActiveGroup(`Running ${MEASURED_RUNS} passes on ${device.label}`)
          setBenchmarkProgress({
            current: 0,
            label: `${device.label} benchmark`,
            total: MEASURED_RUNS,
          })
          const result = await measureDeviceRun(
            modelBytes,
            device,
            sampleImage,
            {},
            (current, total) =>
              setBenchmarkProgress({
                current,
                label: `${device.label} benchmark`,
                total,
              }),
          )
          const profiledRows =
            device.provider === 'webgpu'
              ? buildActualProfileRows(
                  graph,
                  device.id,
                  result.profileEvents,
                  result.sampleCount,
                )
              : []
          const actualRows = appendRuntimeResidualRow(
            profiledRows,
            device.id,
            result.totalMs,
            result.totalStdMs,
          )
          const run: DeviceRun = {
            device,
            totalMs: roundMs(result.totalMs),
            totalStdMs: result.totalStdMs,
            profileEvents: result.profileEvents,
            note: actualRows.length
              ? undefined
              : 'Per-group profiler unavailable in this browser backend.',
          }
          runs.push(run)
          setDeviceRuns([...runs])

          for (const row of actualRows) {
            const existing: RankedGroupTime = rowsByLabel.get(row.label) ?? {
              label: row.label,
              times: {},
              stds: {},
              maxMs: 0,
              selectable: row.selectable,
              reported: {},
              status: {},
              note: {},
            }
            existing.times = { ...existing.times, ...row.times }
            existing.stds = { ...existing.stds, ...row.stds }
            existing.reported = { ...existing.reported, ...row.reported }
            existing.status = { ...existing.status, ...row.status }
            existing.note = { ...existing.note, ...row.note }
            existing.maxMs = Math.max(...Object.values(existing.times))
            existing.selectable = existing.selectable !== false && row.selectable !== false
            rowsByLabel.set(row.label, existing)
          }
          setRankedTimes([...rowsByLabel.values()])
        } catch (error) {
          runs.push({
            device,
            error:
              error instanceof Error
                ? error.message
                : 'Backend execution failed.',
          })
          setDeviceRuns([...runs])
        }
      }

      setActiveGroup('')
      setBenchmarkProgress(null)
      setRunState(runs.some((run) => !run.error) ? 'complete' : 'error')
      if (!runs.some((run) => !run.error)) {
        setDeviceMessage('Execution failed on every detected runtime.')
      }
    } catch (error) {
      setBenchmarkProgress(null)
      setRunState('error')
      setDeviceMessage(
        error instanceof Error ? error.message : 'Execution failed.',
      )
    }
  }

  async function executeOptimizerExperiment() {
    if (!modelBytes || !stagedFusionIds.length) return

    const baselineRun = deviceRuns.find((run) => !run.error && run.totalMs)
    const queuedItems = graphEditableOpportunityItems.filter((item) =>
      stagedFusionIds.includes(item.id),
    )

    if (!baselineRun?.totalMs) {
      setOptimizerRunState('error')
      setOptimizerComparison({
        baselineTotalMs: 0,
        deviceLabel: 'unknown',
        error: 'Run the baseline model first.',
        stagedCount: stagedFusionIds.length,
      })
      return
    }

    setOptimizerRunState('running')
    setOptimizerComparison(null)
    setOptimizerProgress(null)
    setOptimizerSteps(
      queuedItems.map((item) => ({
        id: item.id,
        label: `${item.groupLabel ?? 'Graph'} · ${item.label}`,
        status: 'queued',
      })),
    )

    try {
      let variantBytes: Uint8Array<ArrayBufferLike> = new Uint8Array(modelBytes)
      let appliedEdits = 0

      for (const item of queuedItems) {
        setOptimizerSteps((steps) =>
          steps.map((step) =>
            step.id === item.id ? { ...step, status: 'editing' } : step,
          ),
        )
        const edit = applyQueuedGraphEdit(variantBytes, item)
        variantBytes = edit.bytes
        if (edit.applied) appliedEdits += 1
        setOptimizerSteps((steps) =>
          steps.map((step) =>
            step.id === item.id
              ? {
                  ...step,
                  label: edit.applied ? step.label : `${step.label} · ${edit.message}`,
                  status: edit.applied ? 'applied' : 'skipped',
                }
              : step,
          ),
        )
        await new Promise((resolve) => window.setTimeout(resolve, 0))
      }

      if (!appliedEdits) {
        throw new Error('No graph edits were applied.')
      }

      setOptimizerSteps((steps) => [
        ...steps,
        {
          id: 'session',
          label: 'Create session from edited ONNX graph',
          status: 'running',
        },
      ])
      const sampleImage = await loadSampleImage()
      setOptimizerProgress({
        current: 0,
        label: `${baselineRun.device.label} optimized benchmark`,
        total: MEASURED_RUNS,
      })
      const result = await measureDeviceRun(
        variantBytes,
        baselineRun.device,
        sampleImage,
        {},
        (current, total) => {
          setOptimizerProgress({
            current,
            label: `${baselineRun.device.label} optimized benchmark`,
            total,
          })
          if (current === 1) {
            setOptimizerSteps((steps) =>
              steps.map((step) =>
                step.id === 'session'
                  ? { ...step, status: 'complete' }
                  : step,
              ),
            )
          }
        },
      )

      setOptimizerComparison({
        baselineTotalMs: baselineRun.totalMs,
        deviceLabel: baselineRun.device.label,
        stagedCount: stagedFusionIds.length,
        variantTotalMs: roundMs(result.totalMs),
      })
      setOptimizerProgress(null)
      setOptimizerSteps((steps) =>
        steps.map((step) => ({ ...step, status: 'complete' })),
      )
      setOptimizerRunState('complete')
    } catch (error) {
      setOptimizerProgress(null)
      setOptimizerSteps((steps) =>
        steps.map((step) =>
          step.status === 'running' || step.status === 'editing'
            ? { ...step, status: 'error' }
            : step,
        ),
      )
      setOptimizerComparison({
        baselineTotalMs: baselineRun.totalMs,
        deviceLabel: baselineRun.device.label,
        error:
          error instanceof Error ? error.message : 'Optimizer experiment failed.',
        stagedCount: stagedFusionIds.length,
      })
      setOptimizerRunState('error')
    }
  }

  async function exportGraphPng() {
    if (!graph) return

    const svg = buildGraphSvg(graph)
    const blob = new Blob([svg], { type: 'image/svg+xml;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const image = new Image()

    await new Promise<void>((resolve, reject) => {
      image.onload = () => resolve()
      image.onerror = reject
      image.src = url
    })

    const canvas = document.createElement('canvas')
    canvas.width = image.naturalWidth * window.devicePixelRatio
    canvas.height = image.naturalHeight * window.devicePixelRatio

    const context = canvas.getContext('2d')
    if (!context) {
      URL.revokeObjectURL(url)
      return
    }

    context.scale(window.devicePixelRatio, window.devicePixelRatio)
    context.drawImage(image, 0, 0)
    URL.revokeObjectURL(url)

    const safeName = graph.modelName.replace(/\.onnx$/i, '').replace(/\W+/g, '-')
    const link = document.createElement('a')
    link.download = `${safeName || 'model-graph'}-graph.png`
    document.body.appendChild(link)

    canvas.toBlob((pngBlob) => {
      if (!pngBlob) {
        link.remove()
        return
      }

      const pngUrl = URL.createObjectURL(pngBlob)
      link.href = pngUrl
      link.click()
      link.remove()
      URL.revokeObjectURL(pngUrl)
    }, 'image/png')
  }

  const selectedGroup = useMemo(
    () =>
      graph && selectedNode
        ? ({ kind: 'blocks', nodes: [selectedNode] } satisfies NodeGroup)
        : graph && selectedGroupLabel
          ? groupByLabel(graph, selectedGroupLabel)
          : null,
    [graph, selectedGroupLabel, selectedNode],
  )
  const selectedTensorInfo = graph
    ? groupTensorInfo(graph, selectedGroup)
    : { inputs: [], outputs: [] }
  const selectedStats = graph
    ? groupStats(graph, selectedGroup)
    : { graphConstants: 0, parameters: 0, flops: 0, inputBytes: 0, outputBytes: 0 }
  const modelStats = graph
    ? groupStats(graph, null)
    : { graphConstants: 0, parameters: 0, flops: 0, inputBytes: 0, outputBytes: 0 }
  const analysisDeviceRun = deviceRuns.find((run) => !run.error)
  const analysisRows =
    graph && analysisDeviceRun
      ? buildAnalysisRows(graph, rankedTimes, analysisDeviceRun)
      : []
  const analysisTotalMs = analysisDeviceRun?.totalMs ?? 0
  const operatorAnalysisRows = analysisRows.filter((row) => row.group)
  const hotspotRows = [...operatorAnalysisRows]
    .sort((first, second) => second.timeMs - first.timeMs)
    .slice(0, 3)
  const primaryFinding = hotspotRows[0]
  const primaryFindingShare =
    primaryFinding && analysisTotalMs
      ? (primaryFinding.timeMs / analysisTotalMs) * 100
      : 0
  const primaryFindingTwentyPercentSaveMs = primaryFinding
    ? primaryFinding.timeMs * 0.2
    : 0
  const primaryFindingTwentyPercentSaveShare = primaryFindingShare * 0.2
  const primaryFindingRoiRows = primaryFinding
    ? [10, 25, 50].map((improvement) => ({
        improvement,
        saveMs: primaryFinding.timeMs * (improvement / 100),
        saveShare: primaryFindingShare * (improvement / 100),
      }))
    : []
  const lowValueTarget = [...operatorAnalysisRows]
    .filter((row) => row.timeMs > 0 && analysisTotalMs)
    .map((row) => ({
      ...row,
      share: (row.timeMs / analysisTotalMs) * 100,
    }))
    .filter((row) => row.share <= 3)
    .sort((first, second) => second.timeMs - first.timeMs)[0]
  const rowsByFamily = operatorAnalysisRows.reduce((families, row) => {
    if (!row.stats.flops || !row.timeMs) return families

    const existing = families.get(row.family) ?? []
    existing.push({
      ...row,
      throughput: row.stats.flops / (row.timeMs / 1000),
    })
    families.set(row.family, existing)

    return families
  }, new Map<string, Array<(typeof operatorAnalysisRows)[number] & { throughput: number }>>())
  const suspiciousOperator = Array.from(rowsByFamily.values())
    .filter((rows) => rows.length >= 3)
    .flatMap((rows) => {
      const familyMedianThroughput = median(rows.map((row) => row.throughput))

      return rows.map((row) => ({
        ...row,
        medianThroughput: familyMedianThroughput,
        throughputRatio: familyMedianThroughput
          ? row.throughput / familyMedianThroughput
          : 1,
      }))
    })
    .filter((row) => row.throughputRatio < 0.6)
    .sort((first, second) => first.throughputRatio - second.throughputRatio)[0]
  const hotspotShare = hotspotRows.reduce(
    (total, row) => total + (analysisTotalMs ? row.timeMs / analysisTotalMs : 0),
    0,
  )
  const familyRows = Array.from(
    operatorAnalysisRows
      .reduce((families, row) => {
        const existing = families.get(row.family) ?? {
          count: 0,
          family: row.family,
          timeMs: 0,
        }

        existing.count += row.group?.nodes.length ?? 0
        existing.timeMs += row.timeMs
        families.set(row.family, existing)

        return families
      }, new Map<string, { count: number; family: string; timeMs: number }>())
      .values(),
  ).sort((first, second) => second.timeMs - first.timeMs)
  const dominantFamily = familyRows[0]
  const dominantFamilyShare =
    dominantFamily && analysisTotalMs
      ? (dominantFamily.timeMs / analysisTotalMs) * 100
      : 0
  const costRuntimeRows = [...operatorAnalysisRows]
    .filter((row) => row.stats.flops > 0 && row.timeMs > 0)
    .map((row) => ({
      ...row,
      throughput: row.stats.flops / (row.timeMs / 1000),
    }))
    .sort((first, second) => first.throughput - second.throughput)
    .slice(0, 3)
  const smallOps = graph
    ? graph.nodes.filter((node) => smallOpFamily(operatorFamily(node.opType)))
    : []
  const smallOpCounts = Array.from(
    smallOps
      .reduce((ops, node) => {
        ops.set(node.opType, (ops.get(node.opType) ?? 0) + 1)
        return ops
      }, new Map<string, number>())
      .entries(),
  ).sort((first, second) => second[1] - first[1])
  const smallOpRows = analysisRows.filter((row) => smallOpFamily(row.family))
  const smallOpTimeMs = smallOpRows.reduce((total, row) => total + row.timeMs, 0)
  const dataMovementRows = analysisRows.filter((row) =>
    row.group?.nodes.some(isDataMovementNode),
  )
  const dataMovementTimeMs = dataMovementRows.reduce(
    (total, row) => total + row.timeMs,
    0,
  )
  const dataMovementBytes = dataMovementRows.reduce(
    (total, row) => total + row.stats.inputBytes + row.stats.outputBytes,
    0,
  )
  const preprocessRow = analysisRows.find((row) => row.label === 'Preprocess')
  const preprocessShare =
    preprocessRow && analysisTotalMs
      ? (preprocessRow.timeMs / analysisTotalMs) * 100
      : 0
  const runtimeOverheadRow = analysisRows.find(
    (row) => row.label === 'Runtime overhead',
  )
  const instabilityPercent =
    analysisDeviceRun?.totalMs && analysisDeviceRun.totalStdMs
      ? (analysisDeviceRun.totalStdMs / analysisDeviceRun.totalMs) * 100
      : 0
  const selectedTimes = selectedGroupLabel
    ? rankedTimes.find((row) => row.label === selectedGroupLabel)?.times
    : undefined
  const selectedTimeRow = selectedGroupLabel
    ? rankedTimes.find((row) => row.label === selectedGroupLabel)
    : undefined
  const selectedReportedTimes = selectedTimes
    ? Object.entries(selectedTimes).filter(
        ([deviceId]) => selectedTimeRow?.reported?.[deviceId] !== false,
      )
    : []
  const fusionDeviceRun = deviceRuns.find((run) => !run.error)
  const graphFusionExecutionItems = useMemo(
    () =>
      graph && fusionDeviceRun
        ? buildGraphFusionExecutionItems(
            graph,
            fusionDeviceRun.profileEvents ?? [],
          )
        : [],
    [graph, fusionDeviceRun],
  )
  const graphFusionOpportunityItems = graphFusionExecutionItems.filter(
    (item) => item.status === 'opportunity',
  )
  const graphEditableOpportunityItems = graphFusionOpportunityItems.filter(
    isGraphEditableFusionItem,
  )
  const graphFusionFusedCount = graphFusionExecutionItems.filter(
    (item) => item.status === 'fused',
  ).length
  const stagedFusionItems = graphEditableOpportunityItems.filter((item) =>
    stagedFusionIds.includes(item.id),
  )
  const fusionExecutionItems = useMemo(
    () =>
      selectedGroup
        ? buildFusionExecutionItems(
            selectedGroup.nodes,
            fusionDeviceRun?.profileEvents ?? [],
            selectedGroupLabel ?? undefined,
          )
        : [],
    [fusionDeviceRun, selectedGroup, selectedGroupLabel],
  )
  const fusionRuntimeKernelCount = fusionExecutionItems.reduce(
    (total, item) => total + (item.status === 'fused' ? 1 : item.paths.length),
    0,
  )
  const fusionFusedOpsCount = selectedGroup
    ? Math.max(0, selectedGroup.nodes.length - fusionRuntimeKernelCount)
    : 0
  const fusionOpportunityCount = fusionExecutionItems.filter(
    (item) => item.status === 'opportunity',
  ).length
  const detailTitle =
    selectedNode && selectedGroupLabel === null
      ? nodeMainLayerName(selectedNode)
      : selectedGroupLabel ?? 'Sample input'
  const detailLayerName = selectedGroup
    ? selectedGroupLabel ?? nodeMainLayerName(selectedGroup.nodes[0])
    : graph?.inputs[0] ?? 'sample.jpeg'
  const hasExecutionResults = deviceRuns.length > 0

  return (
    <main className="app-shell">
      <section className="workspace" aria-label="AI Autopsy workspace">
        <header className="masthead">
          <p className="eyebrow">AI AUTOPSY</p>
        </header>

        <label className={`drop-zone ${graph ? 'drop-zone-loaded' : ''}`}>
          <span>{graph ? 'Model loaded' : 'Drop an ONNX model'}</span>
          <strong>{graph?.modelName || '.onnx'}</strong>
          <input
            type="file"
            accept=".onnx"
            onChange={(event) => {
              const file = event.target.files?.[0]
              if (file) void loadModel(file)
            }}
          />
        </label>

        {graph ? (
        <div className="workbench">
          <aside className="graph-panel" aria-label="Model graph">
        <div className="graph-toolbar">
          <h2 className="graph-title">Model Graph</h2>
          {graph ? (
            <div className="graph-actions">
              <button
                className="export-button"
                type="button"
                onClick={exportGraphPng}
              >
                Export PNG
              </button>
            </div>
          ) : null}
        </div>

        <div
          className={`graph-stage graph-stage-${status}`}
          ref={graphStageRef}
        >
          {graph ? (
            <div className="graph" aria-label={`${graph.modelName} graph`}>
              <div className="graph-column">
                <p className="column-label">Inputs</p>
                {(graph.inputs.length ? graph.inputs : ['input']).map(
                  (input) => (
                    <div className="endpoint" key={input}>
                      {input}
                    </div>
                  ),
                )}
              </div>

              <div className="edge" aria-hidden="true" />

              <div className="node-lane">
                {(() => {
                  const groups = groupGraphNodes(graph.nodes)
                  const labels = rankedGroupLabels(groups)

                  return groups.map((group, index) => {
                    const label = labels[index]
                    const isSelected = selectedGroupLabel === label

                    return (
                    <div
                      className={`graph-segment ${
                        isSelected ? 'graph-segment-selected' : ''
                      }`}
                      key={`${group.kind}-${index}`}
                      ref={(element) => {
                        if (element) {
                          graphSegmentRefs.current.set(label, element)
                        } else {
                          graphSegmentRefs.current.delete(label)
                        }
                      }}
                    >
                    {group.kind === 'layers' ? (
                      <div className={`layer-stack ${isSelected ? 'is-selected' : ''}`}>
                        <div className="stack-header">
                          <span>{group.label}</span>
                          <strong>{group.nodes.length}</strong>
                        </div>
                        {group.nodes.map((node) => (
                          <article
                            className={`graph-layer ${isSelected ? 'is-selected' : ''}`}
                            key={node.id}
                            role="button"
                            tabIndex={0}
                            onClick={() => selectGroup(label)}
                            onKeyDown={(event) => {
                              if (event.key === 'Enter' || event.key === ' ') {
                                selectGroup(label)
                              }
                            }}
                          >
                            <strong>{node.opType}</strong>
                            <span>{netLayerPath(node.name)}</span>
                          </article>
                        ))}
                      </div>
                    ) : group.kind === 'preprocess' ? (
                      <div
                        className={`layer-stack preprocess-stack ${
                          isSelected ? 'is-selected' : ''
                        }`}
                      >
                        <div className="stack-header">
                          <span>Preprocess</span>
                          <strong>{group.nodes.length}</strong>
                        </div>
                        {group.nodes.map((node) => (
                          <article
                            className={`graph-layer ${isSelected ? 'is-selected' : ''}`}
                            key={node.id}
                            role="button"
                            tabIndex={0}
                            onClick={() => selectGroup(label)}
                            onKeyDown={(event) => {
                              if (event.key === 'Enter' || event.key === ' ') {
                                selectGroup(label)
                              }
                            }}
                          >
                            <strong>{node.opType}</strong>
                            <span>{node.name}</span>
                          </article>
                        ))}
                      </div>
                    ) : (
                      <div className="block-row">
                        {group.nodes.map((node) => (
                          <article
                            className={`graph-node ${isSelected ? 'is-selected' : ''}`}
                            key={node.id}
                            role="button"
                            tabIndex={0}
                            onClick={() => selectGroup(label)}
                            onKeyDown={(event) => {
                              if (event.key === 'Enter' || event.key === ' ') {
                                selectGroup(label)
                              }
                            }}
                          >
                            <strong>{node.opType}</strong>
                            <span>{node.name}</span>
                          </article>
                        ))}
                      </div>
                    )}
                    {index < groups.length - 1 ? (
                      <div className="group-connector" aria-hidden="true" />
                    ) : null}
                  </div>
                  )
                  })
                })()}
              </div>

              <div className="edge" aria-hidden="true" />

              <div className="graph-column">
                <p className="column-label">Outputs</p>
                {(graph.outputs.length ? graph.outputs : ['output']).map(
                  (output) => (
                    <div className="endpoint" key={output}>
                      {output}
                    </div>
                  ),
                )}
              </div>
            </div>
          ) : (
            <p className="empty-state">{message}</p>
          )}
        </div>

          </aside>

          <div className="content-panel">
          <div
            className={`analysis-grid ${
              hasExecutionResults ? '' : 'analysis-grid-runtime-only'
            }`}
          >
            <section className="execution-panel" aria-label="Execution timings">
            <div className="execution-status">
              <strong>
                {runState === 'complete'
                  ? 'Complete'
                  : runState === 'error'
                    ? 'Error'
                    : hardwareState === 'detecting'
                      ? 'Detecting'
                      : 'Runtime'}
              </strong>
              <span>{deviceMessage || 'Hardware detection pending.'}</span>
              <button
                className="execute-button"
                type="button"
                onClick={executeModel}
                disabled={
                  runState === 'detecting' ||
                  runState === 'running' ||
                  hardwareState === 'detecting'
                }
              >
                {runState === 'running' ? 'Running' : 'Execute'}
              </button>
              {activeGroup ? <em>{activeGroup}</em> : null}
            </div>
            {benchmarkProgress ? (
              <div className="benchmark-progress" aria-label="Benchmark progress">
                <div>
                  <span>{benchmarkProgress.label}</span>
                  <strong>
                    {benchmarkProgress.current}/{benchmarkProgress.total}
                  </strong>
                </div>
                <span className="progress-track">
                  <span
                    className="progress-fill"
                    style={{
                      width: `${Math.min(
                        100,
                        (benchmarkProgress.current / benchmarkProgress.total) *
                          100,
                      )}%`,
                    }}
                  />
                </span>
              </div>
            ) : null}

            {hasExecutionResults ? (
              <div className="device-grid">
                {deviceRuns.map((run) => (
                  <div className="device-card" key={run.device.id}>
                    <span>{run.device.label}</span>
                    <strong>
                      {run.error
                        ? 'Unavailable'
                        : `${run.totalMs?.toFixed(1)} ms${
                            run.totalStdMs !== undefined
                              ? ` (± ${run.totalStdMs.toFixed(2)})`
                              : ''
                          }`}
                    </strong>
                    {run.error ? <small>{run.error}</small> : null}
                    {!run.error && run.note ? <small>{run.note}</small> : null}
                  </div>
                ))}
                <div className="model-stats-card">
                  <span>ONNX Graph</span>
                  <dl>
                    <div>
                      <dt>Parameters</dt>
                      <dd>
                        {formatInteger(modelStats.parameters)}
                        {modelStats.graphConstants ? (
                          <small>
                            + {formatInteger(modelStats.graphConstants)} graph constants
                          </small>
                        ) : null}
                      </dd>
                    </div>
                    <div>
                      <dt>Estimated FLOPs</dt>
                      <dd>{formatFlops(modelStats.flops)}</dd>
                    </div>
                    <div>
                      <dt>Input tensor size</dt>
                      <dd>{formatBytes(modelStats.inputBytes)}</dd>
                    </div>
                    <div>
                      <dt>Output tensor size</dt>
                      <dd>{formatBytes(modelStats.outputBytes)}</dd>
                    </div>
                  </dl>
                  <small>Source: ONNX Graph</small>
                </div>
              </div>
            ) : null}

            {rankedTimes.length ? (
              <div className="timing-rank">
                {deviceRuns
                  .filter((run) => !run.error)
                  .map((run) => (
                    <div className="rank-list" key={run.device.id}>
                      <div className="rank-title">{run.device.label}</div>
                      {(() => {
                        const rows = rankedTimes.filter(
                          (row) =>
                            row.times[run.device.id] !== undefined ||
                            row.reported?.[run.device.id] === false,
                        )
                        const totalMs = rows.reduce(
                          (total, row) =>
                            total + (row.times[run.device.id] ?? 0),
                          0,
                        )
                        let elapsedMs = 0

                        return rows.map((row, index) => (
                          <div
                            className={`rank-row ${
                              row.selectable === false ? 'rank-row-static' : ''
                            } ${selectedGroupLabel === row.label ? 'is-selected' : ''}`}
                            key={`${run.device.id}-${row.label}`}
                            role={row.selectable === false ? undefined : 'button'}
                            tabIndex={row.selectable === false ? undefined : 0}
                            onClick={
                              row.selectable === false
                                ? undefined
                                : () => selectGroup(row.label)
                            }
                            onKeyDown={(event) => {
                              if (row.selectable === false) return
                              if (event.key === 'Enter' || event.key === ' ') {
                                selectGroup(row.label)
                              }
                            }}
                          >
                            <span>{index + 1}</span>
                            <strong>
                              {row.label}
                              {row.note?.[run.device.id] ? (
                                <small>{row.note[run.device.id]}</small>
                              ) : null}
                            </strong>
                            <div className="gantt-track">
                              {(() => {
                                const isReported =
                                  row.reported?.[run.device.id] !== false
                                const timingStatus =
                                  row.status?.[run.device.id] ?? 'fused'
                                const durationMs =
                                  row.times[run.device.id] ?? 0
                                const stdMs = row.stds[run.device.id]
                                const left = totalMs
                                  ? (elapsedMs / totalMs) * 100
                                  : 0
                                const width = totalMs
                                  ? (durationMs / totalMs) * 100
                                  : 0
                                if (isReported) elapsedMs += durationMs

                                return (
                                  <>
                                    <span className="gantt-lane">
                                      <span
                                        className="gantt-bar"
                                        style={{
                                          left: `${left}%`,
                                          width: `${
                                            isReported && durationMs > 0
                                              ? Math.max(width, 2)
                                              : 0
                                          }%`,
                                        }}
                                      />
                                    </span>
                                    <em>
                                      {isReported
                                        ? `${durationMs.toFixed(1)} ms${
                                            stdMs !== undefined
                                              ? ` (± ${stdMs.toFixed(2)})`
                                              : ''
                                          }`
                                        : timingStatus}
                                    </em>
                                  </>
                                )
                              })()}
                            </div>
                          </div>
                        ))
                      })()}
                    </div>
                  ))}
              </div>
            ) : null}

            {analysisDeviceRun && analysisRows.length ? (
              <section className="diagnosis-panel" aria-label="Model diagnosis">
                <div className="diagnosis-header">
                  <span>ANALYZE</span>
                  <strong>Model Diagnosis</strong>
                  <em>
                    Total {analysisTotalMs.toFixed(1)} ms on{' '}
                    {analysisDeviceRun.device.label}
                  </em>
                </div>

                {primaryFinding ? (
                  <article className="autopsy-finding">
                    <div className="finding-topline">
                      <span>FINDING #01</span>
                      <strong>{impactLabel(primaryFindingShare)}</strong>
                    </div>
                    <h3>
                      {primaryFinding.label} is your primary optimization target.
                    </h3>

                    <div className="finding-metrics">
                      <div>
                        <span>Runtime</span>
                        <strong>{primaryFinding.timeMs.toFixed(2)} ms</strong>
                      </div>
                      <div>
                        <span>Share</span>
                        <strong>{formatPercent(primaryFindingShare)}</strong>
                      </div>
                      <div>
                        <span>Compute</span>
                        <strong>{formatFlops(primaryFinding.stats.flops)}</strong>
                      </div>
                      <div>
                        <span>Output</span>
                        <strong>{formatBytes(primaryFinding.stats.outputBytes)}</strong>
                      </div>
                    </div>

                    <p className="finding-impact">
                      20% faster here saves ~
                      {primaryFindingTwentyPercentSaveMs.toFixed(2)} ms (
                      {formatPercent(primaryFindingTwentyPercentSaveShare)}
                      overall). Max possible gain:{' '}
                      {formatPercent(primaryFindingShare)}.
                    </p>

                    <div className="finding-roi">
                      {primaryFindingRoiRows.map((row) => (
                        <span key={row.improvement}>
                          {row.improvement}% faster
                          <strong>~{formatPercent(row.saveShare)}</strong>
                        </span>
                      ))}
                      <span>
                        max
                        <strong>~{formatPercent(primaryFindingShare)}</strong>
                      </span>
                    </div>

                    <div className="finding-actions">
                      <button
                        type="button"
                        onClick={() => selectGroup(primaryFinding.label)}
                      >
                        Inspect
                      </button>
                      <button type="button" disabled>
                        Test Hypothesis
                      </button>
                    </div>
                  </article>
                ) : null}

                {(lowValueTarget || suspiciousOperator) ? (
                  <div className="finding-strip">
                    {lowValueTarget ? (
                      <article className="mini-finding">
                        <div className="finding-topline">
                          <span>FINDING #02</span>
                          <strong>LOW-VALUE TARGET</strong>
                        </div>
                        <h3>
                          {lowValueTarget.label} is probably not worth chasing.
                        </h3>
                        <p>
                          It consumes {formatPercent(lowValueTarget.share)} of
                          inference. Even eliminating it entirely can save at
                          most ~{formatPercent(lowValueTarget.share)}.
                        </p>
                        <button
                          type="button"
                          onClick={() => selectGroup(lowValueTarget.label)}
                        >
                          Inspect
                        </button>
                      </article>
                    ) : null}

                    {suspiciousOperator ? (
                      <article className="mini-finding">
                        <div className="finding-topline">
                          <span>FINDING #03</span>
                          <strong>OUTLIER</strong>
                        </div>
                        <h3>
                          {suspiciousOperator.label} is slow for its family.
                        </h3>
                        <p>
                          Its estimated work rate is{' '}
                          {formatPercent(suspiciousOperator.throughputRatio * 100)}
                          of the {familyDisplayName(suspiciousOperator.family)}
                          median. Investigate dispatch, memory, or layout.
                        </p>
                        <button
                          type="button"
                          onClick={() => selectGroup(suspiciousOperator.label)}
                        >
                          Inspect
                        </button>
                      </article>
                    ) : null}
                  </div>
                ) : null}

                <div className="diagnosis-grid">
                  <article className="diagnosis-card diagnosis-card-hotspots">
                    <h4>Hotspots</h4>
                    <ol>
                      {hotspotRows.map((row) => {
                        const share = analysisTotalMs
                          ? (row.timeMs / analysisTotalMs) * 100
                          : 0

                        return (
                        <li key={row.label}>
                          <button
                            className={diagnosisSignalClass(share, 15, 8)}
                            type="button"
                            onClick={() => selectGroup(row.label)}
                          >
                            <span>
                              {row.label}
                              <small>{row.family}</small>
                            </span>
                            <strong>
                              {row.timeMs.toFixed(1)} ms
                              <small>{formatPercent(share)}</small>
                            </strong>
                          </button>
                        </li>
                        )
                      })}
                    </ol>
                    <p>
                      Top {hotspotRows.length} stages ={' '}
                      {formatPercent(hotspotShare * 100)} of inference time
                    </p>
                  </article>

                  <article className="diagnosis-card diagnosis-card-family">
                    <h4>Where Time Goes</h4>
                    <ol>
                      {familyRows.map((row) => {
                        const share = analysisTotalMs
                          ? (row.timeMs / analysisTotalMs) * 100
                          : 0

                        return (
                        <li
                          className={diagnosisSignalClass(share, 40, 20)}
                          key={row.family}
                        >
                          <span>
                            {familyDisplayName(row.family)}
                            {familyContext(row.family) ? (
                              <small>{familyContext(row.family)}</small>
                            ) : null}
                          </span>
                          <strong>{row.timeMs.toFixed(1)} ms</strong>
                          <em>{formatPercent(share)}</em>
                        </li>
                        )
                      })}
                    </ol>
                    {dominantFamily ? (
                      <p>
                        Focus optimization effort on{' '}
                        {familyDisplayName(dominantFamily.family)} (
                        {formatPercent(dominantFamilyShare)}).
                      </p>
                    ) : null}
                  </article>

                  <article className="diagnosis-card diagnosis-card-cost">
                    <h4>Disproportionate Time</h4>
                    <ol>
                      {costRuntimeRows.length ? (
                        costRuntimeRows.map((row, index) => (
                          <li key={row.label}>
                            <button
                              className={index === 0 ? 'signal-warm' : ''}
                              type="button"
                              onClick={() => selectGroup(row.label)}
                            >
                              <span>
                                {row.label}
                                <small>
                                  {formatFlops(row.stats.flops)} /{' '}
                                  {row.timeMs.toFixed(1)} ms
                                </small>
                              </span>
                              <strong>{formatThroughput(row.stats.flops, row.timeMs)}</strong>
                            </button>
                          </li>
                        ))
                      ) : (
                        <li>Run profile to compare estimated work with time.</li>
                      )}
                    </ol>
                    <p>
                      Work rate = estimated FLOPs ÷ measured time. Low rate:
                      investigate dispatch, memory, or layout.
                    </p>
                  </article>

                  <article className="diagnosis-card diagnosis-card-fragmentation">
                    <h4>Tiny-op Swarm</h4>
                    <ol>
                      {smallOpCounts.slice(0, 4).map(([opType, count]) => (
                        <li key={opType}>
                          <span>{opType}</span>
                          <strong>× {count}</strong>
                          <em />
                        </li>
                      ))}
                    </ol>
                    <p>
                      {smallOps.length} small operations ·{' '}
                      {smallOpTimeMs.toFixed(1)} ms ·{' '}
                      {formatPercent(
                        analysisTotalMs
                          ? (smallOpTimeMs / analysisTotalMs) * 100
                          : 0,
                      )}{' '}
                      of inference
                    </p>
                    <p>Potential investigation: operator/kernel fusion.</p>
                  </article>

                  <article className="diagnosis-card diagnosis-card-tax">
                    <h4>Data / Preprocess Tax</h4>
                    <ol>
                      <li
                        className={diagnosisSignalClass(
                          analysisTotalMs
                            ? (dataMovementTimeMs / analysisTotalMs) * 100
                            : 0,
                          10,
                          5,
                        )}
                      >
                        <span>
                          Data movement
                          <small>Transpose / Reshape / Concat</small>
                        </span>
                        <strong>{dataMovementTimeMs.toFixed(1)} ms</strong>
                        <em>
                          {formatPercent(
                            analysisTotalMs
                              ? (dataMovementTimeMs / analysisTotalMs) * 100
                              : 0,
                          )}
                        </em>
                      </li>
                      <li
                        className={diagnosisSignalClass(preprocessShare, 10, 5)}
                      >
                        <span>
                          Preprocessing
                          <small>Sub / Div normalization</small>
                        </span>
                        <strong>
                          {preprocessRow
                            ? `${preprocessRow.timeMs.toFixed(1)} ms`
                            : 'not reported'}
                        </strong>
                        <em>{formatPercent(preprocessShare)}</em>
                      </li>
                    </ol>
                    <p>
                      Data tensors touched: {formatBytes(dataMovementBytes)}.
                      Action: remove layout conversions or fuse preprocessing.
                    </p>
                  </article>

                  <article className="diagnosis-card diagnosis-card-stability">
                    <h4>Stability / Coverage</h4>
                    <ol>
                      <li
                        className={diagnosisSignalClass(
                          instabilityPercent,
                          8,
                          3,
                        )}
                      >
                        <span>
                          Execution instability
                          <small>{MEASURED_RUNS} measured runs</small>
                        </span>
                        <strong>
                          ±{' '}
                          {analysisDeviceRun.totalStdMs?.toFixed(2) ?? '0.00'} ms
                        </strong>
                        <em>{formatPercent(instabilityPercent)}</em>
                      </li>
                      <li>
                        <span>
                          Runtime overhead
                          <small>Unmapped profiler time</small>
                        </span>
                        <strong>
                          {runtimeOverheadRow
                            ? `${runtimeOverheadRow.timeMs.toFixed(1)} ms`
                            : '0.0 ms'}
                        </strong>
                        <em>
                          {formatPercent(
                            runtimeOverheadRow && analysisTotalMs
                              ? (runtimeOverheadRow.timeMs / analysisTotalMs) *
                                  100
                              : 0,
                          )}
                        </em>
                      </li>
                    </ol>
                    <p>
                      Scaling and CPU/GPU comparison need separate benchmark
                      runs.
                    </p>
                  </article>
                </div>
              </section>
            ) : null}
            </section>

            {hasExecutionResults ? (
            <div className="detail-column">
            <aside
              className={`layer-detail ${selectedGroup ? 'is-selected' : ''}`}
              aria-label="Layer detail"
            >
              <div className="detail-preview">
                <img
                  src={featureMapUrl ?? '/sample.jpeg'}
                  alt={featureMapUrl ? `${detailTitle} feature map` : 'Sample input'}
                />
              </div>
              <div className="detail-copy">
                <p className="detail-kicker">
                  {selectedNode
                    ? 'Selected layer'
                    : selectedGroup
                      ? 'Selected group'
                      : 'Initial input'}
                </p>
                <h3>{detailTitle}</h3>
                {inspectionMessage ? (
                  <p className={`detail-note detail-note-${inspectionState}`}>
                    {inspectionMessage}
                  </p>
                ) : null}
              </div>

              <div className="detail-section">
                <h4>Layer name</h4>
                <ul>
                  <li>{detailLayerName}</li>
                </ul>
              </div>

              <div className="detail-section">
                <h4>Input shape</h4>
                <ul>
                  {selectedTensorInfo.inputs.map((input) => (
                    <li key={input.name}>
                      <span>{input.name}</span>
                      <strong>{input.shape}</strong>
                    </li>
                  ))}
                </ul>
              </div>

              <div className="detail-section">
                <h4>Output shape</h4>
                <ul>
                  {selectedTensorInfo.outputs.length ? (
                    selectedTensorInfo.outputs.map((output) => (
                      <li key={output.name}>
                        <span>{output.name}</span>
                        <strong>{output.shape}</strong>
                      </li>
                    ))
                  ) : (
                    <li>Select a layer or execution row.</li>
                  )}
                </ul>
              </div>

              <div className="detail-section">
                <h4>Performance</h4>
                <ul>
                  {selectedReportedTimes.length ? (
                    selectedReportedTimes.flatMap(([deviceId, time]) => {
                      const run = deviceRuns.find(
                        (deviceRun) => deviceRun.device.id === deviceId,
                      )
                      const stdMs = selectedTimeRow?.stds[deviceId]
                      const totalMs = run?.totalMs ?? 0
                      const share = totalMs ? (time / totalMs) * 100 : 0

                      return [
                        <li key={`${deviceId}-time`}>
                          <span>Execution time</span>
                          <strong>
                            {time.toFixed(1)} ms
                            {stdMs !== undefined
                              ? ` (± ${stdMs.toFixed(2)})`
                              : ''}
                          </strong>
                        </li>,
                        <li key={`${deviceId}-share`}>
                          <span>Share of inference</span>
                          <strong>{share.toFixed(1)}%</strong>
                        </li>,
                        <li key={`${deviceId}-backend`}>
                          <span>Backend</span>
                          <strong>{run?.device.label ?? deviceId}</strong>
                        </li>,
                        <li key={`${deviceId}-source`}>
                          <span>Source</span>
                          <strong>ORT Profiler</strong>
                        </li>,
                      ]
                    })
                  ) : selectedTimeRow ? (
                    <>
                      <li>fused into another runtime kernel</li>
                      <li>
                        <span>Source</span>
                        <strong>ORT Profiler</strong>
                      </li>
                    </>
                  ) : (
                    <li>Execute, then select a Gantt row.</li>
                  )}
                </ul>
              </div>

              <div className="detail-section">
                <h4>Operator</h4>
                <ul>
                  <li>
                    <span>Type</span>
                    <strong>
                      {selectedGroup
                        ? Array.from(
                            new Set(selectedGroup.nodes.map((node) => node.opType)),
                          ).join(', ')
                        : 'Input'}
                    </strong>
                  </li>
                  <li>
                    <span>Parameters</span>
                    <strong>
                      {formatInteger(selectedStats.parameters)}
                      {selectedStats.graphConstants ? (
                        <small>
                          + {formatInteger(selectedStats.graphConstants)} graph constants
                        </small>
                      ) : null}
                    </strong>
                  </li>
                  <li>
                    <span>Estimated FLOPs</span>
                    <strong>{formatFlops(selectedStats.flops)}</strong>
                  </li>
                  <li>
                    <span>Input tensor size</span>
                    <strong>{formatBytes(selectedStats.inputBytes)}</strong>
                  </li>
                  <li>
                    <span>Output tensor size</span>
                    <strong>{formatBytes(selectedStats.outputBytes)}</strong>
                  </li>
                  <li>
                    <span>Source</span>
                    <strong>ONNX Graph</strong>
                  </li>
                </ul>
              </div>
            </aside>

          {selectedGroup ? (
            <section className="fusion-report" aria-label="Execution and fusion">
              <div className="fusion-report-header">
                <span>Execution & Fusion</span>
                <strong>{detailTitle}</strong>
              </div>

              <div className="fusion-summary">
                <div>
                  <strong>{selectedGroup.nodes.length}</strong>
                  <span>graph ops</span>
                </div>
                <div>
                  <strong>{fusionRuntimeKernelCount}</strong>
                  <span>runtime kernels</span>
                </div>
                <div>
                  <strong>{fusionFusedOpsCount}</strong>
                  <span>fused ops</span>
                </div>
                <div>
                  <strong>{fusionOpportunityCount}</strong>
                  <span>opportunities</span>
                </div>
              </div>

              <div className="fusion-list">
                {fusionExecutionItems.map((item) => (
                  <article
                    className={`fusion-item fusion-item-${item.status}`}
                    key={item.id}
                  >
                    <div className="fusion-item-topline">
                      <strong>{item.label}</strong>
                      <span>
                        {item.status === 'fused'
                          ? 'FUSED'
                          : item.status === 'opportunity'
                            ? 'OPPORTUNITY'
                            : 'SEPARATE'}
                      </span>
                    </div>
                    <p>{item.paths.join(' + ')}</p>
                    {item.status === 'opportunity' && item.debugTimes ? (
                      <code>{item.debugTimes}</code>
                    ) : null}
                  </article>
                ))}
              </div>
            </section>
          ) : null}

          {graphEditableOpportunityItems.length ? (
            <section className="optimizer-lab" aria-label="Graph optimizer lab">
              <div className="optimizer-lab-header">
                <div>
                  <span>Graph Optimizer Lab</span>
                  <strong>Whole-graph fusion opportunities</strong>
                </div>
                <div className="optimizer-lab-actions">
                  <button
                    type="button"
                    onClick={() => {
                      const allIds = graphEditableOpportunityItems.map(
                        (item) => item.id,
                      )
                      const allStaged = allIds.every((id) =>
                        stagedFusionIds.includes(id),
                      )

                      setStagedFusionIds(allStaged ? [] : allIds)
                      setOptimizerRunState('idle')
                      setOptimizerComparison(null)
                    }}
                    disabled={optimizerRunState === 'running'}
                  >
                    {graphEditableOpportunityItems.length > 0 &&
                    graphEditableOpportunityItems.every((item) =>
                      stagedFusionIds.includes(item.id),
                    )
                      ? 'Clear'
                      : 'Queue All'}
                  </button>
                  <button
                    type="button"
                    onClick={executeOptimizerExperiment}
                    disabled={
                      !stagedFusionIds.length ||
                      optimizerRunState === 'running'
                    }
                  >
                    {optimizerRunState === 'running'
                      ? 'Running'
                      : 'Execute & Compare'}
                  </button>
                </div>
              </div>

              <div className="optimizer-lab-summary">
                <div>
                  <strong>{graphEditableOpportunityItems.length}</strong>
                  <span>graph edits</span>
                </div>
                <div>
                  <strong>{graphFusionFusedCount}</strong>
                  <span>already fused</span>
                </div>
                <div>
                  <strong>{stagedFusionItems.length}</strong>
                  <span>queued</span>
                </div>
              </div>

              {optimizerComparison ? (
                <div className="optimizer-result">
                  <span>
                    {optimizerComparison.error
                      ? 'Experiment failed'
                      : `ORT Runtime Optimizer · ${optimizerComparison.deviceLabel}`}
                  </span>
                  <strong>
                    {optimizerComparison.error
                      ? optimizerComparison.error
                      : `${optimizerComparison.baselineTotalMs.toFixed(1)} ms → ${optimizerComparison.variantTotalMs?.toFixed(1)} ms`}
                  </strong>
                  {!optimizerComparison.error &&
                  optimizerComparison.variantTotalMs !== undefined ? (
                    <em>
                      {Math.abs(
                        ((optimizerComparison.baselineTotalMs -
                          optimizerComparison.variantTotalMs) /
                          optimizerComparison.baselineTotalMs) *
                          100,
                      ).toFixed(1)}
                      %{' '}
                      {optimizerComparison.variantTotalMs <=
                      optimizerComparison.baselineTotalMs
                        ? 'improvement'
                        : 'regression'}{' '}
                      · {optimizerComparison.stagedCount} queued
                    </em>
                  ) : null}
                </div>
              ) : null}

              {optimizerProgress ? (
                <div className="benchmark-progress optimizer-progress">
                  <div>
                    <span>{optimizerProgress.label}</span>
                    <strong>
                      {optimizerProgress.current}/{optimizerProgress.total}
                    </strong>
                  </div>
                  <span className="progress-track">
                    <span
                      className="progress-fill"
                      style={{
                        width: `${Math.min(
                          100,
                          (optimizerProgress.current / optimizerProgress.total) *
                            100,
                        )}%`,
                      }}
                    />
                  </span>
                </div>
              ) : null}

              <div className="optimizer-opportunity-list">
                {graphEditableOpportunityItems.map((item) => {
                  const isStaged = stagedFusionIds.includes(item.id)

                  return (
                    <article
                      className={isStaged ? 'is-staged' : ''}
                      key={item.id}
                    >
                      <div>
                        <span>{item.groupLabel ?? 'Graph'}</span>
                        <strong>{item.label}</strong>
                        <p>{item.paths.join(' + ')}</p>
                        {item.debugTimes ? <code>{item.debugTimes}</code> : null}
                      </div>
                      <button
                        type="button"
                        disabled={optimizerRunState === 'running'}
                        onClick={() =>
                          setStagedFusionIds((ids) => {
                            setOptimizerRunState('idle')
                            setOptimizerComparison(null)

                            return ids.includes(item.id)
                              ? ids.filter((id) => id !== item.id)
                              : [...ids, item.id]
                          })
                        }
                      >
                        {isStaged ? 'Queued' : 'Queue'}
                      </button>
                    </article>
                  )
                })}
              </div>

              {optimizerSteps.length ? (
                <section
                  className="optimizer-run-log"
                  aria-label="Graph editor execution log"
                >
                  <div className="optimizer-run-log-header">
                    <span>Graph Editor Execution</span>
                    <strong>
                      {optimizerRunState === 'running'
                        ? 'Running'
                        : optimizerRunState === 'complete'
                          ? 'Complete'
                          : optimizerRunState === 'error'
                            ? 'Error'
                            : 'Queued'}
                    </strong>
                  </div>
                  <div className="optimizer-run-rows">
                    {optimizerSteps.map((step, index) => (
                      <div
                        className={`optimizer-run-row optimizer-run-row-${step.status}`}
                        key={step.id}
                      >
                        <span>{index + 1}</span>
                        <strong>{step.label}</strong>
                        <em>{step.status}</em>
                      </div>
                    ))}
                  </div>
                </section>
              ) : null}
            </section>
          ) : hasExecutionResults ? (
            <section className="optimizer-lab optimizer-lab-empty">
              <div className="optimizer-lab-header">
                <div>
                  <span>Graph Optimizer Lab</span>
                  <strong>No editable graph patterns found</strong>
                </div>
              </div>
            </section>
          ) : null}
            </div>
            ) : null}
          </div>
          </div>
        </div>
        ) : null}
      </section>
    </main>
  )
}

export default App
