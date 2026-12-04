/**
 * The part of an ONNX model an actuator graph uses, read from its protobuf bytes: the
 * graph's nodes, their attributes, its constant tensors, and its inputs and outputs with
 * the types and shapes they declare.
 *
 * Written against the protobuf wire format rather than a generated decoder, since the
 * graph is small and a document may come from anyone: every length is checked against
 * the bytes it claims, and a model past `LIMITS` is refused before it is walked.
 */

/** ONNX's `TensorProto.DataType` values this reader keeps. */
export const DATA_TYPE = { FLOAT: 1, INT32: 6, INT64: 7, BOOL: 9 } as const;

/**
 * What a graph may hold: `bytes`, `nodes` and each tensor's `dims` and `tensorElements`
 * checked as it is read, and `graphElements`, the values of all its tensors together, as
 * `evaluator.ts` compiles it. `compile/actuator.py`'s `LIMITS`, held to these.
 */
export const LIMITS = {
  bytes: 1 << 22,
  nodes: 4096,
  dims: 8,
  tensorElements: 1 << 18,
  graphElements: 1 << 20,
} as const;

export interface OnnxTensor {
  name: string;
  dims: number[];
  dataType: number;
  /**
   * A float tensor's values, a bool one's as 0 and 1, or an integer one's, each past
   * 2^53 held at it: the slices that run to an axis's end name 2^63 - 1.
   */
  values: Float32Array | Float64Array;
}

/** A graph input or output: its name, and the type and shape it declares, if any. */
export interface OnnxValueInfo {
  name: string;
  /** `TensorProto.DataType`, 0 when not declared. */
  dataType: number;
  /** Null when not declared, or not fixed. */
  dims: number[] | null;
}

export type OnnxAttribute =
  | { kind: 'float'; value: number }
  | { kind: 'int'; value: number }
  | { kind: 'floats'; value: number[] }
  | { kind: 'ints'; value: number[] }
  | { kind: 'string'; value: string }
  | { kind: 'tensor'; value: OnnxTensor }
  | { kind: 'other' };

export interface OnnxNode {
  opType: string;
  domain: string;
  inputs: string[];
  outputs: string[];
  attributes: Map<string, OnnxAttribute>;
}

export interface OnnxGraph {
  nodes: OnnxNode[];
  initializers: Map<string, OnnxTensor>;
  inputs: OnnxValueInfo[];
  outputs: OnnxValueInfo[];
  /** The default domain's opset, 0 when the model declares none. */
  opset: number;
}

const WIRE = { VARINT: 0, FIXED64: 1, LENGTH: 2, FIXED32: 5 } as const;
const utf8 = new TextDecoder('utf-8', { fatal: true });

class Reader {
  private pos: number;

  constructor(
    private readonly bytes: Uint8Array,
    private readonly start = 0,
    private readonly end = bytes.length,
  ) {
    this.pos = start;
  }

  get done(): boolean {
    return this.pos >= this.end;
  }

  varint(): number {
    let value = 0;
    let scale = 1;
    for (let i = 0; i < 10; i++) {
      if (this.pos >= this.end) throw new Error('ONNX graph ends inside a number.');
      const byte = this.bytes[this.pos++];
      value += (byte & 0x7f) * scale;
      if (byte < 0x80) {
        if (!Number.isSafeInteger(value)) throw new Error('ONNX graph holds a number past 2^53.');
        return value;
      }
      scale *= 128;
    }
    throw new Error('ONNX graph holds a malformed number.');
  }

  /**
   * A signed int64, as ONNX writes dims and int attributes: a negative one in ten bytes.
   * One past 2^53 is refused, or with *saturate* held at it.
   */
  int64(saturate = false): number {
    let value = 0n;
    for (let shift = 0n; shift < 70n; shift += 7n) {
      if (this.pos >= this.end) throw new Error('ONNX graph ends inside a number.');
      const byte = this.bytes[this.pos++];
      value |= BigInt(byte & 0x7f) << shift;
      if (byte < 0x80) return safeInteger(BigInt.asIntN(64, value), saturate);
    }
    throw new Error('ONNX graph holds a malformed number.');
  }

  fixed32(): number {
    const view = this.view(4);
    return view.getFloat32(0, true);
  }

  /** The next length-delimited field's bytes, as a reader over them. */
  sub(): Reader {
    const length = this.varint();
    if (length > this.end - this.pos) throw new Error('ONNX graph names more bytes than it holds.');
    const reader = new Reader(this.bytes, this.pos, this.pos + length);
    this.pos += length;
    return reader;
  }

  string(): string {
    const sub = this.sub();
    return utf8.decode(this.bytes.subarray(sub.start, sub.end));
  }

  rest(): Uint8Array {
    return this.bytes.subarray(this.start, this.end);
  }

  skip(wire: number): void {
    if (wire === WIRE.VARINT) this.varint();
    else if (wire === WIRE.FIXED64) this.view(8);
    else if (wire === WIRE.LENGTH) this.sub();
    else if (wire === WIRE.FIXED32) this.view(4);
    else throw new Error(`ONNX graph holds a field of wire type ${wire}, which no ONNX writer uses.`);
  }

  tag(): { field: number; wire: number } {
    const key = this.varint();
    return { field: Math.floor(key / 8), wire: key % 8 };
  }

  private view(length: number): DataView {
    if (length > this.end - this.pos) throw new Error('ONNX graph ends inside a value.');
    const view = new DataView(this.bytes.buffer, this.bytes.byteOffset + this.pos, length);
    this.pos += length;
    return view;
  }
}

function safeInteger(value: bigint, saturate: boolean): number {
  const limit = BigInt(Number.MAX_SAFE_INTEGER);
  if (value >= -limit && value <= limit) return Number(value);
  if (!saturate) throw new Error('ONNX graph holds a number past 2^53.');
  return value > 0n ? Number.MAX_SAFE_INTEGER : -Number.MAX_SAFE_INTEGER;
}

/** A repeated scalar field, packed or one value per tag. */
function repeated(reader: Reader, wire: number, read: (r: Reader) => number, into: number[]): void {
  if (wire !== WIRE.LENGTH) {
    into.push(read(reader));
    return;
  }
  const packed = reader.sub();
  while (!packed.done) into.push(read(packed));
}

function readTensor(reader: Reader): OnnxTensor {
  let name = '';
  const dims: number[] = [];
  let dataType = 0;
  const floats: number[] = [];
  const int32s: number[] = [];
  const int64s: number[] = [];
  let raw: Uint8Array | null = null;
  while (!reader.done) {
    const { field, wire } = reader.tag();
    if (field === 1) repeated(reader, wire, (r) => r.int64(), dims);
    else if (field === 2) dataType = reader.varint();
    else if (field === 4) repeated(reader, wire, (r) => r.fixed32(), floats);
    else if (field === 5) repeated(reader, wire, (r) => r.int64(), int32s);
    else if (field === 7) repeated(reader, wire, (r) => r.int64(true), int64s);
    else if (field === 8) name = reader.string();
    else if (field === 9) raw = reader.sub().rest();
    else if (field === 13 || field === 14) throw new Error('ONNX graph keeps a tensor outside the file.');
    else reader.skip(wire);
  }
  const count = elementCount(dims, 'a tensor');
  const wrongSize = () => new Error(`ONNX graph holds a tensor "${name}" of the wrong size.`);
  if (dataType === DATA_TYPE.FLOAT) {
    const values = new Float32Array(count);
    if (raw) {
      if (raw.length !== count * 4) throw wrongSize();
      const view = new DataView(raw.buffer, raw.byteOffset, raw.length);
      for (let i = 0; i < count; i++) values[i] = view.getFloat32(4 * i, true);
    } else {
      if (floats.length !== count) throw wrongSize();
      values.set(floats);
    }
    return { name, dims, dataType, values };
  }
  if (dataType === DATA_TYPE.BOOL) {
    const values = new Float32Array(count);
    const source = raw ?? int32s;
    if (source.length !== count) throw wrongSize();
    for (let i = 0; i < count; i++) values[i] = source[i] ? 1 : 0;
    return { name, dims, dataType, values };
  }
  if (dataType === DATA_TYPE.INT64 || dataType === DATA_TYPE.INT32) {
    const values = new Float64Array(count);
    const bytes = dataType === DATA_TYPE.INT64 ? 8 : 4;
    if (raw) {
      if (raw.length !== count * bytes) throw wrongSize();
      const view = new DataView(raw.buffer, raw.byteOffset, raw.length);
      for (let i = 0; i < count; i++) {
        values[i] = bytes === 8 ? safeInteger(view.getBigInt64(8 * i, true), true) : view.getInt32(4 * i, true);
      }
    } else {
      const source = dataType === DATA_TYPE.INT64 ? int64s : int32s;
      if (source.length !== count) throw wrongSize();
      values.set(source);
    }
    return { name, dims, dataType, values };
  }
  throw new Error(`ONNX graph holds a tensor of data type ${dataType}; actuator graphs use float, bool and integers.`);
}

/** The values a tensor of *dims* holds, refused past `LIMITS`. */
function elementCount(dims: number[], what: string): number {
  if (dims.length > LIMITS.dims || dims.some((d) => !Number.isInteger(d) || d < 0)) {
    throw new Error(`ONNX graph holds ${what} of shape [${dims.join(', ')}].`);
  }
  const count = dims.reduce((a, b) => a * b, 1);
  if (count > LIMITS.tensorElements) throw new Error(`ONNX graph holds ${what} of ${count} values.`);
  return count;
}

function readAttribute(reader: Reader): [string, OnnxAttribute] {
  let name = '';
  let type = 0;
  let f: number | undefined;
  let i: number | undefined;
  let tensor: OnnxTensor | undefined;
  let text: string | undefined;
  const floats: number[] = [];
  const ints: number[] = [];
  while (!reader.done) {
    const { field, wire } = reader.tag();
    if (field === 1) name = reader.string();
    else if (field === 2) f = reader.fixed32();
    else if (field === 3) i = reader.int64();
    else if (field === 4) text = reader.string();
    else if (field === 5) tensor = readTensor(reader.sub());
    else if (field === 7) repeated(reader, wire, (r) => r.fixed32(), floats);
    else if (field === 8) repeated(reader, wire, (r) => r.int64(), ints);
    else if (field === 20) type = reader.varint();
    else reader.skip(wire);
  }
  // AttributeProto.AttributeType: FLOAT 1, INT 2, STRING 3, TENSOR 4, FLOATS 6, INTS 7.
  if (type === 1 && f !== undefined) return [name, { kind: 'float', value: f }];
  if (type === 2 && i !== undefined) return [name, { kind: 'int', value: i }];
  if (type === 3 && text !== undefined) return [name, { kind: 'string', value: text }];
  if (type === 4 && tensor) return [name, { kind: 'tensor', value: tensor }];
  if (type === 6) return [name, { kind: 'floats', value: floats }];
  if (type === 7) return [name, { kind: 'ints', value: ints }];
  return [name, { kind: 'other' }];
}

function readNode(reader: Reader): OnnxNode {
  const node: OnnxNode = { opType: '', domain: '', inputs: [], outputs: [], attributes: new Map() };
  while (!reader.done) {
    const { field, wire } = reader.tag();
    if (field === 1) node.inputs.push(reader.string());
    else if (field === 2) node.outputs.push(reader.string());
    else if (field === 4) node.opType = reader.string();
    else if (field === 7) node.domain = reader.string();
    else if (field === 5) {
      const [name, attribute] = readAttribute(reader.sub());
      node.attributes.set(name, attribute);
    } else reader.skip(wire);
  }
  return node;
}

/** `ValueInfoProto`: its name, and from its `TypeProto.Tensor` the type and fixed shape. */
function readValueInfo(reader: Reader): OnnxValueInfo {
  const info: OnnxValueInfo = { name: '', dataType: 0, dims: null };
  while (!reader.done) {
    const { field, wire } = reader.tag();
    if (field === 1) info.name = reader.string();
    else if (field === 2) {
      const type = reader.sub();
      while (!type.done) {
        const tag = type.tag();
        if (tag.field === 1) readTensorType(type.sub(), info);
        else type.skip(tag.wire);
      }
    } else reader.skip(wire);
  }
  return info;
}

function readTensorType(reader: Reader, info: OnnxValueInfo): void {
  while (!reader.done) {
    const { field, wire } = reader.tag();
    if (field === 1) info.dataType = reader.varint();
    else if (field === 2) {
      // TensorShapeProto: repeated Dimension, each a dim_value (1) or a dim_param (2).
      const shape = reader.sub();
      const dims: number[] = [];
      let fixed = true;
      while (!shape.done) {
        const tag = shape.tag();
        if (tag.field !== 1) {
          shape.skip(tag.wire);
          continue;
        }
        const dim = shape.sub();
        let value: number | null = null;
        while (!dim.done) {
          const d = dim.tag();
          if (d.field === 1) value = dim.int64();
          else dim.skip(d.wire);
        }
        if (value === null) fixed = false;
        else dims.push(value);
      }
      if (fixed) {
        elementCount(dims, `an input or output "${info.name}"`);
        info.dims = dims;
      }
    } else reader.skip(wire);
  }
}

function readGraph(reader: Reader, opset: number): OnnxGraph {
  const graph: OnnxGraph = { nodes: [], initializers: new Map(), inputs: [], outputs: [], opset };
  while (!reader.done) {
    const { field, wire } = reader.tag();
    if (field === 1) {
      graph.nodes.push(readNode(reader.sub()));
      if (graph.nodes.length > LIMITS.nodes) throw new Error(`ONNX graph holds over ${LIMITS.nodes} nodes.`);
    } else if (field === 5) {
      const tensor = readTensor(reader.sub());
      graph.initializers.set(tensor.name, tensor);
    } else if (field === 11) graph.inputs.push(readValueInfo(reader.sub()));
    else if (field === 12) graph.outputs.push(readValueInfo(reader.sub()));
    else if (field === 15) throw new Error('ONNX graph holds a sparse initializer.');
    else reader.skip(wire);
  }
  // An initializer may be listed among the inputs too (IR < 4): it is a constant.
  graph.inputs = graph.inputs.filter((input) => !graph.initializers.has(input.name));
  return graph;
}

/** The graph of the ONNX model in *bytes*. */
export function readOnnxGraph(bytes: ArrayBuffer | Uint8Array): OnnxGraph {
  const data = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (data.length > LIMITS.bytes) throw new Error(`ONNX graph is ${data.length} bytes, over ${LIMITS.bytes}.`);
  const reader = new Reader(data);
  let graph: Reader | null = null;
  let opset = 0;
  while (!reader.done) {
    const { field, wire } = reader.tag();
    if (field === 7) graph = reader.sub();
    else if (field === 8) {
      // OperatorSetIdProto: domain 1, version 2.
      const entry = reader.sub();
      let domain = '';
      let version = 0;
      while (!entry.done) {
        const tag = entry.tag();
        if (tag.field === 1) domain = entry.string();
        else if (tag.field === 2) version = entry.int64();
        else entry.skip(tag.wire);
      }
      if (domain === '' || domain === 'ai.onnx') opset = version;
    } else reader.skip(wire);
  }
  if (!graph) throw new Error('ONNX model holds no graph.');
  return readGraph(graph, opset);
}
