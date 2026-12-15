/**
 * An actuator's traced torque law, run synchronously every physics substep.
 *
 * ONNX Runtime Web answers with a Promise, which has no place in the substep loop, so the
 * law runs here instead: compiled once into steps over preallocated arrays, so a run
 * allocates nothing. Every tensor's shape is fixed when the graph is compiled: the
 * evaluator runs elementwise operators with ONNX's broadcasting, a network's dense layers
 * and activations, and the operators that move values between shapes, reading integers
 * only as the constant shapes, axes and indices `PARAMETER_INPUTS` names. Values are
 * float32 as ONNX's are, each step's result rounded to float32; a bool is 0 or 1.
 *
 * A law that keeps a history (mjlab's learned actuator) carries it as state: the graph
 * reads `prev_<name>` and writes `next_<name>` for each of the entry's `state_fields`,
 * and each run hands the one to the other, until `resetState` returns it to its start.
 */

import { DATA_TYPE, LIMITS, readOnnxGraph, type OnnxAttribute, type OnnxGraph, type OnnxNode, type OnnxTensor } from './onnx';

/** What a law reads per joint, in mjlab's `ActuatorCmd` order, and what it writes. */
export const ACTUATOR_INPUTS = ['pos', 'vel', 'pos_target', 'vel_target', 'effort_target'] as const;
export type ActuatorInput = (typeof ACTUATOR_INPUTS)[number];
export const ACTUATOR_OUTPUT = 'torque';

/** One value a law carries between runs: an entry's `state_fields` item. */
export interface ActuatorStateField {
  name: string;
  shape: number[];
  dtype?: string;
  /** Its value as an episode starts; zeros when absent. */
  init?: number[];
}

/** An elementwise function, its node's attributes read once, as the graph compiles. */
type Unary = (attributes: Attributes) => (x: number) => number;
type Binary = (a: number, b: number) => number;

/** A node's attributes, read by name with ONNX's default. */
class Attributes {
  constructor(private readonly map: Map<string, OnnxAttribute>) {}

  number(name: string, fallback: number): number {
    const attribute = this.map.get(name);
    return attribute?.kind === 'float' || attribute?.kind === 'int' ? attribute.value : fallback;
  }

  ints(name: string): number[] | null {
    const attribute = this.map.get(name);
    return attribute?.kind === 'ints' ? attribute.value : null;
  }

  string(name: string, fallback: string): string {
    const attribute = this.map.get(name);
    return attribute?.kind === 'string' ? attribute.value : fallback;
  }
}

const SELU_ALPHA = 1.6732632423543772848170429916717;
const SELU_GAMMA = 1.0507009873554804934193349852946;

const UNARY: Record<string, Unary> = {
  Abs: () => Math.abs,
  Celu: (at) => {
    const alpha = at.number('alpha', 1);
    return (x) => Math.max(0, x) + Math.min(0, alpha * Math.expm1(x / alpha));
  },
  Elu: (at) => {
    const alpha = at.number('alpha', 1);
    return (x) => (x < 0 ? alpha * Math.expm1(x) : x);
  },
  Exp: () => Math.exp,
  HardSigmoid: (at) => {
    const [alpha, beta] = [at.number('alpha', 0.2), at.number('beta', 0.5)];
    return (x) => Math.max(0, Math.min(1, alpha * x + beta));
  },
  HardSwish: () => (x) => x * Math.max(0, Math.min(1, x / 6 + 0.5)),
  LeakyRelu: (at) => {
    const alpha = at.number('alpha', 0.01);
    return (x) => (x < 0 ? alpha * x : x);
  },
  Neg: () => (x) => -x,
  Not: () => (x) => (x !== 0 ? 0 : 1),
  Relu: () => (x) => (x < 0 ? 0 : x),
  Selu: (at) => {
    const [alpha, gamma] = [at.number('alpha', SELU_ALPHA), at.number('gamma', SELU_GAMMA)];
    return (x) => (x > 0 ? gamma * x : gamma * alpha * Math.expm1(x));
  },
  // Both in the form that cannot overflow: mjlab's torch does not, past 88.
  Sigmoid: () => (x) => (x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x))),
  Sign: () => (x) => (x > 0 ? 1 : x < 0 ? -1 : x === 0 ? 0 : NaN),
  Softplus: () => (x) => (x > 0 ? x + Math.log1p(Math.exp(-x)) : Math.log1p(Math.exp(x))),
  Softsign: () => (x) => x / (1 + Math.abs(x)),
  Sqrt: () => Math.sqrt,
  Tanh: () => Math.tanh,
};

const BINARY: Record<string, Binary> = {
  Add: (a, b) => a + b,
  And: (a, b) => (a !== 0 && b !== 0 ? 1 : 0),
  Div: (a, b) => a / b,
  Equal: (a, b) => (a === b ? 1 : 0),
  Greater: (a, b) => (a > b ? 1 : 0),
  GreaterOrEqual: (a, b) => (a >= b ? 1 : 0),
  Less: (a, b) => (a < b ? 1 : 0),
  LessOrEqual: (a, b) => (a <= b ? 1 : 0),
  Mul: (a, b) => a * b,
  Or: (a, b) => (a !== 0 || b !== 0 ? 1 : 0),
  Pow: Math.pow,
  Sub: (a, b) => a - b,
};

const VARIADIC: Record<string, Binary> = { Max: Math.max, Min: Math.min };

/** Operators whose output is their input's values under another shape: no step runs. */
const VIEWS = new Set(['Flatten', 'Identity', 'Reshape', 'Squeeze', 'Unsqueeze']);

/** Operators that move values: each output value is one input value, found once. */
const MOVES = new Set(['Concat', 'Expand', 'Gather', 'Slice', 'Transpose']);

/** The operators this evaluator runs: `compile/actuator.py`'s `SUPPORTED_OPS`. */
export const SUPPORTED_OPS: ReadonlySet<string> = new Set([
  ...Object.keys(UNARY),
  ...Object.keys(BINARY),
  ...Object.keys(VARIADIC),
  ...VIEWS,
  ...MOVES,
  'Cast',
  'Clip',
  'Constant',
  'Gemm',
  'MatMul',
  'ScatterND',
  'Where',
]);

/**
 * Per operator, the inputs read once, as the graph compiles, as integer constants: the
 * shapes, axes and indices that fix what moves where. `compile/actuator.py`'s
 * `PARAMETER_INPUTS`.
 */
export const PARAMETER_INPUTS: Readonly<Record<string, readonly number[]>> = {
  Expand: [1],
  Gather: [1],
  Reshape: [1],
  ScatterND: [1],
  Slice: [1, 2, 3, 4],
  Squeeze: [1],
  Unsqueeze: [1],
};

/** A float or bool tensor the graph reads or computes. */
interface Tensor {
  data: Float32Array;
  shape: readonly number[];
}

/** An integer constant, read as a parameter. */
interface Ints {
  ints: Float64Array;
  shape: readonly number[];
}

type Value = { kind: 'tensor'; tensor: Tensor } | { kind: 'ints'; ints: Ints };

type Step = () => void;

/** For each value of an output, the index of the value an input of another shape gives it. */
type Index = Int32Array | null;

/** A state field's buffers: what the graph reads, a copy of what it wrote, and the start. */
interface Carry {
  prev: Float32Array;
  next: Float32Array;
  written: Float32Array;
  init: Float32Array;
}

export class ActuatorGraph {
  /** Fill these before `run`, one value per joint in the law's column order. */
  readonly inputs: Record<ActuatorInput, Float32Array>;
  /** The torque per joint, rewritten by each `run`. */
  readonly output: Float32Array;

  /** Built by `fromOnnx`. */
  constructor(
    inputs: Record<ActuatorInput, Float32Array>,
    output: Float32Array,
    private readonly steps: readonly Step[],
    private readonly result: Float32Array,
    private readonly carries: readonly Carry[] = [],
  ) {
    this.inputs = inputs;
    this.output = output;
  }

  /**
   * Compile the law in *bytes* over *width* joints, carrying *state* between runs;
   * *label* names it in an error.
   */
  static fromOnnx(
    bytes: ArrayBuffer | Uint8Array,
    width: number,
    label: string,
    state: readonly ActuatorStateField[] = [],
  ): ActuatorGraph {
    let graph: OnnxGraph;
    try {
      graph = readOnnxGraph(bytes);
    } catch (error) {
      throw new Error(`Actuator "${label}": ${error instanceof Error ? error.message : String(error)}`);
    }
    return compile(graph, width, label, state);
  }

  /** Whether the law carries state from run to run. */
  get keepsState(): boolean {
    return this.carries.length > 0;
  }

  /** The law on the inputs, its state carried on to the next run. */
  run(): Float32Array {
    for (const step of this.steps) step();
    if (this.result.length === 1) this.output.fill(this.result[0]);
    else this.output.set(this.result);
    // Every next state copied out before any is written back: one may read another's.
    for (const carry of this.carries) carry.written.set(carry.next);
    for (const carry of this.carries) carry.prev.set(carry.written);
    return this.output;
  }

  /** Every state field back to its value at an episode's start. */
  resetState(): void {
    for (const carry of this.carries) carry.prev.set(carry.init);
  }
}

function size(shape: readonly number[]): number {
  return shape.reduce((a, b) => a * b, 1);
}

function sameShape(a: readonly number[], b: readonly number[]): boolean {
  return a.length === b.length && a.every((d, i) => d === b[i]);
}

function stridesOf(shape: readonly number[]): number[] {
  const strides = new Array<number>(shape.length);
  let stride = 1;
  for (let i = shape.length - 1; i >= 0; i--) {
    strides[i] = stride;
    stride *= shape[i];
  }
  return strides;
}

/** The index of each value of *out* in a tensor of *shape* read as *out*'s, through *map*. */
function indexOver(out: readonly number[], map: (coords: number[]) => number): Int32Array {
  const index = new Int32Array(size(out));
  const coords = new Array<number>(out.length).fill(0);
  for (let i = 0; i < index.length; i++) {
    index[i] = map(coords);
    for (let axis = out.length - 1; axis >= 0; axis--) {
      if (++coords[axis] < out[axis]) break;
      coords[axis] = 0;
    }
  }
  return index;
}

function compile(graph: OnnxGraph, width: number, label: string, state: readonly ActuatorStateField[]): ActuatorGraph {
  const fail = (why: string) => new Error(`Actuator "${label}": ${why}`);
  if (!Number.isInteger(width) || width < 1) throw fail(`it drives ${width} joints.`);

  /** Refuse a tensor past `LIMITS`, before anything of its size is allocated. */
  const fits = (shape: readonly number[], what: string): void => {
    if (shape.length > LIMITS.dims) throw fail(`${what} has ${shape.length} dimensions, over ${LIMITS.dims}.`);
    const count = size(shape);
    if (count > LIMITS.tensorElements) throw fail(`${what} holds ${count} values, over ${LIMITS.tensorElements}.`);
  };
  let held = 0;
  const hold = (shape: readonly number[], what: string): void => {
    fits(shape, what);
    held += size(shape);
    if (held > LIMITS.graphElements) throw fail(`its tensors hold over ${LIMITS.graphElements} values.`);
  };

  const inputs = Object.fromEntries(ACTUATOR_INPUTS.map((name) => [name, new Float32Array(width)])) as Record<
    ActuatorInput,
    Float32Array
  >;
  const fields = new Map(state.map((field) => [field.name, field]));
  const carriesByName = new Map<string, Carry>();
  const values = new Map<string, Value>();
  const setValue = (name: string, value: Value) => {
    if (values.has(name)) throw fail(`its graph writes "${name}" twice.`);
    values.set(name, value);
  };

  for (const input of graph.inputs) {
    if (input.dataType !== 0 && input.dataType !== DATA_TYPE.FLOAT) {
      throw fail(`its graph reads "${input.name}" as data type ${input.dataType}, where it feeds floats.`);
    }
    const field = input.name.startsWith('prev_') ? fields.get(input.name.slice('prev_'.length)) : undefined;
    let tensor: Tensor;
    if ((ACTUATOR_INPUTS as readonly string[]).includes(input.name)) {
      const shape = input.dims ?? [1, width];
      if (size(shape) !== width) {
        throw fail(`its graph reads "${input.name}" of shape [${shape.join(', ')}], where it feeds one value per joint (${width}).`);
      }
      tensor = { data: inputs[input.name as ActuatorInput], shape };
    } else if (field) {
      if (input.dims && !sameShape(input.dims, field.shape)) {
        throw fail(`its graph reads "${input.name}" of shape [${input.dims.join(', ')}], where its state is [${field.shape.join(', ')}].`);
      }
      tensor = { data: carry(field).prev, shape: field.shape };
    } else {
      const carried = state.map((f) => `prev_${f.name}`);
      throw fail(`its graph reads "${input.name}", which is none of ${[...ACTUATOR_INPUTS, ...carried].join(', ')}.`);
    }
    hold(tensor.shape, `input "${input.name}"`);
    setValue(input.name, { kind: 'tensor', tensor });
  }

  function carry(field: ActuatorStateField): Carry {
    let found = carriesByName.get(field.name);
    if (found) return found;
    const count = size(field.shape);
    if (!field.shape.every((d) => Number.isInteger(d) && d >= 0) || count > LIMITS.tensorElements) {
      throw fail(`its state "${field.name}" has shape [${field.shape.join(', ')}].`);
    }
    if (field.dtype !== undefined && field.dtype !== 'float32') {
      throw fail(`its state "${field.name}" holds ${field.dtype} values, where it carries float32 only.`);
    }
    const init = new Float32Array(count);
    if (field.init) {
      if (field.init.length !== count) throw fail(`its state "${field.name}" starts at ${field.init.length} values, not ${count}.`);
      init.set(field.init.map(Number));
    }
    found = { prev: Float32Array.from(init), next: init, written: new Float32Array(count), init };
    carriesByName.set(field.name, found);
    return found;
  }

  const constant = (tensor: OnnxTensor, name: string, what: string): Value => {
    hold(tensor.dims, what);
    return tensor.values instanceof Float64Array
      ? { kind: 'ints', ints: { ints: tensor.values, shape: tensor.dims } }
      : { kind: 'tensor', tensor: { data: tensor.values, shape: tensor.dims } };
  };
  for (const [name, tensor] of graph.initializers) setValue(name, constant(tensor, name, `initializer "${name}"`));

  const steps: Step[] = [];
  for (const node of graph.nodes) {
    const op = node.opType;
    if (node.domain !== '' && node.domain !== 'ai.onnx') throw fail(`its graph uses operator domain "${node.domain}".`);
    if (!SUPPORTED_OPS.has(op)) {
      throw fail(
        `its graph uses ${op}, which an actuator law may not: it runs elementwise operators, dense layers and the reshapes between them.`,
      );
    }
    if (node.outputs.length !== 1 || !node.outputs[0]) throw fail(`its ${op} node has ${node.outputs.length} outputs.`);
    const output = node.outputs[0];
    if (op === 'Constant') {
      setValue(output, constant(constantTensor(node, fail), output, 'a Constant'));
      continue;
    }
    const parameters = PARAMETER_INPUTS[op] ?? [];
    const args: Array<Tensor | null> = [];
    const params: Array<Ints | null> = [];
    node.inputs.forEach((name, i) => {
      if (name === '') {
        args.push(null);
        params.push(null);
        return;
      }
      const value = values.get(name);
      if (!value) throw fail(`its ${op} node reads "${name}" before anything writes it.`);
      if (parameters.includes(i)) {
        if (value.kind !== 'ints') throw fail(`its ${op} node reads "${name}" as a shape, axes or indices, which only a constant of integers may be.`);
        args.push(null);
        params.push(value.ints);
      } else {
        if (value.kind !== 'tensor') throw fail(`its ${op} node reads integers "${name}" as values, where it computes floats and bools.`);
        args.push(value.tensor);
        params.push(null);
      }
    });
    const built = build(node, args, params, fail, (shape) => fits(shape, `"${output}"`));
    hold(built.tensor.shape, `"${output}"`);
    if (built.step) steps.push(built.step);
    setValue(output, { kind: 'tensor', tensor: built.tensor });
  }

  const outputs = graph.outputs.map((o) => o.name);
  const expected = [ACTUATOR_OUTPUT, ...state.map((f) => `next_${f.name}`)];
  if (outputs.length !== expected.length || expected.some((name) => !outputs.includes(name))) {
    throw fail(`its graph writes ${JSON.stringify(outputs)}, not ${JSON.stringify(expected)}.`);
  }
  const written = (name: string): Tensor => {
    const value = values.get(name);
    if (!value) throw fail(`its graph never writes "${name}".`);
    if (value.kind !== 'tensor') throw fail(`its graph writes integers as "${name}".`);
    return value.tensor;
  };
  const torque = written(ACTUATOR_OUTPUT);
  const count = torque.data.length;
  if (count !== 1 && !(count === width && torque.shape[torque.shape.length - 1] === width)) {
    throw fail(`its torque has shape [${torque.shape.join(', ')}], neither one value per joint (${width}) nor one for all.`);
  }
  const carries = state.map((field) => {
    const found = carry(field);
    const next = written(`next_${field.name}`);
    if (!sameShape(next.shape, field.shape)) {
      throw fail(`its graph writes "next_${field.name}" of shape [${next.shape.join(', ')}], where its state is [${field.shape.join(', ')}].`);
    }
    found.next = next.data;
    return found;
  });
  return new ActuatorGraph(inputs, new Float32Array(width), steps, torque.data, carries);
}

function constantTensor(node: OnnxNode, fail: (why: string) => Error): OnnxTensor {
  const at = node.attributes;
  const value = at.get('value');
  if (value?.kind === 'tensor') return value.value;
  const float = at.get('value_float');
  if (float?.kind === 'float') return { name: '', dims: [], dataType: DATA_TYPE.FLOAT, values: Float32Array.of(float.value) };
  const floats = at.get('value_floats');
  if (floats?.kind === 'floats') {
    return { name: '', dims: [floats.value.length], dataType: DATA_TYPE.FLOAT, values: Float32Array.from(floats.value) };
  }
  const int = at.get('value_int');
  if (int?.kind === 'int') return { name: '', dims: [], dataType: DATA_TYPE.INT64, values: Float64Array.of(int.value) };
  const ints = at.get('value_ints');
  if (ints?.kind === 'ints') {
    return { name: '', dims: [ints.value.length], dataType: DATA_TYPE.INT64, values: Float64Array.from(ints.value) };
  }
  throw fail('its graph holds a Constant of a kind other than a float, bool or integer tensor.');
}

/** *shapes* broadcast together, as numpy and ONNX broadcast them. */
function broadcast(shapes: ReadonlyArray<readonly number[]>, why: () => Error): number[] {
  const rank = Math.max(0, ...shapes.map((s) => s.length));
  const out = new Array<number>(rank).fill(1);
  for (const shape of shapes) {
    const offset = rank - shape.length;
    shape.forEach((d, i) => {
      const at = offset + i;
      if (d === out[at] || d === 1) return;
      if (out[at] !== 1) throw why();
      out[at] = d;
    });
  }
  return out;
}

/** For each value of a tensor of shape *out*, the index of the value of *shape* broadcast to it. */
function broadcastIndex(shape: readonly number[], out: readonly number[]): Index {
  if (sameShape(shape, out)) return null;
  const strides = stridesOf(shape);
  const offset = out.length - shape.length;
  return indexOver(out, (coords) => {
    let index = 0;
    for (let i = 0; i < shape.length; i++) if (shape[i] !== 1) index += coords[offset + i] * strides[i];
    return index;
  });
}

/** An axis attribute or parameter as an index into a shape of *rank*. */
function axisOf(axis: number, rank: number, why: () => Error): number {
  const normal = axis < 0 ? axis + rank : axis;
  if (!Number.isInteger(normal) || normal < 0 || normal >= rank) throw why();
  return normal;
}

interface Built {
  tensor: Tensor;
  step?: Step;
}

/**
 * One node over its arguments: its output, and the step that writes it unless it is a
 * view. *fits* refuses an output past `LIMITS` before it is allocated.
 */
function build(
  node: OnnxNode,
  args: Array<Tensor | null>,
  params: Array<Ints | null>,
  fail: (why: string) => Error,
  fits: (shape: readonly number[]) => void,
): Built {
  const op = node.opType;
  const at = new Attributes(node.attributes);
  const malformed = (takes: string) => fail(`its ${op} node reads ${JSON.stringify(node.inputs)}, where ${op} takes ${takes}.`);
  const unfit = (why: string) => fail(`its ${op} node ${why}.`);
  const arity = (min: number, max = min) => {
    if (args.length < min || args.length > max) throw malformed(min === max ? `${min}` : `${min} to ${max}`);
    for (let i = 0; i < min; i++) if (args[i] === null && params[i] === null) throw malformed(min === max ? `${min}` : `${min} to ${max}`);
  };
  const tensorArg = (i: number) => args[i]!;
  const paramArg = (i: number) => params[i];
  const elementwise = (operands: Tensor[]): { shape: number[]; out: Float32Array; index: Index[] } => {
    const shape = broadcast(
      operands.map((t) => t.shape),
      () => unfit(`reads shapes ${operands.map((t) => `[${t.shape.join(', ')}]`).join(' and ')}, which do not broadcast`),
    );
    fits(shape);
    return { shape, out: new Float32Array(size(shape)), index: operands.map((t) => broadcastIndex(t.shape, shape)) };
  };
  /** *data*'s values moved into *shape*, each output value's source found by *source*. */
  const moved = (data: Tensor, shape: readonly number[], source: (coords: number[]) => number): Built => {
    fits(shape);
    const index = indexOver(shape, source);
    const out = new Float32Array(size(shape));
    const values = data.data;
    return {
      tensor: { data: out, shape },
      step: () => {
        for (let i = 0; i < out.length; i++) out[i] = values[index[i]];
      },
    };
  };

  if (op in UNARY) {
    arity(1);
    const f = UNARY[op](at);
    const a = tensorArg(0).data;
    const out = new Float32Array(a.length);
    return {
      tensor: { data: out, shape: tensorArg(0).shape },
      step: () => {
        for (let i = 0; i < out.length; i++) out[i] = f(a[i]);
      },
    };
  }
  if (op in BINARY) {
    arity(2);
    const f = BINARY[op];
    const { shape, out, index } = elementwise([tensorArg(0), tensorArg(1)]);
    const [a, b] = [tensorArg(0).data, tensorArg(1).data];
    const [ia, ib] = index;
    return {
      tensor: { data: out, shape },
      step: () => {
        for (let i = 0; i < out.length; i++) out[i] = f(a[ia === null ? i : ia[i]], b[ib === null ? i : ib[i]]);
      },
    };
  }
  if (op in VARIADIC) {
    if (args.length === 0 || args.some((a) => a === null)) throw malformed('one or more');
    const f = VARIADIC[op];
    const operands = args as Tensor[];
    const { shape, out, index } = elementwise(operands);
    const data = operands.map((t) => t.data);
    return {
      tensor: { data: out, shape },
      step: () => {
        for (let i = 0; i < out.length; i++) {
          const first = index[0];
          let value = data[0][first === null ? i : first[i]];
          for (let k = 1; k < data.length; k++) {
            const ik = index[k];
            value = f(value, data[k][ik === null ? i : ik[i]]);
          }
          out[i] = value;
        }
      },
    };
  }
  if (op === 'Where') {
    arity(3);
    const operands = [tensorArg(0), tensorArg(1), tensorArg(2)];
    const { shape, out, index } = elementwise(operands);
    const [c, a, b] = operands.map((t) => t.data);
    const [ic, ia, ib] = index;
    return {
      tensor: { data: out, shape },
      step: () => {
        for (let i = 0; i < out.length; i++) {
          out[i] = c[ic === null ? i : ic[i]] !== 0 ? a[ia === null ? i : ia[i]] : b[ib === null ? i : ib[i]];
        }
      },
    };
  }
  if (op === 'Clip') {
    if (args.length < 1 || args.length > 3 || args[0] === null) throw malformed('1 to 3');
    // Opset 11 on takes the bounds as inputs; earlier ones as attributes.
    const lo = args[1] ?? { data: Float32Array.of(at.number('min', -Infinity)), shape: [] };
    const hi = args[2] ?? { data: Float32Array.of(at.number('max', Infinity)), shape: [] };
    const { shape, out, index } = elementwise([tensorArg(0), lo, hi]);
    const [x, l, h] = [tensorArg(0).data, lo.data, hi.data];
    const [ix, il, ih] = index;
    return {
      tensor: { data: out, shape },
      step: () => {
        for (let i = 0; i < out.length; i++) {
          out[i] = Math.min(Math.max(x[ix === null ? i : ix[i]], l[il === null ? i : il[i]]), h[ih === null ? i : ih[i]]);
        }
      },
    };
  }
  if (op === 'Cast') {
    arity(1);
    const to = at.number('to', -1);
    const a = tensorArg(0).data;
    const out = new Float32Array(a.length);
    const tensor = { data: out, shape: tensorArg(0).shape };
    if (to === DATA_TYPE.FLOAT) return { tensor, step: () => out.set(a) };
    if (to === DATA_TYPE.BOOL) {
      return {
        tensor,
        step: () => {
          for (let i = 0; i < out.length; i++) out[i] = a[i] !== 0 ? 1 : 0;
        },
      };
    }
    throw fail(`its graph casts to data type ${to}; an actuator law uses float and bool.`);
  }
  if (op === 'Gemm') {
    arity(2, 3);
    const transA = at.number('transA', 0) !== 0;
    const transB = at.number('transB', 0) !== 0;
    const alpha = at.number('alpha', 1);
    const beta = at.number('beta', 1);
    const [A, B, C] = [tensorArg(0), tensorArg(1), args[2]];
    if (A.shape.length !== 2 || B.shape.length !== 2) throw unfit('reads a tensor other than a matrix');
    const [M, K] = transA ? [A.shape[1], A.shape[0]] : [A.shape[0], A.shape[1]];
    const [KB, N] = transB ? [B.shape[1], B.shape[0]] : [B.shape[0], B.shape[1]];
    if (K !== KB) throw unfit(`multiplies [${A.shape.join(', ')}] by [${B.shape.join(', ')}]`);
    const shape = [M, N];
    fits(shape);
    const out = new Float32Array(M * N);
    if (C && !sameShape(broadcast([shape, C.shape], () => unfit('adds a bias that does not broadcast')), shape)) {
      throw unfit(`adds a bias of [${C.shape.join(', ')}] to a product of [${shape.join(', ')}]`);
    }
    const ic = C ? broadcastIndex(C.shape, shape) : null;
    const [a, b] = [A.data, B.data];
    const c = C?.data ?? null;
    // A[m, k] and B[k, n], as each is stored.
    const [am, ak] = transA ? [1, M] : [K, 1];
    const [bk, bn] = transB ? [1, K] : [N, 1];
    return {
      tensor: { data: out, shape },
      step: () => {
        for (let m = 0; m < M; m++) {
          for (let n = 0; n < N; n++) {
            let sum = 0;
            for (let k = 0; k < K; k++) sum += a[m * am + k * ak] * b[k * bk + n * bn];
            let value = Math.fround(sum);
            if (alpha !== 1) value = Math.fround(alpha * value);
            if (c !== null) {
              const i = m * N + n;
              const bias = c[ic === null ? i : ic[i]];
              value += beta === 1 ? bias : Math.fround(beta * bias);
            }
            out[m * N + n] = value;
          }
        }
      },
    };
  }
  if (op === 'MatMul') {
    arity(2);
    const [A, B] = [tensorArg(0), tensorArg(1)];
    if (A.shape.length === 0 || B.shape.length === 0) throw unfit('multiplies a scalar');
    // numpy's matmul: a vector is a row on the left, a column on the right, dropped after.
    const a2 = A.shape.length === 1 ? [1, A.shape[0]] : [...A.shape];
    const b2 = B.shape.length === 1 ? [B.shape[0], 1] : [...B.shape];
    const [M, K] = a2.slice(-2);
    const [KB, N] = b2.slice(-2);
    if (K !== KB) throw unfit(`multiplies [${A.shape.join(', ')}] by [${B.shape.join(', ')}]`);
    const batch = broadcast([a2.slice(0, -2), b2.slice(0, -2)], () => unfit('reads batches that do not broadcast'));
    const shape = [...batch, ...(A.shape.length === 1 ? [] : [M]), ...(B.shape.length === 1 ? [] : [N])];
    fits(shape);
    const aBatch = broadcastIndex(a2.slice(0, -2), batch);
    const bBatch = broadcastIndex(b2.slice(0, -2), batch);
    const batches = size(batch);
    const out = new Float32Array(batches * M * N);
    const [a, b] = [A.data, B.data];
    return {
      tensor: { data: out, shape },
      step: () => {
        for (let p = 0; p < batches; p++) {
          const ao = (aBatch === null ? p : aBatch[p]) * M * K;
          const bo = (bBatch === null ? p : bBatch[p]) * K * N;
          const oo = p * M * N;
          for (let m = 0; m < M; m++) {
            for (let n = 0; n < N; n++) {
              let sum = 0;
              for (let k = 0; k < K; k++) sum += a[ao + m * K + k] * b[bo + k * N + n];
              out[oo + m * N + n] = sum;
            }
          }
        }
      },
    };
  }
  if (VIEWS.has(op)) {
    const data = tensorArg(0);
    const shape = viewShape(op, data.shape, node, at, paramArg(1), unfit, malformed);
    if (size(shape) !== data.data.length) {
      throw unfit(`turns [${data.shape.join(', ')}] into [${shape.join(', ')}]`);
    }
    return { tensor: { data: data.data, shape } };
  }
  if (op === 'Transpose') {
    arity(1);
    const data = tensorArg(0);
    const rank = data.shape.length;
    const perm = at.ints('perm') ?? Array.from({ length: rank }, (_, i) => rank - 1 - i);
    if (perm.length !== rank || [...perm].sort((x, y) => x - y).some((p, i) => p !== i)) {
      throw unfit(`permutes axes [${perm.join(', ')}] of a tensor of ${rank}`);
    }
    const shape = perm.map((p) => data.shape[p]);
    const strides = stridesOf(data.shape);
    return moved(data, shape, (coords) => coords.reduce((s, c, i) => s + c * strides[perm[i]], 0));
  }
  if (op === 'Expand') {
    arity(2);
    const data = tensorArg(0);
    const target = Array.from(paramArg(1)!.ints);
    const shape = broadcast([data.shape, target], () => unfit(`expands [${data.shape.join(', ')}] to [${target.join(', ')}]`));
    if (sameShape(data.shape, shape)) return { tensor: { data: data.data, shape } };
    const strides = stridesOf(data.shape);
    const offset = shape.length - data.shape.length;
    return moved(data, shape, (coords) =>
      data.shape.reduce((sum, d, i) => (d === 1 ? sum : sum + coords[offset + i] * strides[i]), 0),
    );
  }
  if (op === 'Concat') {
    if (args.length === 0 || args.some((a) => a === null)) throw malformed('one or more');
    const operands = args as Tensor[];
    const rank = operands[0].shape.length;
    const axis = axisOf(at.number('axis', 0), rank, () => unfit(`joins along axis ${at.number('axis', 0)} of ${rank}`));
    for (const t of operands) {
      if (t.shape.length !== rank || t.shape.some((d, i) => i !== axis && d !== operands[0].shape[i])) {
        throw unfit(`joins [${operands.map((o) => o.shape.join(', ')).join('] and [')}]`);
      }
    }
    const shape = [...operands[0].shape];
    shape[axis] = operands.reduce((s, t) => s + t.shape[axis], 0);
    fits(shape);
    const outer = size(shape.slice(0, axis));
    const inner = size(shape.slice(axis + 1));
    const out = new Float32Array(size(shape));
    // One block per operand per outer index: where it starts in the operand and the output.
    const blocks: Array<[Float32Array, number, number, number]> = [];
    let offset = 0;
    for (let o = 0; o < outer; o++) {
      for (const t of operands) {
        const length = t.shape[axis] * inner;
        blocks.push([t.data, o * length, offset, length]);
        offset += length;
      }
    }
    return {
      tensor: { data: out, shape },
      step: () => {
        for (const [source, from, to, length] of blocks) {
          for (let i = 0; i < length; i++) out[to + i] = source[from + i];
        }
      },
    };
  }
  if (op === 'Slice') {
    arity(3, 5);
    const data = tensorArg(0);
    const rank = data.shape.length;
    const starts = Array.from(paramArg(1)!.ints);
    const ends = Array.from(paramArg(2)!.ints);
    const axes = params[3] ? Array.from(params[3].ints) : starts.map((_, i) => i);
    const steps = params[4] ? Array.from(params[4].ints) : starts.map(() => 1);
    if (ends.length !== starts.length || axes.length !== starts.length || steps.length !== starts.length) {
      throw unfit('reads starts, ends, axes and steps of different lengths');
    }
    const first = data.shape.map(() => 0);
    const step = data.shape.map(() => 1);
    const shape = [...data.shape];
    starts.forEach((start, i) => {
      const axis = axisOf(axes[i], rank, () => unfit(`slices axis ${axes[i]} of ${rank}`));
      const dim = data.shape[axis];
      const by = steps[i];
      if (by === 0) throw unfit('slices by a step of 0');
      let [s, e] = [start < 0 ? start + dim : start, ends[i] < 0 ? ends[i] + dim : ends[i]];
      if (by > 0) [s, e] = [Math.min(Math.max(s, 0), dim), Math.min(Math.max(e, 0), dim)];
      else [s, e] = [Math.min(Math.max(s, 0), dim - 1), Math.min(Math.max(e, -1), dim - 1)];
      first[axis] = s;
      step[axis] = by;
      shape[axis] = Math.max(0, Math.ceil((e - s) / by));
    });
    const strides = stridesOf(data.shape);
    return moved(data, shape, (coords) => coords.reduce((sum, c, i) => sum + (first[i] + c * step[i]) * strides[i], 0));
  }
  if (op === 'Gather') {
    arity(2);
    const data = tensorArg(0);
    const indices = paramArg(1)!;
    const rank = data.shape.length;
    const axis = axisOf(at.number('axis', 0), rank, () => unfit(`gathers along axis ${at.number('axis', 0)} of ${rank}`));
    const dim = data.shape[axis];
    const picks = Array.from(indices.ints, (i) => {
      const index = i < 0 ? i + dim : i;
      if (index < 0 || index >= dim) throw unfit(`gathers index ${i} of an axis of ${dim}`);
      return index;
    });
    const shape = [...data.shape.slice(0, axis), ...indices.shape, ...data.shape.slice(axis + 1)];
    const strides = stridesOf(data.shape);
    const depth = indices.shape.length;
    const pickStrides = stridesOf(indices.shape);
    return moved(data, shape, (coords) => {
      let index = 0;
      for (let i = 0; i < axis; i++) index += coords[i] * strides[i];
      let pick = 0;
      for (let i = 0; i < depth; i++) pick += coords[axis + i] * pickStrides[i];
      index += picks[pick] * strides[axis];
      for (let i = axis + 1; i < rank; i++) index += coords[i + depth - 1] * strides[i];
      return index;
    });
  }
  if (op === 'ScatterND') {
    arity(3);
    if (at.string('reduction', 'none') !== 'none') throw unfit(`scatters with reduction "${at.string('reduction', '')}"`);
    const data = tensorArg(0);
    const indices = paramArg(1)!;
    const updates = tensorArg(2);
    const k = indices.shape[indices.shape.length - 1] ?? 0;
    const tuples = size(indices.shape.slice(0, -1));
    const slice = data.shape.slice(k);
    const expected = [...indices.shape.slice(0, -1), ...slice];
    if (indices.shape.length === 0 || k > data.shape.length || !sameShape(updates.shape, expected)) {
      throw unfit(`scatters [${updates.shape.join(', ')}] at indices [${indices.shape.join(', ')}] into [${data.shape.join(', ')}]`);
    }
    const strides = stridesOf(data.shape);
    const chunk = size(slice);
    const target = new Int32Array(tuples * chunk);
    for (let t = 0; t < tuples; t++) {
      let base = 0;
      for (let j = 0; j < k; j++) {
        const dim = data.shape[j];
        const raw = indices.ints[t * k + j];
        const index = raw < 0 ? raw + dim : raw;
        if (index < 0 || index >= dim) throw unfit(`scatters at index ${raw} of an axis of ${dim}`);
        base += index * strides[j];
      }
      for (let c = 0; c < chunk; c++) target[t * chunk + c] = base + c;
    }
    const out = new Float32Array(data.data.length);
    const [source, update] = [data.data, updates.data];
    return {
      tensor: { data: out, shape: data.shape },
      step: () => {
        out.set(source);
        for (let u = 0; u < target.length; u++) out[target[u]] = update[u];
      },
    };
  }
  throw fail(`its graph uses ${op}, which an actuator law may not.`);
}

/** The shape a view operator gives its input of *shape*. */
function viewShape(
  op: string,
  shape: readonly number[],
  node: OnnxNode,
  at: Attributes,
  param: Ints | null,
  unfit: (why: string) => Error,
  malformed: (takes: string) => Error,
): number[] {
  const rank = shape.length;
  if (op === 'Identity') {
    if (node.inputs.length !== 1) throw malformed('1');
    return [...shape];
  }
  if (op === 'Flatten') {
    if (node.inputs.length !== 1) throw malformed('1');
    const raw = at.number('axis', 1);
    const axis = raw < 0 ? raw + rank : raw;
    if (axis < 0 || axis > rank) throw unfit(`flattens at axis ${raw} of ${rank}`);
    return [size(shape.slice(0, axis)), size(shape.slice(axis))];
  }
  if (op === 'Reshape') {
    if (node.inputs.length !== 2 || !param) throw malformed('2');
    const allowZero = at.number('allowzero', 0) !== 0;
    const target = Array.from(param.ints, (d, i) => (d === 0 && !allowZero ? (shape[i] ?? NaN) : d));
    const free = target.filter((d) => d === -1).length;
    if (free > 1 || target.some((d) => !(Number.isInteger(d) && d >= -1))) throw unfit(`reshapes to [${Array.from(param.ints).join(', ')}]`);
    if (free === 1) {
      const known = size(target.filter((d) => d !== -1));
      const inferred = known === 0 ? 0 : size(shape) / known;
      if (!Number.isInteger(inferred)) throw unfit(`reshapes [${shape.join(', ')}] to [${Array.from(param.ints).join(', ')}]`);
      return target.map((d) => (d === -1 ? inferred : d));
    }
    return target;
  }
  // Squeeze and Unsqueeze: opset 13 on reads the axes as an input, earlier ones as an attribute.
  const axes = param ? Array.from(param.ints) : at.ints('axes');
  if (op === 'Squeeze') {
    if (node.inputs.length < 1 || node.inputs.length > 2) throw malformed('1 to 2');
    if (axes === null) return shape.filter((d) => d !== 1);
    const drop = new Set(axes.map((a) => axisOf(a, rank, () => unfit(`squeezes axis ${a} of ${rank}`))));
    for (const axis of drop) if (shape[axis] !== 1) throw unfit(`squeezes axis ${axis} of [${shape.join(', ')}]`);
    return shape.filter((_, i) => !drop.has(i));
  }
  if (axes === null) throw malformed('2');
  const outRank = rank + axes.length;
  const insert = new Set(axes.map((a) => axisOf(a, outRank, () => unfit(`unsqueezes at axis ${a} of ${outRank}`))));
  if (insert.size !== axes.length) throw unfit(`unsqueezes at axes [${axes.join(', ')}]`);
  const out: number[] = [];
  let next = 0;
  for (let i = 0; i < outRank; i++) out.push(insert.has(i) ? 1 : shape[next++]);
  return out;
}
