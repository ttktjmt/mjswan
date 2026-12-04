/**
 * The evaluator is the only thing turning an actuator's targets into torque in the
 * browser, every substep: each operator has to compute what ONNX defines, in float32,
 * and a graph it cannot run has to be refused when it loads rather than mid-episode.
 */
import { describe, expect, it } from 'vitest';

import {
  ACTUATOR_INPUTS,
  ActuatorGraph,
  PARAMETER_INPUTS,
  SUPPORTED_OPS,
  type ActuatorInput,
  type ActuatorStateField,
} from '../evaluator';
import { LIMITS } from '../onnx';
import { DATA_TYPE, onnxModel, type ModelSpec, type NodeSpec, type TensorSpec } from './onnxWriter';

const f32 = Math.fround;

function law(spec: ModelSpec, width = 3, state: ActuatorStateField[] = []): ActuatorGraph {
  return ActuatorGraph.fromOnnx(onnxModel(spec), width, 'law', state);
}

function run(graph: ActuatorGraph, inputs: Partial<Record<ActuatorInput, number[]>>): number[] {
  for (const [name, values] of Object.entries(inputs)) graph.inputs[name as ActuatorInput].set(values);
  return [...graph.run()];
}

const scalar = (name: string, value: number): TensorSpec => ({ name, dims: [], values: [value] });
/** An int64 constant: a list, or one number as a scalar. */
const ints = (name: string, values: number | Array<number | bigint>): TensorSpec => ({
  name,
  dims: Array.isArray(values) ? [values.length] : [],
  values: Array.isArray(values) ? values : [values],
  dataType: DATA_TYPE.INT64,
  raw: true,
});

describe('ActuatorGraph: a PD law', () => {
  // IdealPdActuator's law as the tracer writes it: per-joint gains, a scalar limit.
  const pd = law({
    initializers: [
      { name: 'kp', dims: [1, 3], values: [20, 30, 40] },
      { name: 'kd', dims: [3], values: [1, 2, 3] },
      scalar('lim', 10),
    ],
    nodes: [
      { op: 'Sub', inputs: ['pos_target', 'pos'], outputs: ['e'] },
      { op: 'Mul', inputs: ['kp', 'e'], outputs: ['pe'] },
      { op: 'Sub', inputs: ['vel_target', 'vel'], outputs: ['ve'] },
      { op: 'Mul', inputs: ['kd', 've'], outputs: ['de'] },
      { op: 'Add', inputs: ['pe', 'de'], outputs: ['s'] },
      { op: 'Add', inputs: ['s', 'effort_target'], outputs: ['u'] },
      { op: 'Neg', inputs: ['lim'], outputs: ['lo'] },
      { op: 'Max', inputs: ['u', 'lo'], outputs: ['clipped'] },
      { op: 'Min', inputs: ['clipped', 'lim'], outputs: ['torque'] },
    ],
  });

  it('is kp * (target - pos) + kd * (vel target - vel) + effort, clipped', () => {
    const torque = run(pd, {
      pos: [0.1, -0.2, 0.3],
      vel: [0.5, 0, -1],
      pos_target: [0.2, 0.1, 0.3],
      vel_target: [0, 0, 0],
      effort_target: [0.25, -0.5, 0],
    });
    const kp = [20, 30, 40];
    const kd = [1, 2, 3];
    const expected = [0, 1, 2].map((i) => {
      const e = f32(f32([0.2, 0.1, 0.3][i]) - f32([0.1, -0.2, 0.3][i]));
      const u = f32(f32(f32(kp[i] * e) + f32(kd[i] * -[0.5, 0, -1][i])) + [0.25, -0.5, 0][i]);
      return Math.min(Math.max(u, -10), 10);
    });
    expect(torque).toEqual(expected);
  });

  it('clips at the limit on either side', () => {
    const still = { pos: [0, 0, 0], vel: [0, 0, 0], vel_target: [0, 0, 0], effort_target: [0, 0, 0] };
    expect(run(pd, { ...still, pos_target: [1, -1, 0.1] })).toEqual([
      10,
      -10,
      f32(40 * f32(0.1)),
    ]);
  });

  it('rewrites the same output array each run', () => {
    expect(pd.run()).toBe(pd.output);
    expect(pd.run()).toBe(pd.output);
  });
});

describe('ActuatorGraph: operators', () => {
  const xs = [-1.5, 0, 2.25];
  /** Close to *want* in float32, or NaN where it is (a root of a negative). */
  const near = (got: number, want: number) => (Number.isNaN(want) ? expect(got).toBeNaN() : expect(got).toBeCloseTo(want, 6));

  it.each<[string, (x: number) => number]>([
    ['Abs', Math.abs],
    ['Exp', Math.exp],
    ['Identity', (x) => x],
    ['Neg', (x) => -x],
    ['Not', (x) => (x !== 0 ? 0 : 1)],
    ['Sign', Math.sign],
    ['Sqrt', Math.sqrt],
    ['Tanh', Math.tanh],
    ['Relu', (x) => Math.max(0, x)],
    ['Sigmoid', (x) => 1 / (1 + Math.exp(-x))],
    ['Softplus', (x) => Math.log(1 + Math.exp(x))],
    ['Softsign', (x) => x / (1 + Math.abs(x))],
    ['HardSwish', (x) => x * Math.max(0, Math.min(1, x / 6 + 0.5))],
    ['Elu', (x) => (x < 0 ? Math.exp(x) - 1 : x)],
    ['Celu', (x) => Math.max(0, x) + Math.min(0, Math.exp(x) - 1)],
    ['LeakyRelu', (x) => (x < 0 ? 0.01 * x : x)],
    ['HardSigmoid', (x) => Math.max(0, Math.min(1, 0.2 * x + 0.5))],
    ['Selu', (x) => 1.0507009873554805 * (x > 0 ? x : 1.6732632423543772 * (Math.exp(x) - 1))],
  ])('%s', (op, reference) => {
    const graph = law({ nodes: [{ op, inputs: ['pos'], outputs: ['torque'] }] });
    run(graph, { pos: xs }).forEach((got, i) => near(got, f32(reference(xs[i]))));
  });

  it.each<[string, { name: string; float: number }[], (x: number) => number]>([
    ['Elu', [{ name: 'alpha', float: 2 }], (x) => (x < 0 ? 2 * (Math.exp(x) - 1) : x)],
    ['LeakyRelu', [{ name: 'alpha', float: 0.5 }], (x) => (x < 0 ? 0.5 * x : x)],
    ['HardSigmoid', [{ name: 'alpha', float: 0.5 }, { name: 'beta', float: 0.25 }], (x) => Math.max(0, Math.min(1, 0.5 * x + 0.25))],
    ['Celu', [{ name: 'alpha', float: 2 }], (x) => Math.max(0, x) + Math.min(0, 2 * (Math.exp(x / 2) - 1))],
  ])('%s with its attributes', (op, attributes, reference) => {
    const graph = law({ nodes: [{ op, inputs: ['pos'], outputs: ['torque'], attributes }] });
    run(graph, { pos: xs }).forEach((got, i) => near(got, f32(reference(xs[i]))));
  });

  it('Sigmoid and Softplus far past where exp overflows, as mjlab computes them', () => {
    const at = (op: string) => run(law({ nodes: [{ op, inputs: ['pos'], outputs: ['torque'] }] }), { pos: [-800, 0, 800] });
    expect(at('Sigmoid')).toEqual([0, 0.5, 1]);
    expect(at('Softplus')).toEqual([0, f32(Math.LN2), 800]);
  });

  it.each<[string, (a: number, b: number) => number]>([
    ['Add', (a, b) => a + b],
    ['And', (a, b) => Number(a !== 0 && b !== 0)],
    ['Div', (a, b) => a / b],
    ['Equal', (a, b) => Number(a === b)],
    ['Greater', (a, b) => Number(a > b)],
    ['GreaterOrEqual', (a, b) => Number(a >= b)],
    ['Less', (a, b) => Number(a < b)],
    ['LessOrEqual', (a, b) => Number(a <= b)],
    ['Mul', (a, b) => a * b],
    ['Or', (a, b) => Number(a !== 0 || b !== 0)],
    ['Pow', Math.pow],
    ['Sub', (a, b) => a - b],
  ])('%s, with a scalar on either side', (op, reference) => {
    const operands = (inputs: string[]) =>
      law({ initializers: [scalar('c', 2.25)], nodes: [{ op, inputs, outputs: ['torque'] }] });
    expect(run(operands(['pos', 'c']), { pos: xs })).toEqual(xs.map((x) => f32(reference(x, 2.25))));
    expect(run(operands(['c', 'pos']), { pos: xs })).toEqual(xs.map((x) => f32(reference(2.25, x))));
    expect(run(operands(['pos', 'vel']), { pos: xs, vel: [2.25, 0, -1.5] })).toEqual(
      xs.map((x, i) => f32(reference(x, [2.25, 0, -1.5][i]))),
    );
  });

  it('Max and Min over any number of inputs', () => {
    const extreme = (op: string) =>
      law({
        initializers: [scalar('c', 0.5)],
        nodes: [{ op, inputs: ['pos', 'vel', 'c'], outputs: ['torque'] }],
      });
    const inputs = { pos: [-1, 2, 0.25], vel: [3, -2, 0] };
    expect(run(extreme('Max'), inputs)).toEqual([3, 2, 0.5]);
    expect(run(extreme('Min'), inputs)).toEqual([-1, -2, 0]);
  });

  it('Where picks per joint, a comparison deciding', () => {
    const graph = law({
      initializers: [scalar('zero', 0)],
      nodes: [
        { op: 'Greater', inputs: ['vel', 'zero'], outputs: ['moving'] },
        { op: 'Where', inputs: ['moving', 'pos', 'pos_target'], outputs: ['torque'] },
      ],
    });
    expect(run(graph, { vel: [1, 0, -1], pos: [10, 20, 30], pos_target: [-10, -20, -30] })).toEqual([10, -20, -30]);
  });

  it('Cast to bool and back to float', () => {
    const graph = law({
      nodes: [
        { op: 'Cast', inputs: ['pos'], outputs: ['b'], attributes: [{ name: 'to', int: DATA_TYPE.BOOL }] },
        { op: 'Cast', inputs: ['b'], outputs: ['torque'], attributes: [{ name: 'to', int: DATA_TYPE.FLOAT }] },
      ],
    });
    expect(run(graph, { pos: [-0.5, 0, 3] })).toEqual([1, 0, 1]);
  });

  it('Clip with bounds as inputs, as attributes, or absent', () => {
    const clip = (inputs: string[], attributes = [] as { name: string; float: number }[], opset = 17) =>
      law({
        opset,
        initializers: [scalar('lo', -1), { name: 'hi', dims: [3], values: [1, 2, 3] }],
        nodes: [{ op: 'Clip', inputs, outputs: ['torque'], attributes }],
      });
    const pos = [-5, 2.5, 5];
    expect(run(clip(['pos', 'lo', 'hi']), { pos })).toEqual([-1, 2, 3]);
    expect(run(clip(['pos', '', 'hi']), { pos })).toEqual([-5, 2, 3]);
    expect(run(clip(['pos', 'lo']), { pos })).toEqual([-1, 2.5, 5]);
    expect(run(clip(['pos']), { pos })).toEqual(pos);
    const attributes = [
      { name: 'min', float: -2 },
      { name: 'max', float: 2 },
    ];
    expect(run(clip(['pos'], attributes, 6), { pos })).toEqual([-2, 2, 2]);
  });

  it('a Constant of a tensor, a float or floats', () => {
    const graph = law({
      nodes: [
        { op: 'Constant', inputs: [], outputs: ['a'], attributes: [{ name: 'value', tensor: { dims: [3], values: [1, 2, 3] } }] },
        { op: 'Constant', inputs: [], outputs: ['b'], attributes: [{ name: 'value_float', float: 0.5 }] },
        { op: 'Constant', inputs: [], outputs: ['c'], attributes: [{ name: 'value_floats', floats: [10, 20, 30] }] },
        { op: 'Mul', inputs: ['a', 'b'], outputs: ['ab'] },
        { op: 'Add', inputs: ['ab', 'c'], outputs: ['torque'] },
      ],
    });
    expect(run(graph, {})).toEqual([10.5, 21, 31.5]);
  });

  it('gives every joint a law that reads no per-joint value', () => {
    const graph = law({
      initializers: [scalar('c', 0.75)],
      nodes: [{ op: 'Neg', inputs: ['c'], outputs: ['torque'] }],
    });
    expect(run(graph, {})).toEqual([-0.75, -0.75, -0.75]);
  });

  it('rounds each step to float32, as ONNX does', () => {
    // At 2^24 a float32 steps by 2: 1.5 is lost, where float64 would keep it.
    const graph = law({
      initializers: [scalar('big', 2 ** 24)],
      nodes: [
        { op: 'Add', inputs: ['pos', 'big'], outputs: ['s'] },
        { op: 'Sub', inputs: ['s', 'big'], outputs: ['torque'] },
      ],
    });
    expect(run(graph, { pos: [1.5, 1.5, 1.5] })).toEqual([2, 2, 2]);
  });

  it('runs the operators compile/actuator.py allows, and only those', () => {
    expect([...SUPPORTED_OPS].sort()).toEqual(
      [
        'Abs', 'Add', 'And', 'Cast', 'Celu', 'Clip', 'Concat', 'Constant', 'Div', 'Elu', 'Equal', 'Exp', 'Expand',
        'Flatten', 'Gather', 'Gemm', 'Greater', 'GreaterOrEqual', 'HardSigmoid', 'HardSwish', 'Identity',
        'LeakyRelu', 'Less', 'LessOrEqual', 'MatMul', 'Max', 'Min', 'Mul', 'Neg', 'Not', 'Or', 'Pow', 'Relu',
        'Reshape', 'ScatterND', 'Selu', 'Sigmoid', 'Sign', 'Slice', 'Softplus', 'Softsign', 'Sqrt', 'Squeeze', 'Sub',
        'Tanh', 'Transpose', 'Unsqueeze', 'Where',
      ].sort(),
    );
    expect(Object.keys(PARAMETER_INPUTS).every((op) => SUPPORTED_OPS.has(op))).toBe(true);
    expect(ACTUATOR_INPUTS).toEqual(['pos', 'vel', 'pos_target', 'vel_target', 'effort_target']);
  });
});

describe('ActuatorGraph: a network', () => {
  // A learned actuator's network as the tracer writes it: one row of inputs per joint,
  // dense layers as Gemm over transposed weights, an activation between them.
  const network = law({
    initializers: [
      { name: 'w1', dims: [2, 2], values: [1, -1, 0.5, 2] },
      { name: 'b1', dims: [2], values: [0, -1] },
      { name: 'w2', dims: [1, 2], values: [2, -0.5] },
      scalar('b2', 0.25),
      ints('rows', [3, 1]),
      ints('torque_shape', [1, 3]),
    ],
    nodes: [
      { op: 'Reshape', inputs: ['pos', 'rows'], outputs: ['p'] },
      { op: 'Reshape', inputs: ['vel', 'rows'], outputs: ['v'] },
      { op: 'Concat', inputs: ['p', 'v'], outputs: ['x'], attributes: [{ name: 'axis', int: 1 }] },
      { op: 'Gemm', inputs: ['x', 'w1', 'b1'], outputs: ['h'], attributes: [{ name: 'transB', int: 1 }] },
      { op: 'Elu', inputs: ['h'], outputs: ['a'] },
      { op: 'Gemm', inputs: ['a', 'w2', 'b2'], outputs: ['y'], attributes: [{ name: 'transB', int: 1 }] },
      { op: 'Reshape', inputs: ['y', 'torque_shape'], outputs: ['torque'] },
    ],
  });

  it('runs each joint through its layers', () => {
    const pos = [1, -2, 0.5];
    const vel = [0.5, 1, -1];
    const expected = pos.map((p, i) => {
      const h = [f32(p - vel[i]), f32(f32(0.5 * p + 2 * vel[i]) - 1)];
      const a = h.map((x) => f32(x < 0 ? Math.expm1(x) : x));
      return f32(f32(2 * a[0] - 0.5 * a[1]) + 0.25);
    });
    run(network, { pos, vel }).forEach((got, i) => expect(got).toBeCloseTo(expected[i], 6));
  });

  it('MatMul of a matrix by a matrix, by a vector, and over batches', () => {
    const matmul = (initializers: TensorSpec[], nodes: NodeSpec[]) => run(law({ initializers, nodes }), { pos: [1, 2, 3] });
    // [1, 3] x [3, 3]: each joint a weighted sum of all of them.
    expect(
      matmul([{ name: 'm', dims: [3, 3], values: [1, 0, 0, 1, 1, 0, 1, 1, 1] }], [{ op: 'MatMul', inputs: ['pos', 'm'], outputs: ['torque'] }]),
    ).toEqual([6, 5, 3]);
    // [3, 3] x [3]: a vector on the right is a column.
    expect(
      matmul(
        [{ name: 'm', dims: [3, 3], values: [1, 0, 0, 1, 1, 0, 1, 1, 1] }, ints('flat', [3])],
        [
          { op: 'Reshape', inputs: ['pos', 'flat'], outputs: ['v'] },
          { op: 'MatMul', inputs: ['m', 'v'], outputs: ['torque'] },
        ],
      ),
    ).toEqual([1, 3, 6]);
    // [2, 1, 3] x [3, 1], the batch broadcast, then the second batch's three values.
    expect(
      matmul(
        [
          { name: 'm', dims: [3, 3], values: [1, 2, 3, 4, 5, 6, 7, 8, 9] },
          { name: 'batches', dims: [2, 1, 3], values: [1, 0, 0, 0, 0, 1] },
          ints('one', 1),
        ],
        [
          { op: 'MatMul', inputs: ['batches', 'm'], outputs: ['b'] },
          { op: 'Gather', inputs: ['b', 'one'], outputs: ['torque'] },
        ],
      ),
    ).toEqual([7, 8, 9]);
  });

  it('Gemm with alpha, beta, either operand transposed and a bias per column', () => {
    const scaled = law({
      initializers: [
        { name: 'w', dims: [3, 3], values: [1, 0, 0, 1, 1, 0, 1, 1, 1] },
        { name: 'c', dims: [3], values: [10, 20, 30] },
      ],
      nodes: [
        {
          op: 'Gemm',
          inputs: ['pos', 'w', 'c'],
          outputs: ['torque'],
          attributes: [
            { name: 'transB', int: 1 },
            { name: 'alpha', float: 2 },
            { name: 'beta', float: 0.5 },
          ],
        },
      ],
    });
    // pos times w transposed is [1, 3, 6]; twice that, and half the bias.
    expect(run(scaled, { pos: [1, 2, 3] })).toEqual([7, 16, 27]);
    const dot = law({
      initializers: [{ name: 'ones', dims: [3, 1], values: [1, 1, 1] }, ints('column', [3, 1])],
      nodes: [
        { op: 'Reshape', inputs: ['pos', 'column'], outputs: ['p'] },
        { op: 'Gemm', inputs: ['ones', 'p'], outputs: ['torque'], attributes: [{ name: 'transA', int: 1 }] },
      ],
    });
    // A column transposed by a column: the joints' sum, one torque for all.
    expect(run(dot, { pos: [1, 2, 3] })).toEqual([6, 6, 6]);
  });
});

describe('ActuatorGraph: shapes', () => {
  const pos = [1, 2, 3];
  const shaped = (initializers: TensorSpec[], nodes: NodeSpec[]) => run(law({ initializers, nodes }), { pos });

  it('broadcasts as ONNX does: a column against a row', () => {
    expect(
      shaped(
        [{ name: 'col', dims: [2, 1], values: [10, 20] }, ints('row', 1)],
        [
          { op: 'Add', inputs: ['pos', 'col'], outputs: ['grid'] },
          { op: 'Gather', inputs: ['grid', 'row'], outputs: ['torque'] },
        ],
      ),
    ).toEqual([21, 22, 23]);
  });

  it('Reshape, Flatten, Squeeze and Unsqueeze change the shape alone', () => {
    expect(
      shaped(
        [ints('shape', [0, -1, 1]), ints('axes', [0, 3]), ints('drop', [0, 4])],
        [
          { op: 'Reshape', inputs: ['pos', 'shape'], outputs: ['a'] },
          { op: 'Unsqueeze', inputs: ['a', 'axes'], outputs: ['b'] },
          { op: 'Squeeze', inputs: ['b', 'drop'], outputs: ['c'] },
          { op: 'Flatten', inputs: ['c'], outputs: ['torque'], attributes: [{ name: 'axis', int: 0 }] },
        ],
      ),
    ).toEqual(pos);
  });

  it('Transpose, Expand and Concat move values', () => {
    expect(
      shaped(
        [ints('two_rows', [2, 3]), ints('first', 0)],
        [
          { op: 'Expand', inputs: ['pos', 'two_rows'], outputs: ['rows'] },
          { op: 'Transpose', inputs: ['rows'], outputs: ['cols'] },
          { op: 'Concat', inputs: ['cols', 'cols'], outputs: ['both'], attributes: [{ name: 'axis', int: 1 }] },
          { op: 'Gather', inputs: ['both', 'first'], outputs: ['firsts'], attributes: [{ name: 'axis', int: 1 }] },
          { op: 'Add', inputs: ['firsts', 'pos'], outputs: ['torque'] },
        ],
      ),
    ).toEqual([2, 4, 6]);
  });

  it('Slice: backwards, to the end its 2^63 - 1 names, and on a negative axis', () => {
    const slice = (starts: Array<number | bigint>, ends: Array<number | bigint>, axes: number[], steps: number[]) =>
      shaped(
        [ints('starts', starts), ints('ends', ends), ints('axes', axes), ints('steps', steps)],
        [
          { op: 'Concat', inputs: ['pos', 'pos'], outputs: ['twice'], attributes: [{ name: 'axis', int: 1 }] },
          { op: 'Slice', inputs: ['twice', 'starts', 'ends', 'axes', 'steps'], outputs: ['torque'] },
        ],
      );
    expect(slice([-1], [-(2n ** 63n)], [1], [-2])).toEqual([3, 1, 2]);
    expect(slice([3], [2n ** 63n - 1n], [-1], [1])).toEqual([1, 2, 3]);
  });

  it('Gather at negative indices, and ScatterND writing rows of updates', () => {
    expect(
      shaped(
        [ints('picks', [-1, 0, 1])],
        [{ op: 'Gather', inputs: ['pos', 'picks'], outputs: ['torque'], attributes: [{ name: 'axis', int: 1 }] }],
      ),
    ).toEqual([3, 1, 2]);
    expect(
      shaped(
        [{ name: 'base', dims: [2, 3], values: [0, 0, 0, 9, 9, 9] }, { ...ints('row', [1]), dims: [1, 1] }, ints('second', 1)],
        [
          { op: 'ScatterND', inputs: ['base', 'row', 'pos'], outputs: ['written'] },
          { op: 'Gather', inputs: ['written', 'second'], outputs: ['torque'] },
        ],
      ),
    ).toEqual(pos);
  });
});

describe('ActuatorGraph: state', () => {
  const counter: ActuatorStateField[] = [{ name: 'count', shape: [1], dtype: 'float32', init: [5] }];
  const counting = law(
    {
      inputs: ['pos', { name: 'prev_count', dims: [1] }],
      outputs: ['torque', 'next_count'],
      initializers: [scalar('one', 1)],
      nodes: [
        { op: 'Mul', inputs: ['pos', 'prev_count'], outputs: ['torque'] },
        { op: 'Add', inputs: ['prev_count', 'one'], outputs: ['next_count'] },
      ],
    },
    3,
    counter,
  );

  it('carries what a run writes into the next, from its start, until a reset', () => {
    const torques = () => run(counting, { pos: [1, 2, 3] });
    expect(counting.keepsState).toBe(true);
    expect(torques()).toEqual([5, 10, 15]);
    expect(torques()).toEqual([6, 12, 18]);
    counting.resetState();
    expect(torques()).toEqual([5, 10, 15]);
  });

  // The learned actuator's history as the tracer writes it: the newest frame first, the
  // first after a reset filling every slot, and a read one call back.
  const history: ActuatorStateField[] = [
    { name: 'h', shape: [2, 1, 3], dtype: 'float32' },
    { name: 'h_length', shape: [1], dtype: 'float32' },
  ];
  const lagged = law(
    {
      inputs: ['pos', 'prev_h', 'prev_h_length'],
      outputs: ['torque', 'next_h', 'next_h_length'],
      initializers: [
        scalar('zero', 0),
        scalar('one', 1),
        scalar('full', 2),
        ints('rows', [1, -1, 1]),
        ints('front', [0]),
        ints('start', [0]),
        ints('stop', [-1]),
        ints('back', 1),
      ],
      nodes: [
        { op: 'Equal', inputs: ['prev_h_length', 'zero'], outputs: ['empty'] },
        { op: 'Reshape', inputs: ['empty', 'rows'], outputs: ['first'] },
        { op: 'Unsqueeze', inputs: ['pos', 'front'], outputs: ['frame'] },
        { op: 'Slice', inputs: ['prev_h', 'start', 'stop', 'front'], outputs: ['older'] },
        { op: 'Concat', inputs: ['frame', 'older'], outputs: ['shifted'], attributes: [{ name: 'axis', int: 0 }] },
        { op: 'Where', inputs: ['first', 'frame', 'shifted'], outputs: ['next_h'] },
        { op: 'Add', inputs: ['prev_h_length', 'one'], outputs: ['more'] },
        { op: 'Min', inputs: ['more', 'full'], outputs: ['next_h_length'] },
        { op: 'Gather', inputs: ['next_h', 'back'], outputs: ['torque'] },
      ],
    },
    3,
    history,
  );

  it("reads a history one call back, its first frame filling it after a reset", () => {
    expect(run(lagged, { pos: [1, 2, 3] })).toEqual([1, 2, 3]);
    expect(run(lagged, { pos: [4, 5, 6] })).toEqual([1, 2, 3]);
    expect(run(lagged, { pos: [7, 8, 9] })).toEqual([4, 5, 6]);
    lagged.resetState();
    expect(run(lagged, { pos: [-1, -2, -3] })).toEqual([-1, -2, -3]);
  });

  it('keeps no state for a law that reads none', () => {
    expect(law({ nodes: [{ op: 'Add', inputs: ['pos', 'vel'], outputs: ['torque'] }] }).keepsState).toBe(false);
  });

  it.each<[string, ModelSpec, ActuatorStateField[], RegExp]>([
    [
      'a state it is not given',
      { inputs: ['pos', 'prev_count'], nodes: [{ op: 'Mul', inputs: ['pos', 'prev_count'], outputs: ['torque'] }] },
      [],
      /reads "prev_count", which is none of pos, vel, pos_target, vel_target, effort_target\./,
    ],
    [
      'a state it never writes',
      { inputs: ['pos', 'prev_count'], nodes: [{ op: 'Mul', inputs: ['pos', 'prev_count'], outputs: ['torque'] }] },
      counter,
      /writes \["torque"\], not \["torque","next_count"\]/,
    ],
    [
      'a state of another shape',
      { inputs: ['pos', { name: 'prev_count', dims: [2] }], outputs: ['torque', 'next_count'], nodes: [] },
      counter,
      /reads "prev_count" of shape \[2\], where its state is \[1\]/,
    ],
    [
      'a state written in another shape',
      {
        inputs: ['pos', 'prev_count'],
        outputs: ['torque', 'next_count'],
        nodes: [
          { op: 'Mul', inputs: ['pos', 'prev_count'], outputs: ['torque'] },
          { op: 'Identity', inputs: ['pos'], outputs: ['next_count'] },
        ],
      },
      counter,
      /writes "next_count" of shape \[1, 3\], where its state is \[1\]/,
    ],
    [
      'a state of bools',
      { inputs: ['pos', 'prev_count'], outputs: ['torque', 'next_count'], nodes: [] },
      [{ name: 'count', shape: [1], dtype: 'bool' }],
      /holds bool values, where it carries float32 only/,
    ],
    [
      'a state started at the wrong number of values',
      { inputs: ['pos', 'prev_count'], outputs: ['torque', 'next_count'], nodes: [] },
      [{ name: 'count', shape: [1], init: [1, 2] }],
      /starts at 2 values, not 1/,
    ],
  ])('refuses %s', (_, spec, state, message) => {
    expect(() => law(spec, 3, state)).toThrow(message);
  });
});

describe('ActuatorGraph: refusals', () => {
  const ADD = { op: 'Add', inputs: ['pos', 'vel'], outputs: ['torque'] };

  it.each<[string, ModelSpec, RegExp]>([
    ['an input it does not feed', { inputs: ['pos', 'force'], nodes: [ADD] }, /reads "force", which is none of pos, vel/],
    [
      'shapes that do not broadcast',
      { initializers: [{ name: 'kp', dims: [2], values: [1, 2] }], nodes: [{ op: 'Mul', inputs: ['pos', 'kp'], outputs: ['torque'] }] },
      /Mul node reads shapes \[1, 3\] and \[2\], which do not broadcast/,
    ],
    [
      'a torque of another width',
      { initializers: [{ name: 'kp', dims: [2], values: [1, 2] }], nodes: [{ op: 'Identity', inputs: ['kp'], outputs: ['torque'] }] },
      /its torque has shape \[2\], neither one value per joint \(3\) nor one for all/,
    ],
    [
      'a torque down a column',
      { initializers: [{ name: 'kp', dims: [3, 1], values: [1, 2, 3] }], nodes: [{ op: 'Identity', inputs: ['kp'], outputs: ['torque'] }] },
      /shape \[3, 1\]/,
    ],
    [
      'an operator outside the set',
      { nodes: [{ op: 'CumSum', inputs: ['pos', 'vel'], outputs: ['torque'] }] },
      /uses CumSum, which an actuator law may not: it runs elementwise operators, dense layers and the reshapes/,
    ],
    [
      'a shape it would have to compute',
      {
        initializers: [{ name: 'shape', dims: [2], values: [1, 3] }],
        nodes: [{ op: 'Reshape', inputs: ['pos', 'shape'], outputs: ['torque'] }],
      },
      /reads "shape" as a shape, axes or indices, which only a constant of integers may be/,
    ],
    [
      'integers read as values',
      { initializers: [ints('k', [1, 2, 3])], nodes: [{ op: 'Add', inputs: ['pos', 'k'], outputs: ['torque'] }] },
      /reads integers "k" as values, where it computes floats and bools/,
    ],
    [
      'an input of another width',
      { inputs: [{ name: 'pos', dims: [1, 2] }, 'vel'], nodes: [ADD] },
      /reads "pos" of shape \[1, 2\], where it feeds one value per joint \(3\)/,
    ],
    [
      'an input of integers',
      { inputs: [{ name: 'pos', dataType: DATA_TYPE.INT64 }, 'vel'], nodes: [ADD] },
      /reads "pos" as data type 7, where it feeds floats/,
    ],
    [
      'a slice of a step of 0',
      {
        initializers: [ints('s', [0]), ints('e', [3]), ints('a', [1]), ints('z', [0])],
        nodes: [{ op: 'Slice', inputs: ['pos', 's', 'e', 'a', 'z'], outputs: ['torque'] }],
      },
      /slices by a step of 0/,
    ],
    [
      'a gather past its axis',
      { initializers: [ints('i', [3])], nodes: [{ op: 'Gather', inputs: ['pos', 'i'], outputs: ['torque'], attributes: [{ name: 'axis', int: 1 }] }] },
      /gathers index 3 of an axis of 3/,
    ],
    [
      'a reshape that loses values',
      { initializers: [ints('s', [2])], nodes: [{ op: 'Reshape', inputs: ['pos', 's'], outputs: ['torque'] }] },
      /turns \[1, 3\] into \[2\]/,
    ],
    [
      'a tensor past its limit of values',
      {
        initializers: [ints('wide', [2 ** 40, 3])],
        nodes: [{ op: 'Expand', inputs: ['pos', 'wide'], outputs: ['torque'] }],
      },
      /"torque" holds 3298534883328 values, over 262144/,
    ],
    [
      'tensors past the limit of values together',
      {
        initializers: [ints('wide', [Math.floor(LIMITS.tensorElements / 3), 3])],
        nodes: [
          ...[0, 1, 2, 3].map((i) => ({ op: 'Expand', inputs: ['pos', 'wide'], outputs: [`e${i}`] })),
          ADD,
        ],
      },
      /its tensors hold over 1048576 values/,
    ],
    ['another domain', { nodes: [{ ...ADD, domain: 'com.microsoft' }] }, /operator domain "com.microsoft"/],
    ['a second output', { outputs: ['torque', 'extra'], nodes: [ADD] }, /writes \["torque","extra"\], not \["torque"\]/],
    ['an output of another name', { outputs: ['effort'], nodes: [{ ...ADD, outputs: ['effort'] }] }, /not \["torque"\]/],
    ['an output nothing writes', { nodes: [{ ...ADD, outputs: ['sum'] }] }, /never writes "torque"/],
    [
      'a value read before it is written',
      { nodes: [{ op: 'Add', inputs: ['pos', 'later'], outputs: ['torque'] }] },
      /reads "later" before anything writes it/,
    ],
    [
      'a value written twice',
      { nodes: [ADD, ADD] },
      /writes "torque" twice/,
    ],
    ['an input overwritten', { nodes: [{ ...ADD, outputs: ['pos'] }] }, /writes "pos" twice/],
    [
      'a node of two outputs',
      { nodes: [{ op: 'Add', inputs: ['pos', 'vel'], outputs: ['torque', 'x'] }] },
      /Add node has 2 outputs/,
    ],
    [
      'a binary operator given one input',
      { nodes: [{ op: 'Sub', inputs: ['pos'], outputs: ['torque'] }] },
      /Sub node reads \["pos"\], where Sub takes 2/,
    ],
    [
      'Clip given four inputs',
      { nodes: [{ op: 'Clip', inputs: ['pos', 'vel', 'vel', 'vel'], outputs: ['torque'] }] },
      /where Clip takes 1 to 3/,
    ],
    [
      'a cast to int64',
      { nodes: [{ op: 'Cast', inputs: ['pos'], outputs: ['torque'], attributes: [{ name: 'to', int: DATA_TYPE.INT64 }] }] },
      /casts to data type 7/,
    ],
    [
      'a Constant of a string',
      { nodes: [{ op: 'Constant', inputs: [], outputs: ['torque'], attributes: [{ name: 'value_string', string: 'x' }] }] },
      /a Constant of a kind other than a float, bool or integer tensor/,
    ],
  ])('%s', (_, spec, message) => {
    expect(() => law(spec)).toThrow(message);
  });

  it('names the law in every error, a reader error included', () => {
    expect(() => ActuatorGraph.fromOnnx(new Uint8Array([0x08, 0x01]), 3, 'DcMotorActuator_0')).toThrow(
      /^Actuator "DcMotorActuator_0": ONNX model holds no graph\.$/,
    );
    expect(() => law({ nodes: [{ op: 'CumSum', inputs: ['pos', 'vel'], outputs: ['torque'] }] })).toThrow(/^Actuator "law": /);
  });

  it('refuses a law over no joints', () => {
    expect(() => law({ nodes: [ADD] }, 0)).toThrow(/drives 0 joints/);
  });
});
