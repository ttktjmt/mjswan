import * as THREE from 'three';
import { beforeAll, describe, expect, it, vi } from 'vitest';

import { createTendonState, snapshotTendons, TENDON_RGB } from '../../scene/tendons';
import { activationColors, DEFAULT_MUSCLE_VIEW, hexToMuscleRgb, mergeMuscleView, muscleRgbToHex, Muscles } from '../muscles';
import { MUSCLE_ACTIVE, MUSCLE_RELAXED, MUSCLE_UNIFORM, PATH_ACTIVE, PATH_RELAXED } from '../tubes';
import fixture from './fixtures/tubes.json';

type MainModule = import('mujoco').MainModule;
type MjModel = import('mujoco').MjModel;
type MjData = import('mujoco').MjData;

let mujoco: MainModule;

beforeAll(async () => {
  mujoco = await (await import('mujoco')).default();
});

function compile(xml: string): { model: MjModel; data: MjData } {
  const model = (mujoco as unknown as { MjModel: { from_xml_string(s: string): MjModel } })
    .MjModel.from_xml_string(xml);
  const data = new (mujoco as unknown as { MjData: new (m: MjModel) => MjData }).MjData(model);
  mujoco.mj_forward(model, data);
  return { model, data };
}

// Only `flexor` is a muscle MyoSuite draws: `ligament` is passive, `fixed` has one element
// and the last muscle acts on a joint.
const ARM = `<mujoco><worldbody>
  <body><geom size="0.05"/><site name="origin" pos="0 0 0.1"/>
    <body pos="0 0 0.3"><joint name="elbow" axis="0 1 0" range="-90 90"/><geom size="0.05"/><site name="insertion" pos="0.05 0 0"/></body>
  </body></worldbody>
  <tendon>
    <spatial name="ligament"><site site="origin"/><site site="insertion"/></spatial>
    <spatial name="flexor"><site site="origin"/><site site="insertion"/></spatial>
    <fixed name="fixed"><joint joint="elbow" coef="1"/></fixed>
  </tendon>
  <actuator><muscle tendon="flexor"/><muscle tendon="fixed"/><muscle joint="elbow"/></actuator>
</mujoco>`;
const LIGAMENT = 0;
const FLEXOR = 1;

const rgbOf = (muscles: Muscles, tendon: number) => Array.from(muscles.paint.rgb.subarray(3 * tendon, 3 * tendon + 3));
const close = (actual: number[], expected: readonly number[]) =>
  actual.forEach((v, i) => expect(v).toBeCloseTo(expected[i], 6));

const NORMAL = DEFAULT_MUSCLE_VIEW;
const VOLUMETRIC = { ...DEFAULT_MUSCLE_VIEW, type: 'volumetric' } as const;
const lerp = (from: readonly number[], to: readonly number[], a: number) => from.map((f, c) => f + (to[c] - f) * a);

describe('Muscles', () => {
  it("draws only MyoSuite's muscles, as every other tendon until coloured by activation", () => {
    const { model, data } = compile(ARM);
    const muscles = Muscles.create(mujoco, model, new THREE.Group())!;
    expect(muscles.count).toBe(1);

    muscles.setView(NORMAL);
    data.act[model.actuator_actadr[0]] = 0.5;
    muscles.update(data);
    close(rgbOf(muscles, FLEXOR), TENDON_RGB);

    // No forward between the switches, as when paused: the last activation still stands.
    muscles.setView({ ...NORMAL, activationColor: true });
    close(rgbOf(muscles, FLEXOR), lerp(PATH_RELAXED, PATH_ACTIVE, 0.5 ** 0.25));
    close(rgbOf(muscles, LIGAMENT), TENDON_RGB);

    muscles.setView({ ...NORMAL, activationColor: true, relaxedRgb: [0, 0, 1], activeRgb: [1, 0, 0] });
    close(rgbOf(muscles, FLEXOR), lerp([0, 0, 1], [1, 0, 0], 0.5 ** 0.25));
    data.act[model.actuator_actadr[0]] = 1;
    muscles.update(data);
    close(rgbOf(muscles, FLEXOR), [1, 0, 0]);

    muscles.setView(NORMAL);
    close(rgbOf(muscles, FLEXOR), TENDON_RGB);
    model.delete();
    data.delete();
  });

  it('draws a tube per pulley branch in place of each muscle tendon', () => {
    const { model, data } = compile(fixture.xml);
    const root = new THREE.Group();
    const muscles = Muscles.create(mujoco, model, root)!;
    const tendons = fixture.actuators.map((a) => model.actuator_trnid[2 * a]);
    const snapshot = createTendonState();
    muscles.setView(VOLUMETRIC);
    expect(tendons.every((t) => muscles.paint.hidden[t] === 1)).toBe(true);
    muscles.update(data);
    snapshotTendons(data, snapshot);
    muscles.commit(snapshot);
    // Six tubes of 12-point rings: the extensor's three branches and one for each other muscle.
    const positions = (root.getObjectByProperty('type', 'Mesh') as THREE.Mesh).geometry.getAttribute('position');
    expect(positions.count).toBe(6 * (32 * 12 + 2));
    const nearest = Math.min(...Array.from({ length: positions.count }, (_, v) => Math.hypot(positions.getX(v), positions.getY(v), positions.getZ(v))));
    expect(nearest).toBeGreaterThan(0.03);

    // A skin that hides the tendons hides the tubes with them.
    muscles.setDrawn(false);
    expect(root.children.every((child) => !child.visible)).toBe(true);
    muscles.setDrawn(true);
    expect(root.children.some((child) => child.visible)).toBe(true);

    muscles.setView(NORMAL);
    expect(root.children.every((child) => !child.visible)).toBe(true);
    expect(tendons.every((t) => muscles.paint.hidden[t] === 0)).toBe(true);
    muscles.dispose();
    expect(root.children).toHaveLength(0);
    model.delete();
    data.delete();
  });

  it('colours the tubes by activation, or MyoSuite red without; filled each frame only by activation', () => {
    const { model, data } = compile(fixture.xml);
    const root = new THREE.Group();
    const muscles = Muscles.create(mujoco, model, root)!;
    const snapshot = createTendonState();
    const frame = () => {
      muscles.update(data);
      snapshotTendons(data, snapshot);
      muscles.commit(snapshot);
    };
    const colors = () => (root.getObjectByProperty('type', 'Mesh') as THREE.Mesh).geometry.getAttribute('color') as THREE.BufferAttribute;
    const colour = () => [colors().getX(0), colors().getY(0), colors().getZ(0)];
    for (const a of fixture.actuators) data.act[model.actuator_actadr[a]] = 0.5;

    muscles.setView(VOLUMETRIC);
    frame();
    colour().forEach((v, c) => expect(v).toBeCloseTo(MUSCLE_UNIFORM[c], 2));
    const version = colors().version;
    frame();
    expect(colors().version).toBe(version);

    // No forward between the switches, as when paused.
    muscles.setView({ ...VOLUMETRIC, activationColor: true });
    colour().forEach((v, c) => expect(v).toBeCloseTo(lerp(MUSCLE_RELAXED, MUSCLE_ACTIVE, 0.5)[c], 2));
    frame();
    expect(colors().version).toBeGreaterThan(version + 1);

    muscles.setView({ ...VOLUMETRIC, activationColor: true, relaxedRgb: [0, 0, 1], activeRgb: [1, 0, 0] });
    colour().forEach((v, c) => expect(v).toBeCloseTo([0.5, 0, 0.5][c], 2));
    model.delete();
    data.delete();
  });

  it('is none for a model without a muscle to draw', () => {
    const { model, data } = compile('<mujoco><worldbody><geom size="0.1"/></worldbody></mujoco>');
    expect(Muscles.create(mujoco, model, new THREE.Group())).toBeNull();
    model.delete();
    data.delete();
  });
});

describe('mergeMuscleView', () => {
  it('keeps the base where a value is left out or unknown', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const view = mergeMuscleView(DEFAULT_MUSCLE_VIEW, {
      activationColor: true,
      type: 'paths' as 'normal',
      scale: -1,
      relaxedRgb: [2, 0, 0],
    });
    expect(view).toEqual({ ...DEFAULT_MUSCLE_VIEW, activationColor: true });
    // The state hands the view out: a host writing to it must not change the drawing.
    expect(Object.isFrozen(view)).toBe(true);
    expect(warn).toHaveBeenCalledTimes(3);
    warn.mockRestore();
  });

  it('changes the type and the colours independently, null back to MyoSuite', () => {
    const blue = mergeMuscleView(DEFAULT_MUSCLE_VIEW, { activationColor: true, activeRgb: [0.1, 0.4, 0.9] });
    expect(Object.isFrozen(blue.activeRgb)).toBe(true);
    const tubes = mergeMuscleView(blue, { type: 'volumetric' });
    expect(tubes).toEqual({ ...blue, type: 'volumetric' });
    expect(activationColors(tubes)).toEqual([MUSCLE_RELAXED, [0.1, 0.4, 0.9]]);
    expect(activationColors(mergeMuscleView(tubes, { type: 'normal', activeRgb: null }))).toEqual([PATH_RELAXED, PATH_ACTIVE]);
  });
});

describe('muscle colour hex', () => {
  it('reads and writes the colour as written, as an rgba is drawn', () => {
    expect(hexToMuscleRgb('#ff0000')).toEqual([1, 0, 0]);
    expect(muscleRgbToHex(MUSCLE_UNIFORM)).toBe('#6b1c1a');
    expect(hexToMuscleRgb('not a colour')).toBeNull();
    expect(hexToMuscleRgb('#f00')).toBeNull();
    for (const rgb of [[0.42, 0.11, 0.1], [0, 0, 0], [1, 1, 1], [0.1, 0.4, 0.9]]) {
      const roundTrip = hexToMuscleRgb(muscleRgbToHex(rgb))!;
      roundTrip.forEach((v, c) => expect(v).toBeCloseTo(rgb[c], 2));
    }
  });
});
