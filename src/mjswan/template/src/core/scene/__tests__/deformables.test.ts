/** Flexes and skins against the triangles MuJoCo's own renderer is handed (`mjv_updateScene`). */
import * as THREE from 'three';
import { afterEach, beforeAll, describe, expect, it } from 'vitest';

import type { Deformables } from '../deformables';
import { MODEL_SKIN_LAYER, geomGroupLayer } from '../layers';
import { loadSceneFromURL } from '../scene';

type MainModule = import('mujoco').MainModule;
type MjModel = import('mujoco').MjModel;
type MjData = import('mujoco').MjData;
type MjvScene = import('mujoco').MjvScene;

const world = (body: string) => `<mujoco>
  <option timestep="0.002"/>
  <asset>
    <texture name="check" type="2d" builtin="checker" rgb1="1 0 0" rgb2="0 0 1" width="16" height="16"/>
    <material name="print" texture="check" texrepeat="2 3" rgba="0.9 0.8 0.7 1"/>
  </asset>
  <worldbody>${body}</worldbody>
</mujoco>`;

const CLOTH = `<flexcomp name="cloth" type="grid" count="5 4 1" spacing="0.1 0.1 0.1" dim="2"
  radius="0.01" mass="1" pos="0 0 1"><pin id="0 3"/></flexcomp>`;
const SOLID = `<flexcomp name="solid" type="grid" count="3 3 3" spacing="0.1 0.1 0.1" dim="3"
  radius="0.01" mass="1" pos="0 0 1"><pin id="0"/></flexcomp>`;
const ROPE = `<flexcomp name="rope" type="grid" count="5 1 1" spacing="0.1 0.1 0.1" dim="1"
  radius="0.01" mass="1" pos="0 0 1"><pin id="0"/></flexcomp>`;

/** A square of two triangles, half its corners on each of two hinged bodies bound turned. */
const SKIN = `<mujoco>
  <worldbody>
    <body name="a" pos="0 0 1" euler="0 0 30"><joint axis="1 0 0"/><geom size="0.02" pos="0 0.05 0"/></body>
    <body name="b" pos="0.2 0 1"><joint axis="0 1 0"/><geom size="0.02" pos="0.05 0 0"/></body>
  </worldbody>
  <deformable>
    <skin name="s" rgba="0.2 0.4 0.6 1" inflate="0.01" vertex="0 0 1  0.2 0 1  0.2 0.2 1  0 0.2 1" face="0 1 2  0 2 3">
      <bone body="a" bindpos="0 0 1" bindquat="0.9659258 0 0 0.2588190" vertid="0 3 2" vertweight="1 1 0.4"/>
      <bone body="b" bindpos="0.2 0 1" bindquat="1 0 0 0" vertid="1 2" vertweight="1 0.6"/>
    </skin>
  </deformable>
</mujoco>`;

let mujoco: MainModule;
const held: { delete(): void }[] = [];

beforeAll(async () => {
  mujoco = await (await import('mujoco')).default();
  try {
    mujoco.FS.mkdir('/working');
  } catch {
    // Already there.
  }
});

afterEach(() => held.splice(0).forEach((o) => o.delete()));

interface Loaded {
  model: MjModel;
  root: THREE.Group;
  deformables: Deformables | null | undefined;
  /** What MuJoCo draws of the same state. */
  drawn: MjvScene;
}

/** The scene after `steps`, drawn by both. */
async function load(xml: string, steps = 60): Promise<Loaded> {
  mujoco.FS.writeFile('/working/deformables.xml', xml);
  const parent: { scene: THREE.Scene; mujocoRoot?: THREE.Group } = { scene: new THREE.Scene() };
  const [model, data]: [MjModel, MjData, ...unknown[]] = await loadSceneFromURL(mujoco, 'deformables.xml', parent);
  for (let i = 0; i < steps; i++) mujoco.mj_step(model, data);
  mujoco.mj_forward(model, data);
  const root = parent.mujocoRoot!;
  const deformables = root.deformables;
  deformables?.snapshot(data);
  deformables?.update();

  const drawn = new mujoco.MjvScene(model, 200);
  const [option, perturb, camera] = [new mujoco.MjvOption(), new mujoco.MjvPerturb(), new mujoco.MjvCamera()];
  mujoco.mjv_defaultOption(option);
  mujoco.mjv_updateScene(model, data, option, perturb, camera, mujoco.mjtCatBit.mjCAT_ALL.value, drawn);
  held.push(option, perturb, camera, drawn, data, model);
  return { model, root, deformables, drawn };
}

const meshesOf = (root: THREE.Group) => root.children.filter((child) => child.userData.deformable) as THREE.Mesh[];

/** MuJoCo's xyz as three.js places it. */
const yUp = (xyz: ArrayLike<number>, i: number) => [xyz[3 * i], xyz[3 * i + 2], -xyz[3 * i + 1]];

/** A triangle by its corners, wherever it starts: the same winding gives the same key. */
function keyed(corners: number[][]): string {
  const named = corners.map((corner) => corner.map((v) => (Math.round(v * 1e4) || 0).toString()).join(','));
  const first = named.indexOf([...named].sort()[0]);
  return [0, 1, 2].map((k) => named[(first + k) % 3]).join(' ');
}

function drawnTriangles(mesh: THREE.Mesh): string[] {
  const { position } = mesh.geometry.attributes;
  const index = mesh.geometry.index!;
  return Array.from({ length: index.count / 3 }, (_, t) =>
    keyed([0, 1, 2].map((c) => new THREE.Vector3().fromBufferAttribute(position, index.getX(3 * t + c)).toArray())),
  ).sort();
}

const mujocoTriangles = (scene: MjvScene, f = 0): string[] =>
  Array.from({ length: scene.flexfaceused[f] }, (_, t) =>
    keyed([0, 1, 2].map((c) => yUp(scene.flexface, 3 * (scene.flexfaceadr[f] + t) + c))),
  ).sort();

describe('flexes', () => {
  it.each([
    ['cloth, both faces and its rim', CLOTH],
    ['a soft solid, its outside', SOLID],
  ])('draws the triangles MuJoCo does: %s', async (_, flex) => {
    const { root, drawn } = await load(world(flex));
    const [mesh] = meshesOf(root);
    expect(drawnTriangles(mesh)).toEqual(mujocoTriangles(drawn));
  });

  it('draws each of several', async () => {
    const wide = CLOTH.replace('"cloth"', '"wide"').replace('5 4 1', '3 7 1');
    const flexes = [CLOTH, SOLID, wide].map((flex, i) => flex.replace('pos="0 0 1"', `pos="${i} 0 1"`));
    const { root, drawn } = await load(world(flexes.join('')));
    expect(meshesOf(root).map(drawnTriangles)).toEqual(flexes.map((_, f) => mujocoTriangles(drawn, f)));
  });

  it("smooths a cloth's faces as MuJoCo does", async () => {
    const { model, root, drawn } = await load(world(CLOTH));
    const { position, normal } = meshesOf(root)[0].geometry.attributes;
    const expected = new Map<string, number[]>();
    const name = (xyz: number[]) => xyz.map((v) => Math.round(v * 1e4) || 0).join(',');
    // MuJoCo writes the faces first, then a flat rim.
    for (let i = 0; i < 6 * model.flex_elemnum[0]; i++) {
      expected.set(name(yUp(drawn.flexface, i)), yUp(drawn.flexnormal, i));
    }
    for (let i = 0; i < 2 * model.flex_vertnum[0]; i++) {
      const at = expected.get(name([position.getX(i), position.getY(i), position.getZ(i)]));
      expect(at).toBeDefined();
      at!.forEach((v, k) => expect(normal.array[3 * i + k]).toBeCloseTo(v, 4));
    }
  });

  it('draws a rope along its elements', async () => {
    const { model, root, drawn } = await load(world(ROPE));
    const [cylinders, spheres] = meshesOf(root) as THREE.InstancedMesh[];
    expect([cylinders.count, spheres.count]).toEqual([model.flex_elemnum[0], model.flex_vertnum[0]]);
    const matrix = new THREE.Matrix4();
    for (let e = 0; e < cylinders.count; e++) {
      const [a, b] = [0, 1].map((k) => new THREE.Vector3(...yUp(drawn.flexvert, model.flex_elem[2 * e + k])));
      cylinders.getMatrixAt(e, matrix);
      expect(new THREE.Vector3(0, -0.5, 0).applyMatrix4(matrix).distanceTo(a)).toBeLessThan(1e-6);
      expect(new THREE.Vector3(0, 0.5, 0).applyMatrix4(matrix).distanceTo(b)).toBeLessThan(1e-6);
    }
  });

  it("takes its material's colour and texture as a geom does", async () => {
    const { root } = await load(world(CLOTH.replace('<flexcomp', '<flexcomp material="print"')));
    const material = meshesOf(root)[0].material as THREE.MeshPhysicalMaterial;
    material.userData.rgba.forEach((v: number, k: number) => expect(v).toBeCloseTo([0.9, 0.8, 0.7][k], 6));
    expect(material.map?.repeat.toArray()).toEqual([2, 3]);
  });

  it('lays the texture by the coordinates of each corner', async () => {
    const flex = `<deformable><flex name="f" dim="2" material="print" body="p q r" vertex="0 0 0  0 0 0  0 0 0"
      element="0 1 2" texcoord="0 0  1 0  0 1" radius="0.01"/></deformable>`;
    const bodies = ['0 0 1', '0.1 0 1', '0 0.1 1'].map(
      (pos, i) => `<body name="${'pqr'[i]}" pos="${pos}"><joint type="slide"/><geom size="0.01"/></body>`,
    );
    const { root } = await load(world(bodies.join('')).replace('</mujoco>', `${flex}</mujoco>`), 0);
    const uv = Array.from(meshesOf(root)[0].geometry.attributes.uv.array);
    // One face, the other, then the rim's four corners to an edge.
    expect(uv.slice(0, 12)).toEqual([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]);
    expect(uv).toHaveLength(2 * (3 + 3 + 4 * 3));
  });
});

describe('skins', () => {
  it('follows its bones and inflates as MuJoCo does', async () => {
    const { root, drawn } = await load(SKIN);
    const { position, normal } = meshesOf(root)[0].geometry.attributes;
    expect(position.count).toBe(4);
    for (let v = 0; v < 4; v++) {
      yUp(drawn.skinvert, v).forEach((x, k) => expect(position.array[3 * v + k]).toBeCloseTo(x, 5));
      yUp(drawn.skinnormal, v).forEach((x, k) => expect(normal.array[3 * v + k]).toBeCloseTo(x, 4));
    }
  });

  it('casts its shadow from both sides, without striping itself', async () => {
    const [mesh] = meshesOf((await load(SKIN)).root);
    expect((mesh.material as THREE.Material).shadowSide).toBe(THREE.DoubleSide);
    expect([mesh.castShadow, mesh.receiveShadow]).toEqual([true, false]);
  });
});

describe('what hangs on a robot', () => {
  const skinOn = (...bodies: string[]) => `<skin vertex="0 0 1  0.2 0 1  0.2 0.2 1" face="0 1 2">
    ${bodies.map((body) => `<bone body="${body}" bindpos="0 0 1" bindquat="1 0 0 0" vertid="0 1 2" vertweight="1 1 1"/>`).join('')}
  </skin>`;
  // Interpolated from eight nodes, which its vertices follow instead of bodies of their own.
  const SOFT = SOLID.replace('dim="3"', 'dim="3" dof="trilinear"').replace('<pin id="0"/>', '<contact selfcollide="none"/>');

  it('leaves out what also hangs on something else', async () => {
    const { model, root, deformables } = await load(
      world(`<body name="robot" pos="0 0 2"><freejoint/><geom size="0.1"/>
          <body name="arm" pos="0.2 0 0"><joint/><geom size="0.1"/></body>${CLOTH}${SOFT}
        </body>
        <body name="other" pos="3 0 1"><freejoint/><geom size="0.1"/></body>${CLOTH.replace('"cloth"', '"flag"')}`).replace(
        '</mujoco>',
        `<deformable>${skinOn('robot', 'arm')}${skinOn('arm', 'other')}</deformable></mujoco>`,
      ),
      0,
    );
    const robot = Array.from({ length: model.nbody }, (_, b) => b).filter(
      (b) => model.body_rootid[b] === model.body('robot').id,
    );
    const [cloth, soft, , shell] = meshesOf(root);
    expect(deformables!.meshesOn(robot).map((mesh) => mesh.uuid)).toEqual([cloth, soft, shell].map((mesh) => mesh.uuid));
  });
});

describe('layers', () => {
  const layersOf = async (xml: string) => {
    const { mask } = meshesOf((await load(xml, 0)).root)[0].layers;
    return Array.from({ length: 32 }, (_, layer) => layer).filter((layer) => mask & (1 << layer));
  };

  it("puts a flex on its group's, for a camera sensor", async () => {
    expect(await layersOf(world(CLOTH.replace('<flexcomp', '<flexcomp group="2"')))).toEqual([0, geomGroupLayer(2)]);
  });

  it("keeps a skin off every group's: mujoco_warp draws a sensor none", async () => {
    expect(await layersOf(SKIN)).toEqual([0, MODEL_SKIN_LAYER]);
  });
});

describe('a model with nothing deformable to draw', () => {
  it('gets no meshes and nothing to copy each step', async () => {
    const { root, deformables } = await load(world('<geom size="0.1"/>'), 0);
    expect(deformables).toBeNull();
    expect(meshesOf(root)).toEqual([]);
  });

  it.each([
    ['in a group the viewer hides', '<flexcomp group="3"'],
    ['fully transparent', '<flexcomp rgba="1 1 1 0"'],
  ])('holds for a flex %s', async (_, tag) => {
    const { deformables } = await load(world(CLOTH.replace('<flexcomp', tag)), 0);
    expect(deformables).toBeNull();
  });
});
