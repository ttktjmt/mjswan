/**
 * A cube texture reaches WebGL as MuJoCo's bytes, with no 2D canvas between them: this runs
 * without a DOM, so a canvas brought back fails here.
 */
import * as THREE from 'three';
import { beforeAll, describe, expect, it } from 'vitest';

import { createSkyboxTexture, createTexture, linearCube } from '../textures';

type MainModule = import('mujoco').MainModule;
type MjModel = import('mujoco').MjModel;

const SIZE = 16;
// Random marks make each face differ from its mirror and from the other faces.
const SCENE = `<mujoco>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0"
      mark="random" random="0.2" markrgb="1 0.5 0" width="${SIZE}" height="${6 * SIZE}"/>
    <texture name="box" type="cube" builtin="gradient" rgb1="0.9 0.2 0.1" rgb2="0.1 0.2 0.9"
      mark="random" random="0.2" markrgb="0 1 0" width="${SIZE}" height="${6 * SIZE}"/>
  </asset>
</mujoco>`;

let mujoco: MainModule;
let mjModel: MjModel;

beforeAll(async () => {
  const load = (await import('mujoco')).default;
  mujoco = await load();
  mjModel = (mujoco as unknown as { MjModel: { from_xml_string(s: string): never } }).MjModel.from_xml_string(SCENE);
});

/** MuJoCo's face `f` of texture `texId`, as RGBA. */
function storedFace(texId: number, f: number): Uint8Array {
  const start = Number(mjModel.tex_adr[texId]) + f * SIZE * SIZE * 3;
  const rgb = mjModel.tex_data.subarray(start, start + SIZE * SIZE * 3);
  const rgba = new Uint8Array(SIZE * SIZE * 4);
  for (let p = 0; p < SIZE * SIZE; p++) rgba.set([rgb[p * 3], rgb[p * 3 + 1], rgb[p * 3 + 2], 255], p * 4);
  return rgba;
}

function mirrored(face: Uint8Array): Uint8Array {
  const out = new Uint8Array(face.length);
  for (let r = 0; r < SIZE; r++) {
    for (let c = 0; c < SIZE; c++) {
      out.set(face.subarray((r * SIZE + c) * 4, (r * SIZE + c) * 4 + 4), (r * SIZE + SIZE - 1 - c) * 4);
    }
  }
  return out;
}

function facesOf(cube: THREE.CubeTexture): Uint8Array[] {
  return (cube.image as unknown as THREE.DataTexture[]).map(({ image }) => image.data as Uint8Array);
}

describe('cube textures', () => {
  it("give the skybox MuJoCo's faces in its order, each mirrored", () => {
    const sky = createSkyboxTexture(mujoco, mjModel)!;
    const faces = facesOf(sky);
    expect(faces).toHaveLength(6);
    for (let f = 0; f < 6; f++) {
      expect(storedFace(0, f)).not.toEqual(mirrored(storedFace(0, f)));
      expect(faces[f]).toEqual(mirrored(storedFace(0, f)));
    }
  });

  it("give a cube material three's face order, unmirrored", () => {
    const cube = createTexture({ mujoco, mjModel, texId: 1 }) as THREE.CubeTexture;
    expect(facesOf(cube)).toEqual([3, 2, 0, 1, 4, 5].map((f) => storedFace(1, f)));
    const box = createTexture({ mujoco, mjModel, texId: 1, cubeFaceOrder: [0, 1, 2, 3, 4, 5] }) as THREE.CubeTexture;
    expect(facesOf(box)).toEqual([0, 1, 2, 3, 4, 5].map((f) => storedFace(1, f)));
  });

  it('fit the device cube size limit and keep the face order', () => {
    const limit = SIZE / 2;
    const cube = createTexture({ mujoco, mjModel, texId: 1, maxCubemapSize: limit }) as THREE.CubeTexture;
    const sky = createSkyboxTexture(mujoco, mjModel, limit)!;

    for (const texture of [cube, sky]) {
      for (const face of texture.image as unknown as THREE.DataTexture[]) {
        expect(face.image.width).toBe(limit);
        expect(face.image.height).toBe(limit);
      }
    }

    for (const [i, sourceFace] of [3, 2, 0, 1, 4, 5].entries()) {
      const input = storedFace(1, sourceFace);
      const sourceOffset = (SIZE + 1) * 4;
      expect(facesOf(cube)[i].slice(0, 4)).toEqual(input.slice(sourceOffset, sourceOffset + 4));
    }
  });

  it('decode the sky Filament draws from the same bytes', () => {
    const sky = createSkyboxTexture(mujoco, mjModel)!;
    const linear = linearCube(sky);
    const [first] = facesOf(sky);
    const [half] = (linear.image as unknown as THREE.DataTexture[]).map(({ image }) => image.data as Uint16Array);
    const red = new THREE.Color().setRGB(first[0] / 255, 0, 0, THREE.SRGBColorSpace).r;
    expect(THREE.DataUtils.fromHalfFloat(half[0])).toBeCloseTo(red, 3);
  });
});
