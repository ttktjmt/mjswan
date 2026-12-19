/**
 * A texture reaches WebGL as MuJoCo's bytes, with no 2D canvas between them: this runs
 * without a DOM, so a canvas brought back fails here.
 */
import * as THREE from 'three';
import { beforeAll, describe, expect, it, vi } from 'vitest';

import { createSkyboxTexture, createTexture, linearCube } from '../textures';

type MainModule = import('mujoco').MainModule;
type MjModel = import('mujoco').MjModel;

const SIZE = 16;
const FLAT = { width: 16, height: 8 };
// Random marks make each face differ from its mirror and from the other faces.
const SCENE = `<mujoco>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0"
      mark="random" random="0.2" markrgb="1 0.5 0" width="${SIZE}" height="${6 * SIZE}"/>
    <texture name="box" type="cube" builtin="gradient" rgb1="0.9 0.2 0.1" rgb2="0.1 0.2 0.9"
      mark="random" random="0.2" markrgb="0 1 0" width="${SIZE}" height="${6 * SIZE}"/>
    <texture name="flat" type="2d" builtin="checker" rgb1="0.8 0.6 0.4" rgb2="0.2 0.3 0.1"
      mark="random" random="0.3" markrgb="1 1 1" width="${FLAT.width}" height="${FLAT.height}"/>
  </asset>
</mujoco>`;

let mujoco: MainModule;
let mjModel: MjModel;

beforeAll(async () => {
  const load = (await import('mujoco')).default;
  mujoco = await load();
  mjModel = (mujoco as unknown as { MjModel: { from_xml_string(s: string): never } }).MjModel.from_xml_string(SCENE);
});

/** `count` pixels of texture `texId` as MuJoCo stores them, from pixel `first`, as RGBA. */
function storedPixels(texId: number, first: number, count: number): Uint8Array {
  const start = Number(mjModel.tex_adr[texId]) + first * 3;
  const rgb = mjModel.tex_data.subarray(start, start + count * 3);
  const rgba = new Uint8Array(count * 4);
  for (let p = 0; p < count; p++) rgba.set([rgb[p * 3], rgb[p * 3 + 1], rgb[p * 3 + 2], 255], p * 4);
  return rgba;
}

/** MuJoCo's face `f` of texture `texId`, as RGBA. */
function storedFace(texId: number, f: number): Uint8Array {
  return storedPixels(texId, f * SIZE * SIZE, SIZE * SIZE);
}

/**
 * `image` scaled to `w` by `h`, each pixel the mean of the area it covers, worked out in 2D.
 * Counted in 1 / (width * w) across and 1 / (height * h) down, every edge is a whole number.
 */
function areaMeans(image: Uint8Array, width: number, height: number, w: number, h: number): Uint8Array {
  const overlap = (cell: number, from: number, pixel: number, to: number) =>
    Math.max(0, Math.min((cell + 1) * from, (pixel + 1) * to) - Math.max(cell * from, pixel * to));
  const out = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      for (let c = 0; c < 4; c++) {
        let sum = 0;
        for (let sy = 0; sy < height; sy++) {
          for (let sx = 0; sx < width; sx++) {
            sum += overlap(x, width, sx, w) * overlap(y, height, sy, h) * image[(sy * width + sx) * 4 + c];
          }
        }
        out[(y * w + x) * 4 + c] = Math.round(sum / (width * height));
      }
    }
  }
  return out;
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

  it('decode the sky Filament draws from the same bytes', () => {
    const sky = createSkyboxTexture(mujoco, mjModel)!;
    const linear = linearCube(sky);
    const [first] = facesOf(sky);
    const [half] = (linear.image as unknown as THREE.DataTexture[]).map(({ image }) => image.data as Uint16Array);
    const red = new THREE.Color().setRGB(first[0] / 255, 0, 0, THREE.SRGBColorSpace).r;
    expect(THREE.DataUtils.fromHalfFloat(half[0])).toBeCloseTo(red, 3);
  });
});

describe('a texture over the GPU\'s limit', () => {
  it('fits each face of a cube to the limit, in the same order', () => {
    const limits = { maxTextureSize: 1024, maxCubemapSize: SIZE / 2 };
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const cube = createTexture({ mujoco, mjModel, texId: 1, limits }) as THREE.CubeTexture;
    const sky = createSkyboxTexture(mujoco, mjModel, limits)!;
    warn.mockRestore();
    for (const face of [...facesOf(cube), ...facesOf(sky)]) expect(face).toHaveLength((SIZE / 2) ** 2 * 4);
    const half = (face: Uint8Array) => areaMeans(face, SIZE, SIZE, SIZE / 2, SIZE / 2);
    expect(facesOf(cube)).toEqual([3, 2, 0, 1, 4, 5].map((f) => half(storedFace(1, f))));
  });

  it('averages the part of the face each pixel covers, at a ratio that is not whole', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    // 16 to 12: a pixel takes one source pixel whole and a third of the next, or two thirds of two.
    const sky = createSkyboxTexture(mujoco, mjModel, { maxTextureSize: 1024, maxCubemapSize: 12 })!;
    expect(warn).toHaveBeenCalledTimes(1);
    warn.mockRestore();
    expect(facesOf(sky)).toEqual([0, 1, 2, 3, 4, 5].map((f) => areaMeans(mirrored(storedFace(0, f)), SIZE, SIZE, 12, 12)));
  });

  it('fits a 2D texture to its own limit, its sides in ratio', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const flat = createTexture({ mujoco, mjModel, texId: 2, limits: { maxTextureSize: 12, maxCubemapSize: 1024 } });
    warn.mockRestore();
    const { width, height } = FLAT;
    const { image } = flat as THREE.DataTexture;
    expect([image.width, image.height]).toEqual([12, 6]);
    expect(image.data).toEqual(areaMeans(storedPixels(2, 0, width * height), width, height, 12, 6));
  });

  it('keeps the mean colour at any ratio', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const flat = createTexture({ mujoco, mjModel, texId: 2, limits: { maxTextureSize: 5, maxCubemapSize: 1024 } });
    warn.mockRestore();
    const { image } = flat as THREE.DataTexture;
    expect([image.width, image.height]).toEqual([5, 3]);
    const mean = (data: Uint8Array, c: number) => data.filter((_, i) => i % 4 === c).reduce((a, b) => a + b, 0) / (data.length / 4);
    const stored = storedPixels(2, 0, FLAT.width * FLAT.height);
    for (let c = 0; c < 3; c++) expect(Math.abs(mean(image.data as Uint8Array, c) - mean(stored, c))).toBeLessThanOrEqual(0.5);
  });

  it('leaves one that fits as stored', () => {
    const limits = { maxTextureSize: FLAT.width, maxCubemapSize: SIZE };
    expect(facesOf(createSkyboxTexture(mujoco, mjModel, limits)!)).toEqual(facesOf(createSkyboxTexture(mujoco, mjModel)!));
    const flat = createTexture({ mujoco, mjModel, texId: 2, limits }) as THREE.DataTexture;
    expect(flat.image.data).toEqual(storedPixels(2, 0, FLAT.width * FLAT.height));
  });
});
