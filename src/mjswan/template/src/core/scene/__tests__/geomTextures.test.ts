/**
 * A texture is built once a scene load, however many geoms use it: building one over the
 * GPU's limit reads every source pixel to shrink it.
 */
import * as THREE from 'three';
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';

import { loadSceneFromURL } from '../scene';

type MainModule = import('mujoco').MainModule;

const SCENE = `<mujoco>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="1 0 0" rgb2="0 0 1" width="64" height="32"/>
    <texture name="cube" type="cube" builtin="checker" rgb1="1 1 0" rgb2="0 1 1" width="16" height="16"/>
    <material name="tiled" texture="grid" texrepeat="2 3"/>
    <material name="plain" texture="grid"/>
    <material name="shiny" texture="cube"/>
  </asset>
  <worldbody>
    <geom type="box" size="0.1 0.1 0.1" material="tiled"/>
    <geom type="sphere" size="0.1" pos="1 0 0" material="tiled"/>
    <geom type="sphere" size="0.1" pos="2 0 0" material="plain"/>
    <geom type="sphere" size="0.1" pos="3 0 0" material="shiny"/>
    <geom type="capsule" size="0.1 0.1" pos="4 0 0" material="shiny"/>
  </worldbody>
</mujoco>`;

const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
let materials: THREE.MeshPhysicalMaterial[];

beforeAll(async () => {
  const load = (await import('mujoco')).default;
  const mujoco: MainModule = await load();
  try {
    mujoco.FS.mkdir('/working');
  } catch {
    // Already there.
  }
  mujoco.FS.writeFile('/working/geom_textures.xml', SCENE);
  const [, , bodies] = await loadSceneFromURL(
    mujoco,
    'geom_textures.xml',
    { scene: new THREE.Scene() },
    { maxTextureSize: 32, maxCubemapSize: Infinity },
  );
  // Geoms are numbered in the order the scene writes them.
  materials = [];
  for (const body of Object.values(bodies)) {
    body.traverse((child) => {
      const geomId = child.userData.geomId as number | undefined;
      if (geomId !== undefined) materials[geomId] = (child as THREE.Mesh).material as THREE.MeshPhysicalMaterial;
    });
  }
});

afterAll(() => warn.mockRestore());

describe('textures shared by geoms', () => {
  it('shrinks a texture over the limit once, however many geoms use it', () => {
    const shrunk = warn.mock.calls.filter(([message]) => /^Texture \d+ is 64x32/.test(String(message)));
    expect(shrunk).toHaveLength(1);
    expect(materials[0].map?.image).toMatchObject({ width: 32, height: 16 });
  });

  it('gives the geoms of one material the same texture', () => {
    expect(materials[1].map).toBe(materials[0].map);
    expect(materials[0].map?.repeat.toArray()).toEqual([2, 3]);
  });

  it("gives another material its own repeat over the same bytes", () => {
    const [tiled, plain] = [materials[0].map!, materials[2].map!];
    expect(plain).not.toBe(tiled);
    expect(plain.source).toBe(tiled.source);
    expect(plain.repeat.toArray()).toEqual([1, 1]);
    expect([plain.wrapS, plain.wrapT]).toEqual([THREE.RepeatWrapping, THREE.RepeatWrapping]);
  });

  it('gives every geom the same cube texture', () => {
    expect(materials[3].envMap).toBeInstanceOf(THREE.CubeTexture);
    expect(materials[4].envMap).toBe(materials[3].envMap);
  });
});
