import * as THREE from 'three';
import type { MjData, MjModel } from 'mujoco';
import { colorAsRgba } from './graphics';
import { getPosition } from './scene';

export interface TendonMeshes {
  cylinders: THREE.InstancedMesh;
  spheres: THREE.InstancedMesh;
}

/** Every tendon's colour unless painted, as a geom's `rgba` is read. */
export const TENDON_RGB = [0.8, 0.3, 0.3] as const;

/** Per-tendon colours, for a model whose muscles are drawn their own way (`Muscles`). */
export interface TendonPaint {
  /** RGB per tendon, as a geom's `rgba` is read. */
  rgb: Float32Array;
  /** 1 for a tendon drawn elsewhere, as a muscle tube. */
  hidden: Uint8Array;
}

/** The tendon paths as the last snapshot left them. */
export interface TendonState {
  wrapXpos: Float64Array;
  wrapObj: Int32Array;
  wrapadr: Int32Array;
  wrapnum: Int32Array;
  stale: boolean;
}

/** A pulley's `wrap_obj`: its point is the origin, joining nothing. */
const PULLEY = -2;

const UP = new THREE.Vector3(0, 1, 0);
const IDENTITY = new THREE.Quaternion();
const start = new THREE.Vector3();
const end = new THREE.Vector3();
const middle = new THREE.Vector3();
const direction = new THREE.Vector3();
const scale = new THREE.Vector3();
const rotation = new THREE.Quaternion();
const matrix = new THREE.Matrix4();
const color = new THREE.Color();

/** `target` as the matrix that takes a unit cylinder to one of radius `r` from `from` to `to`. */
export function segmentMatrix(from: THREE.Vector3, to: THREE.Vector3, r: number, target: THREE.Matrix4): THREE.Matrix4 {
  return target.compose(
    middle.addVectors(from, to).multiplyScalar(0.5),
    rotation.setFromUnitVectors(UP, direction.subVectors(to, from).normalize()),
    scale.set(r, from.distanceTo(to), r)
  );
}

export function createTendonMeshes(mujocoRoot: THREE.Group, mjModel: MjModel): TendonMeshes {
  const tendonMat = colorAsRgba(new THREE.MeshPhongMaterial({ color: new THREE.Color(...TENDON_RGB) }));

  // A geom a tendon wraps puts two points on its path, so the paths hold up to 2 * nwrap.
  const capacity = 2 * mjModel.nwrap;

  const cylinders = new THREE.InstancedMesh(new THREE.CylinderGeometry(1, 1, 1), tendonMat, capacity);
  cylinders.receiveShadow = true;
  cylinders.castShadow = true;
  cylinders.count = 0;
  cylinders.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  cylinders.computeBoundingSphere();
  mujocoRoot.add(cylinders);

  const spheres = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 10, 10), tendonMat, capacity);
  spheres.receiveShadow = true;
  spheres.castShadow = true;
  spheres.count = 0;
  spheres.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  spheres.computeBoundingSphere();
  mujocoRoot.add(spheres);

  mujocoRoot.cylinders = cylinders;
  mujocoRoot.spheres = spheres;

  return { cylinders, spheres };
}

/** Copies the paths `mjData` holds: cheap enough for every physics step. */
export function snapshotTendons(mjData: MjData, state: TendonState): void {
  state.wrapXpos = copy(mjData.wrap_xpos, state.wrapXpos);
  state.wrapObj = copy(mjData.wrap_obj, state.wrapObj);
  state.wrapadr = copy(mjData.ten_wrapadr, state.wrapadr);
  state.wrapnum = copy(mjData.ten_wrapnum, state.wrapnum);
  state.stale = true;
}

/**
 * Poses the meshes from the last snapshot, once however many steps the loop took since;
 * with `paint`, each tendon in its colour, or not at all.
 */
export function updateTendonRendering(
  mjModel: MjModel,
  tendonMeshes: TendonMeshes,
  state: TendonState,
  paint?: TendonPaint | null
): void {
  if (!tendonMeshes.cylinders || !state.stale) {
    return;
  }
  state.stale = false;

  const { wrapXpos, wrapObj, wrapadr, wrapnum } = state;
  const width = mjModel.tendon_width;
  let cylinders = 0;
  let spheres = 0;
  // Painted, the instances carry the whole colour.
  if (paint) (tendonMeshes.cylinders.material as THREE.MeshPhongMaterial).color.setRGB(1, 1, 1);
  for (let t = 0; t < wrapnum.length; t++) {
    if (paint?.hidden[t]) continue;
    if (paint) color.fromArray(paint.rgb, 3 * t);
    const r = width[t];
    const last = wrapadr[t] + wrapnum[t] - 1;
    for (let w = wrapadr[t]; w <= last; w++) {
      if (wrapObj[w] === PULLEY) continue;
      getPosition(wrapXpos, w, start);
      tendonMeshes.spheres.setMatrixAt(spheres, matrix.compose(start, IDENTITY, scale.set(r, r, r)));
      if (paint) tendonMeshes.spheres.setColorAt(spheres, color);
      spheres++;
      if (w === last || wrapObj[w + 1] === PULLEY) continue;
      getPosition(wrapXpos, w + 1, end);
      tendonMeshes.cylinders.setMatrixAt(cylinders, segmentMatrix(start, end, r, matrix));
      if (paint) tendonMeshes.cylinders.setColorAt(cylinders, color);
      cylinders++;
    }
  }

  tendonMeshes.cylinders.count = cylinders;
  tendonMeshes.spheres.count = spheres;
  tendonMeshes.cylinders.instanceMatrix.needsUpdate = true;
  tendonMeshes.spheres.instanceMatrix.needsUpdate = true;
  if (tendonMeshes.cylinders.instanceColor) tendonMeshes.cylinders.instanceColor.needsUpdate = true;
  if (tendonMeshes.spheres.instanceColor) tendonMeshes.spheres.instanceColor.needsUpdate = true;

  if (cylinders > 0) {
    tendonMeshes.cylinders.computeBoundingSphere();
    tendonMeshes.spheres.computeBoundingSphere();
  }
}

export function createTendonState(): TendonState {
  return {
    wrapXpos: new Float64Array(0),
    wrapObj: new Int32Array(0),
    wrapadr: new Int32Array(0),
    wrapnum: new Int32Array(0),
    stale: false,
  };
}

/** `source` into `target`, reallocated only when the length changes. */
export function copy<T extends Float64Array | Int32Array>(source: ArrayLike<number>, target: T): T {
  if (target.length !== source.length) target = new (target.constructor as new (n: number) => T)(source.length);
  target.set(source);
  return target;
}
