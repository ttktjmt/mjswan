/**
 * MJCF's `<deformable>`: flexes (ropes, cloth, soft solids) and skins (a mesh bound to
 * bodies), drawn as MuJoCo's own renderer draws them, from vertices that move every step.
 */
import * as THREE from 'three';
import type { MjData, MjModel } from 'mujoco';
import { drawnRgba, type Rgba } from './geomRgba';
import { MODEL_SKIN_LAYER, VIEWER_GEOM_GROUPS, geomGroupLayer } from './layers';
import { getPosition } from './scene';
import { copy, segmentMatrix } from './tendons';

/** The material of `matId` in the colour `rgba`, its texture on only if the surface has coordinates for one. */
export type DeformableMaterial = (matId: number, rgba: Rgba, textured: boolean) => THREE.MeshPhysicalMaterial;

/** The step a pose is drawn from, in MuJoCo's axes. */
interface Snapshot {
  flexVert: Float64Array;
  xpos: Float64Array;
  xquat: Float64Array;
}

type Pose = (from: Snapshot) => void;

/** One flex or skin: what draws it, and every body it hangs on. */
interface Surface {
  meshes: THREE.Mesh[];
  bodies: Int32Array;
  pose: Pose;
}

const e1 = new THREE.Vector3();
const e2 = new THREE.Vector3();
const start = new THREE.Vector3();
const end = new THREE.Vector3();
const matrix = new THREE.Matrix4();
const turn = new THREE.Quaternion();
const shift = new THREE.Vector3();

export class Deformables {
  private readonly last: Snapshot = {
    flexVert: new Float64Array(0),
    xpos: new Float64Array(0),
    xquat: new Float64Array(0),
  };
  private readonly surfaces: Surface[] = [];
  private readonly skinned: boolean;
  private stale = false;

  private constructor(mjModel: MjModel, root: THREE.Object3D, material: DeformableMaterial) {
    const drawn = (group: number, rgba: Rgba) => group < VIEWER_GEOM_GROUPS && rgba[3] !== 0;
    for (let f = 0; f < mjModel.nflex; f++) {
      const rgba = drawnRgba(mjModel.flex_rgba, f, mjModel.flex_matid[f], mjModel.mat_rgba);
      if (drawn(mjModel.flex_group[f], rgba)) this.addFlex(mjModel, f, rgba, root, material);
    }
    const flexes = this.surfaces.length;
    for (let s = 0; s < mjModel.nskin; s++) {
      const rgba = drawnRgba(mjModel.skin_rgba, s, mjModel.skin_matid[s], mjModel.mat_rgba);
      if (drawn(mjModel.skin_group[s], rgba)) this.addSkin(mjModel, s, rgba, root, material);
    }
    this.skinned = this.surfaces.length > flexes;
  }

  /** The model's flexes and skins under `root`, or null for a model with none to draw. */
  static create(mjModel: MjModel, root: THREE.Object3D, material: DeformableMaterial): Deformables | null {
    const deformables = new Deformables(mjModel, root, material);
    return deformables.surfaces.length ? deformables : null;
  }

  /** Copies the vertices `mjData` holds: cheap enough for every physics step. */
  snapshot(mjData: MjData): void {
    const { last } = this;
    last.flexVert = copy(mjData.flexvert_xpos, last.flexVert);
    if (this.skinned) {
      last.xpos = copy(mjData.xpos, last.xpos);
      last.xquat = copy(mjData.xquat, last.xquat);
    }
    this.stale = true;
  }

  /** Shapes the meshes as the last snapshot, once however many steps the loop took since. */
  update(): void {
    if (!this.stale) return;
    this.stale = false;
    for (const { pose } of this.surfaces) pose(this.last);
  }

  /** The meshes of every flex and skin that hangs on `bodyIds` and nothing else. */
  meshesOn(bodyIds: Iterable<number>): THREE.Mesh[] {
    const ids = new Set(bodyIds);
    return this.surfaces.filter(({ bodies }) => bodies.every((b) => ids.has(b))).flatMap(({ meshes }) => meshes);
  }

  private addFlex(
    mjModel: MjModel,
    f: number,
    rgba: Rgba,
    root: THREE.Object3D,
    material: DeformableMaterial,
  ): void {
    const dim = mjModel.flex_dim[f];
    const matId = mjModel.flex_matid[f];
    const textured = dim > 1 && mjModel.flex_texcoordadr[f] >= 0;
    const look = material(matId, rgba, textured);
    look.flatShading = dim > 1 && !!mjModel.flex_flatskin[f];
    const { meshes, pose } = dim === 1 ? rope(mjModel, f, look) : shell(mjModel, f, dim, look, textured);
    for (const mesh of meshes) place(mesh, geomGroupLayer(mjModel.flex_group[f]), root);
    this.surfaces.push({ meshes, bodies: flexBodies(mjModel, f), pose });
  }

  private addSkin(
    mjModel: MjModel,
    s: number,
    rgba: Rgba,
    root: THREE.Object3D,
    material: DeformableMaterial,
  ): void {
    const look = material(mjModel.skin_matid[s], rgba, mjModel.skin_texcoordadr[s] >= 0);
    // Often an open sheet, whose lit side three.js would leave out of the shadow map.
    look.shadowSide = THREE.DoubleSide;
    const { mesh, pose } = skin(mjModel, s, look);
    place(mesh, MODEL_SKIN_LAYER, root);
    // In the map from both sides, it would be striped by its own shadow.
    mesh.receiveShadow = false;
    const adr = mjModel.skin_boneadr[s];
    const bodies = mjModel.skin_bonebodyid.slice(adr, adr + mjModel.skin_bonenum[s]) as Int32Array;
    this.surfaces.push({ meshes: [mesh], bodies, pose });
  }
}

function place(mesh: THREE.Mesh, layer: number, root: THREE.Object3D): void {
  mesh.layers.enable(layer);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  // Read by `SceneGraphics`, which colours it as it does a geom.
  mesh.userData.deformable = true;
  // No body stands behind the whole surface, so the pointer has nothing to take hold of.
  mesh.raycast = () => {};
  root.add(mesh);
}

/** A one-dimensional flex: a cylinder along each element, and a sphere to join them at each vertex. */
function rope(mjModel: MjModel, f: number, look: THREE.Material): { meshes: THREE.InstancedMesh[]; pose: Pose } {
  const first = mjModel.flex_vertadr[f];
  const count = mjModel.flex_vertnum[f];
  const elements = elementsOf(mjModel.flex_elem, mjModel, f, 2);
  const r = mjModel.flex_radius[f];
  const cylinders = new THREE.InstancedMesh(new THREE.CylinderGeometry(1, 1, 1, 16, 1, true), look, elements.length / 2);
  const spheres = new THREE.InstancedMesh(new THREE.SphereGeometry(r, 16, 10), look, count);
  const meshes = [cylinders, spheres];
  for (const mesh of meshes) mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);

  const pose: Pose = ({ flexVert }) => {
    for (let v = 0; v < count; v++) {
      spheres.setMatrixAt(v, matrix.makeTranslation(getPosition(flexVert, first + v, start)));
    }
    for (let e = 0; e < elements.length; e += 2) {
      getPosition(flexVert, first + elements[e], start);
      getPosition(flexVert, first + elements[e + 1], end);
      cylinders.setMatrixAt(e / 2, segmentMatrix(start, end, r, matrix));
    }
    for (const mesh of meshes) {
      mesh.instanceMatrix.needsUpdate = true;
      mesh.boundingBox = null;
      mesh.computeBoundingSphere();
    }
  };
  return { meshes, pose };
}

/**
 * A cloth's two faces, each its radius off the vertices with a rim closing the gap, or a
 * soft solid's outside. Both are as MuJoCo's `mjVIS_FLEXSKIN` shapes them.
 */
function shell(
  mjModel: MjModel,
  f: number,
  dim: number,
  look: THREE.Material,
  textured: boolean,
): { meshes: THREE.Mesh[]; pose: Pose } {
  const first = mjModel.flex_vertadr[f];
  const count = mjModel.flex_vertnum[f];
  const r = mjModel.flex_radius[f];
  const cloth = dim === 2;
  const shellAdr = mjModel.flex_shelldataadr[f];
  /** A solid's outer triangles; a cloth's border edges. */
  const border = mjModel.flex_shell.slice(shellAdr, shellAdr + mjModel.flex_shellnum[f] * dim) as Int32Array;
  const faces = cloth ? elementsOf(mjModel.flex_elem, mjModel, f, 3) : border;
  // Only a cloth's elements carry texture indices of their own.
  const faceUv = cloth && textured ? elementsOf(mjModel.flex_elemtexcoord, mjModel, f, 3) : faces;

  /** A vertex drawn once for each texture coordinate it has. */
  const corners: number[] = [];
  let uvIds: number[] = [];
  const seen = new Map<string, number>();
  const cornerOf = new Int32Array(count);
  const triangles = Array.from(faces, (v, i) => {
    const key = `${v}_${faceUv[i]}`;
    let corner = seen.get(key);
    if (corner === undefined) {
      corner = corners.length;
      seen.set(key, corner);
      corners.push(v);
      uvIds.push(faceUv[i]);
      cornerOf[v] = corner;
    }
    return corner;
  });

  const n = corners.length;
  const index = triangles.slice();
  let drawn = corners;
  const rim = cloth ? 2 * n : n;
  if (cloth) {
    for (let t = 0; t < triangles.length; t += 3) {
      index.push(n + triangles[t], n + triangles[t + 2], n + triangles[t + 1]);
    }
    drawn = corners.concat(corners);
    uvIds = uvIds.concat(uvIds);
    for (let e = 0; e < border.length; e += 2) {
      const at = drawn.length;
      const [a, b] = [border[e], border[e + 1]];
      drawn.push(a, b, a, b);
      for (const v of [a, b, a, b]) uvIds.push(uvIds[cornerOf[v]]);
      index.push(at, at + 3, at + 1, at + 3, at, at + 2);
    }
  }

  const { mesh, positions, normals, done } = movingMesh(drawn.length, index, look);
  if (textured) {
    const adr = mjModel.flex_texcoordadr[f];
    const uv = Float32Array.from({ length: 2 * uvIds.length }, (_, i) =>
      mjModel.flex_texcoord[2 * (adr + uvIds[i >> 1]) + (i & 1)],
    );
    mesh.geometry.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  }

  const points = new Float32Array(3 * count);
  const vertexNormals = new Float32Array(3 * count);
  const put = (i: number, v: number, side: number) => {
    for (let k = 0; k < 3; k++) {
      const along = side * vertexNormals[3 * v + k];
      positions[3 * i + k] = points[3 * v + k] + r * along;
      normals[3 * i + k] = along;
    }
  };
  const pose: Pose = ({ flexVert }) => {
    for (let v = 0; v < count; v++) getPosition(flexVert, first + v, start).toArray(points, 3 * v);
    smoothNormals(points, faces, vertexNormals, true);
    for (let i = 0; i < rim; i++) put(i, drawn[i], i < n ? 1 : -1);
    for (let i = rim; i < drawn.length; i += 4) {
      for (let k = 0; k < 4; k++) put(i + k, drawn[i + k], k < 2 ? 1 : -1);
      e1.fromArray(points, 3 * drawn[i + 1]).sub(start.fromArray(points, 3 * drawn[i]));
      for (let k = 0; k < 4; k++) {
        e2.fromArray(vertexNormals, 3 * drawn[i + k]);
        end.crossVectors(e1, e2).normalize().toArray(normals, 3 * (i + k));
      }
    }
    done();
  };
  return { meshes: [mesh], pose };
}

/** A mesh whose every vertex follows its bones, weighted, and stands `inflate` off along its normal. */
function skin(mjModel: MjModel, s: number, look: THREE.Material): { mesh: THREE.Mesh; pose: Pose } {
  const vertAdr = mjModel.skin_vertadr[s];
  const count = mjModel.skin_vertnum[s];
  const faceAdr = mjModel.skin_faceadr[s];
  const faces = mjModel.skin_face.slice(3 * faceAdr, 3 * (faceAdr + mjModel.skin_facenum[s])) as Int32Array;
  const rest = mjModel.skin_vert.slice(3 * vertAdr, 3 * (vertAdr + count)) as Float32Array;
  const inflate = mjModel.skin_inflate[s];
  const bones = Array.from({ length: mjModel.skin_bonenum[s] }, (_, i) => {
    const b = mjModel.skin_boneadr[s] + i;
    const from = mjModel.skin_bonevertadr[b];
    const to = from + mjModel.skin_bonevertnum[b];
    const [w, x, y, z] = mjModel.skin_bonebindquat.slice(4 * b, 4 * b + 4);
    return {
      body: mjModel.skin_bonebodyid[b],
      bindPos: new THREE.Vector3().fromArray(mjModel.skin_bonebindpos, 3 * b),
      unbind: new THREE.Quaternion(x, y, z, w).invert(),
      vertices: mjModel.skin_bonevertid.slice(from, to) as Int32Array,
      weights: mjModel.skin_bonevertweight.slice(from, to) as Float32Array,
    };
  });

  const { mesh, positions, normals, done } = movingMesh(count, Array.from(faces), look);
  if (mjModel.skin_texcoordadr[s] >= 0) {
    const adr = 2 * mjModel.skin_texcoordadr[s];
    const uv = mjModel.skin_texcoord.slice(adr, adr + 2 * count) as Float32Array;
    mesh.geometry.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  }

  const pose: Pose = ({ xpos, xquat }) => {
    positions.fill(0);
    for (const { body, bindPos, unbind, vertices, weights } of bones) {
      const q = 4 * body;
      turn.set(xquat[q + 1], xquat[q + 2], xquat[q + 3], xquat[q]).multiply(unbind);
      const m = matrix.makeRotationFromQuaternion(turn).elements;
      shift.copy(bindPos).applyQuaternion(turn).negate().add(start.fromArray(xpos, 3 * body));
      for (let k = 0; k < vertices.length; k++) {
        const v = 3 * vertices[k];
        const w = weights[k];
        const x = rest[v];
        const y = rest[v + 1];
        const z = rest[v + 2];
        positions[v] += w * (m[0] * x + m[4] * y + m[8] * z + shift.x);
        positions[v + 1] += w * (m[2] * x + m[6] * y + m[10] * z + shift.z);
        positions[v + 2] -= w * (m[1] * x + m[5] * y + m[9] * z + shift.y);
      }
    }
    smoothNormals(positions, faces, normals, false);
    if (inflate) for (let i = 0; i < positions.length; i++) positions[i] += inflate * normals[i];
    done();
  };
  return { mesh, pose };
}

/** A mesh of `count` vertices that `done` takes to the GPU once they are written. */
function movingMesh(count: number, index: number[], look: THREE.Material) {
  const geometry = new THREE.BufferGeometry();
  const position = new THREE.BufferAttribute(new Float32Array(3 * count), 3).setUsage(THREE.DynamicDrawUsage);
  const normal = new THREE.BufferAttribute(new Float32Array(3 * count), 3).setUsage(THREE.DynamicDrawUsage);
  geometry.setAttribute('position', position);
  geometry.setAttribute('normal', normal);
  geometry.setIndex(index);
  return {
    mesh: new THREE.Mesh(geometry, look),
    positions: position.array as Float32Array,
    normals: normal.array as Float32Array,
    done: () => {
      position.needsUpdate = true;
      normal.needsUpdate = true;
      geometry.boundingBox = null;
      geometry.computeBoundingSphere();
    },
  };
}

/** Each vertex's normal over the faces it is in, which count alike (`even`) or by their area. */
function smoothNormals(points: Float32Array, faces: Int32Array, normals: Float32Array, even: boolean): void {
  normals.fill(0);
  for (let t = 0; t < faces.length; t += 3) {
    start.fromArray(points, 3 * faces[t]);
    e1.fromArray(points, 3 * faces[t + 1]).sub(start);
    e2.fromArray(points, 3 * faces[t + 2]).sub(start);
    e1.cross(e2);
    if (even) e1.normalize();
    for (let c = 0; c < 3; c++) {
      const v = 3 * faces[t + c];
      normals[v] += e1.x;
      normals[v + 1] += e1.y;
      normals[v + 2] += e1.z;
    }
  }
  for (let v = 0; v < normals.length; v += 3) e1.fromArray(normals, v).normalize().toArray(normals, v);
}

/** The bodies flex `f`'s vertices are on: an interpolated flex has none of its own, only its nodes'. */
function flexBodies(mjModel: MjModel, f: number): Int32Array {
  const [bodies, adr, count] = mjModel.flex_interp[f]
    ? [mjModel.flex_nodebodyid, mjModel.flex_nodeadr[f], mjModel.flex_nodenum[f]]
    : [mjModel.flex_vertbodyid, mjModel.flex_vertadr[f], mjModel.flex_vertnum[f]];
  return bodies.slice(adr, adr + count);
}

/** Flex `f`'s rows of an array laid out as `flex_elem`, `size` to an element. */
function elementsOf(array: Int32Array, mjModel: MjModel, f: number, size: number): Int32Array {
  const adr = mjModel.flex_elemdataadr[f];
  return array.slice(adr, adr + size * mjModel.flex_elemnum[f]);
}
