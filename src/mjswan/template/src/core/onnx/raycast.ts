/**
 * Reproduces mjlab's `RayCastSensor._compute_data` with `mj_ray`. A structured sensor
 * has no `sensordata` window to read, so the rays are cast here; the term's own
 * arithmetic stays in the traced graph.
 *
 * The build ships the generated ray offsets, so every mjlab pattern works here.
 *
 * The binding writes back only into its own buffers, never into a typed array. `normals_w`
 * costs one more of them, so it is cast only once something reads it.
 *
 * A heightfield counts as mjlab's caster sees it, not as `mj_ray` does (`heightfield.ts`):
 * a ray that `mj_ray` stops on its base or a side goes on from there.
 */

import { HFIELD, surfaceTest, type SurfaceTest } from './heightfield';

type MjModel = import('mujoco').MjModel;
type MjData = import('mujoco').MjData;
type MainModule = import('mujoco').MainModule;
type Buffer = { GetView(): ArrayLike<number>; delete(): void };

/** MuJoCo's `mjMAXVAL`. `mj_multiRay` culls geoms beyond its cutoff, an infinite plane
 * too once the rays leave its centre, so `max_distance` applies after, as for `mj_ray`. */
const NO_CUTOFF = 1e10;

/** How far past a heightfield hit that does not count the ray goes on from. */
const PAST = 1e-6;
/** The most such hits one ray passes: a ray down has two or three a heightfield, a level one
 * under rough ground more. A ray past them all reads as a miss. */
const MAX_PASSED = 32;

export type RayAlignment = 'base' | 'yaw' | 'world';

export interface RaycastFrame {
  type: 'body' | 'site' | 'geom';
  /** Model name, since ids differ between the build model and this one. */
  name: string;
}

/** Everything needed to reproduce one sensor's readings, from the build. */
export interface RaycastSensorDescriptor {
  kind: 'raycast';
  /** `[N][3]` ray origin offsets in frame-local coordinates. */
  local_offsets: number[][];
  /** `[N][3]` ray directions in frame-local coordinates. */
  local_directions: number[][];
  frames: RaycastFrame[];
  ray_alignment: RayAlignment;
  max_distance: number;
  exclude_parent_body: boolean;
  /** Geom groups the rays may hit; null/absent means all. A terrain scan is `[0]`. */
  include_geom_groups?: number[] | null;
}

/** Fields of `RayCastData` this module can serve, by the tracer's slot names. */
export type RaycastField =
  | 'distances'
  | 'hit_pos_w'
  | 'normals_w'
  | 'frame_pos_w'
  | 'frame_quat_w'
  | 'pos_w'
  | 'quat_w';

const RAYCAST_FIELDS: ReadonlySet<string> = new Set<RaycastField>([
  'distances',
  'hit_pos_w',
  'normals_w',
  'frame_pos_w',
  'frame_quat_w',
  'pos_w',
  'quat_w',
]);

export function isRaycastField(field: string): boolean {
  return RAYCAST_FIELDS.has(field);
}

/** One frame: its model index, the body to exclude, and its live world pose. */
type FramePose = {
  /** Index into the body/site/geom tables, resolved once per model. */
  index: number;
  /** Parent body, excluded from the cast so a ray cannot hit its own frame. */
  bodyId: number;
  pos: Float64Array;
  /** Row-major 3x3 world rotation. */
  mat: Float64Array;
};

/**
 * mjlab's `_extract_yaw_rotation`: project the x-axis onto the world xy-plane, falling
 * back to the y-axis below mjlab's 0.1 threshold where that is degenerate.
 */
function yawRotation(mat: Float64Array): Float64Array {
  // Column-major access: mat is row-major 3x3, so column j is mat[j], mat[3+j], mat[6+j].
  const xAxis = [mat[0], mat[3], mat[6]];
  let px = xAxis[0];
  let py = xAxis[1];
  if (Math.hypot(px, py) < 0.1) {
    const yAxis = [mat[1], mat[4], mat[7]];
    // The y-axis leads the fallback frame, so its projection becomes the new x.
    px = yAxis[1];
    py = -yAxis[0];
  }
  const norm = Math.hypot(px, py) || 1;
  const c = px / norm;
  const s = py / norm;
  // Rotation about +z by atan2(s, c), row-major.
  return Float64Array.from([c, -s, 0, s, c, 0, 0, 0, 1]);
}

function alignmentRotation(mat: Float64Array, alignment: RayAlignment): Float64Array {
  if (alignment === 'world') return Float64Array.from([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  if (alignment === 'yaw') return yawRotation(mat);
  return mat;
}

/** `R · v` for a row-major 3x3. */
function apply(mat: Float64Array, v: readonly number[]): [number, number, number] {
  return [
    mat[0] * v[0] + mat[1] * v[1] + mat[2] * v[2],
    mat[3] * v[0] + mat[4] * v[1] + mat[5] * v[2],
    mat[6] * v[0] + mat[7] * v[1] + mat[8] * v[2],
  ];
}

/** Quaternion (w, x, y, z) from a row-major 3x3, matching mjlab's `quat_from_matrix`. */
function quatFromMatrix(m: Float64Array): [number, number, number, number] {
  const trace = m[0] + m[4] + m[8];
  if (trace > 0) {
    const s = Math.sqrt(trace + 1.0) * 2;
    return [0.25 * s, (m[7] - m[5]) / s, (m[2] - m[6]) / s, (m[3] - m[1]) / s];
  }
  if (m[0] > m[4] && m[0] > m[8]) {
    const s = Math.sqrt(1.0 + m[0] - m[4] - m[8]) * 2;
    return [(m[7] - m[5]) / s, 0.25 * s, (m[1] + m[3]) / s, (m[2] + m[6]) / s];
  }
  if (m[4] > m[8]) {
    const s = Math.sqrt(1.0 + m[4] - m[0] - m[8]) * 2;
    return [(m[2] - m[6]) / s, (m[1] + m[3]) / s, 0.25 * s, (m[5] + m[7]) / s];
  }
  const s = Math.sqrt(1.0 + m[8] - m[0] - m[4]) * 2;
  return [(m[3] - m[1]) / s, (m[2] + m[6]) / s, (m[5] + m[7]) / s, 0.25 * s];
}

function decodeNames(mjModel: MjModel, count: number, adr: ArrayLike<number>): string[] {
  const bytes = new Uint8Array(mjModel.names);
  const decoder = new TextDecoder();
  const names: string[] = [];
  for (let i = 0; i < count; i++) {
    const start = adr[i];
    let end = start;
    while (end < bytes.length && bytes[end] !== 0) end++;
    names.push(decoder.decode(bytes.subarray(start, end)));
  }
  return names;
}

/** mjlab's `include_geom_groups` as the mask `mj_ray` takes, or null for every group. */
export function geomGroupMask(groups: number[] | null | undefined): Uint8Array | null {
  if (!groups) return null;
  const mask = new Uint8Array(6);
  for (const group of groups) {
    if (group >= 0 && group < mask.length) mask[group] = 1;
  }
  return mask;
}

/** Resolve a frame's model index, tolerating a missing `entity/` prefix. */
function findByName(names: string[], wanted: string): number {
  const exact = names.indexOf(wanted);
  if (exact >= 0) return exact;
  const bare = wanted.slice(wanted.lastIndexOf('/') + 1);
  return names.findIndex(name => name === bare || name.endsWith(`/${bare}`));
}

/** Cast one sensor's rays once, serving every field that shares them. */
export class RaycastSensor {
  private readonly frames: FramePose[] = [];
  private resolvedFor: MjModel | null = null;
  /** `mj_ray`'s geom id output, allocated on the first single cast. */
  private geomId: Buffer | null = null;
  /** The heightfields met in the cast under way, by geom. */
  private readonly surfaces = new Map<number, SurfaceTest>();
  /** Reused across frames: a height scan is ~200 rays every control step. */
  private readonly distances: Float32Array;
  private readonly hitPos: Float32Array;
  private readonly origins: Float32Array;
  private readonly directions: Float32Array;
  private readonly normals: Float32Array;
  /** `mj_ray`'s normal output, allocated on the first read of `normals_w`. */
  private normalOut: Buffer | null = null;
  /** `mj_multiRay`'s directions and outputs, allocated on its first cast. */
  private batch: { vec: number[]; geomIds: Buffer; dists: Buffer } | null = null;
  private batchNormals: Buffer | null = null;

  /** `mj_ray`'s per-group mask (nonzero = castable), or null for every group. */
  private readonly geomGroup: Uint8Array | null;
  /** Every ray of a frame leaves one point, as a camera's do, so one `mj_multiRay` casts
   * them: a call through the binding costs far more than a ray, at thousands a step. */
  private readonly oneOrigin: boolean;

  constructor(
    private readonly mujoco: MainModule,
    private readonly descriptor: RaycastSensorDescriptor,
  ) {
    const total = descriptor.frames.length * descriptor.local_offsets.length;
    this.distances = new Float32Array(total);
    this.hitPos = new Float32Array(total * 3);
    this.origins = new Float32Array(total * 3);
    this.directions = new Float32Array(total * 3);
    this.normals = new Float32Array(total * 3);
    this.geomGroup = geomGroupMask(descriptor.include_geom_groups);
    const [first, ...rest] = descriptor.local_offsets;
    this.oneOrigin = rest.length > 0 && rest.every((o) => o.every((v, k) => v === first[k]));
  }

  /** One of the sensor's fields, or null if this model has no such frame. */
  read(field: string, mjModel: MjModel, mjData: MjData): Float32Array | null {
    if (!this.resolve(mjModel)) return null;
    // The frame poses are needed for every field; the rays only for two.
    const poses = this.framePoses(mjData);
    switch (field) {
      case 'frame_pos_w':
        return flatten(poses.map(p => [p.pos[0], p.pos[1], p.pos[2]]));
      case 'pos_w':
        return Float32Array.from(poses[0].pos);
      case 'frame_quat_w':
        return flatten(poses.map(p => quatFromMatrix(p.mat)));
      case 'quat_w':
        return Float32Array.from(quatFromMatrix(poses[0].mat));
      case 'distances':
        this.cast(poses, mjModel, mjData);
        return this.distances;
      case 'hit_pos_w':
        this.cast(poses, mjModel, mjData);
        return this.hitPos;
      case 'normals_w':
        this.cast(poses, mjModel, mjData, true);
        return this.normals;
      default:
        return null;
    }
  }

  /**
   * Every ray of one cast, for a drawing: origins, world directions and hits `[N*3]`,
   * distances `[N]` (-1 for a miss), and normals `[N*3]` when asked for. Null if the
   * frames are missing.
   */
  trace(
    mjModel: MjModel,
    mjData: MjData,
    withNormals = false,
  ): {
    origins: Float32Array;
    directions: Float32Array;
    distances: Float32Array;
    hitPos: Float32Array;
    normals: Float32Array | null;
  } | null {
    if (!this.resolve(mjModel)) return null;
    this.cast(this.framePoses(mjData), mjModel, mjData, withNormals);
    return {
      origins: this.origins,
      directions: this.directions,
      distances: this.distances,
      hitPos: this.hitPos,
      normals: withNormals ? this.normals : null,
    };
  }

  dispose(): void {
    this.geomId?.delete();
    this.geomId = null;
    this.normalOut?.delete();
    this.normalOut = null;
    this.batch?.geomIds.delete();
    this.batch?.dists.delete();
    this.batch = null;
    this.batchNormals?.delete();
    this.batchNormals = null;
  }

  /** Look up each frame's model index once per model. */
  private resolve(mjModel: MjModel): boolean {
    if (this.resolvedFor === mjModel) return this.frames.length > 0;
    this.resolvedFor = mjModel;
    this.frames.length = 0;
    const tables: Record<string, () => string[]> = {
      body: () => decodeNames(mjModel, mjModel.nbody, mjModel.name_bodyadr),
      site: () => decodeNames(mjModel, mjModel.nsite, mjModel.name_siteadr),
      geom: () => decodeNames(mjModel, mjModel.ngeom, mjModel.name_geomadr),
    };
    for (const frame of this.descriptor.frames) {
      const index = findByName(tables[frame.type](), frame.name);
      if (index < 0) {
        console.warn(
          `[raycast] ${frame.type} "${frame.name}" is not in this model; the sensor ` +
            'cannot be read.',
        );
        this.frames.length = 0;
        return false;
      }
      const bodyId =
        frame.type === 'body'
          ? index
          : frame.type === 'site'
            ? mjModel.site_bodyid[index]
            : mjModel.geom_bodyid[index];
      this.frames.push({
        index,
        bodyId,
        pos: new Float64Array(3),
        mat: new Float64Array(9),
      });
    }
    return true;
  }

  private framePoses(mjData: MjData): FramePose[] {
    this.descriptor.frames.forEach((frame, i) => {
      const pose = this.frames[i];
      const { index } = pose;
      const [xpos, xmat] =
        frame.type === 'body'
          ? [mjData.xpos, mjData.xmat]
          : frame.type === 'site'
            ? [mjData.site_xpos, mjData.site_xmat]
            : [mjData.geom_xpos, mjData.geom_xmat];
      for (let k = 0; k < 3; k++) pose.pos[k] = xpos[index * 3 + k];
      for (let k = 0; k < 9; k++) pose.mat[k] = xmat[index * 9 + k];
    });
    return this.frames;
  }

  private cast(poses: FramePose[], mjModel: MjModel, mjData: MjData, withNormals = false): void {
    this.surfaces.clear();
    if (this.oneOrigin) {
      this.castFromOrigins(poses, mjModel, mjData, withNormals);
      return;
    }
    const { local_offsets, local_directions, ray_alignment } = this.descriptor;
    const normalOut = withNormals ? this.singleNormal() : null;
    const perFrame = local_offsets.length;
    let ray = 0;
    for (let f = 0; f < poses.length; f++) {
      const pose = poses[f];
      const rot = alignmentRotation(pose.mat, ray_alignment);
      const exclude = this.descriptor.exclude_parent_body ? pose.bodyId : -1;
      for (let n = 0; n < perFrame; n++, ray++) {
        const offset = apply(rot, local_offsets[n]);
        const direction = apply(rot, local_directions[n]);
        const origin: [number, number, number] = [
          pose.pos[0] + offset[0],
          pose.pos[1] + offset[1],
          pose.pos[2] + offset[2],
        ];
        const distance = this.castOne(mjModel, mjData, origin, direction, exclude, normalOut);
        this.record(ray, origin, direction, 0, distance, normalOut?.GetView() ?? null, 0);
      }
    }
  }

  private castFromOrigins(
    poses: FramePose[],
    mjModel: MjModel,
    mjData: MjData,
    withNormals: boolean,
  ): void {
    const { local_offsets, local_directions, ray_alignment } = this.descriptor;
    const perFrame = local_offsets.length;
    const buffers = this.mujoco as unknown as {
      IntBuffer: new (size: number) => Buffer;
      DoubleBuffer: new (size: number) => Buffer;
    };
    this.batch ??= {
      vec: new Array<number>(perFrame * 3),
      geomIds: new buffers.IntBuffer(perFrame),
      dists: new buffers.DoubleBuffer(perFrame),
    };
    if (withNormals) this.batchNormals ??= new buffers.DoubleBuffer(perFrame * 3);
    const { vec, geomIds, dists } = this.batch;
    const normalOut = withNormals ? this.batchNormals : null;
    let ray = 0;
    for (const pose of poses) {
      const rot = alignmentRotation(pose.mat, ray_alignment);
      const offset = apply(rot, local_offsets[0]);
      const origin: [number, number, number] = [
        pose.pos[0] + offset[0],
        pose.pos[1] + offset[1],
        pose.pos[2] + offset[2],
      ];
      for (let n = 0; n < perFrame; n++) {
        const direction = apply(rot, local_directions[n]);
        for (let k = 0; k < 3; k++) vec[n * 3 + k] = direction[k];
      }
      this.mujoco.mj_multiRay(
        mjModel,
        mjData,
        origin as unknown as number[],
        vec,
        this.geomGroup as unknown as number[],
        true,
        this.descriptor.exclude_parent_body ? pose.bodyId : -1,
        geomIds,
        dists,
        normalOut,
        perFrame,
        NO_CUTOFF,
      );
      const distances = dists.GetView();
      const geoms = geomIds.GetView();
      const normals = normalOut?.GetView() ?? null;
      const geomType = mjModel.geom_type;
      for (let n = 0; n < perFrame; n++, ray++) {
        const distance = distances[n];
        if (distance >= 0 && geomType[geoms[n]] === HFIELD) {
          const direction = [vec[n * 3], vec[n * 3 + 1], vec[n * 3 + 2]];
          if (this.surface(mjModel, mjData, geoms[n])(origin, direction, distance) !== 'above') {
            const single = withNormals ? this.singleNormal() : null;
            const exclude = this.descriptor.exclude_parent_body ? pose.bodyId : -1;
            const onward = this.castOne(mjModel, mjData, origin, direction, exclude, single);
            this.record(ray, origin, direction, 0, onward, single?.GetView() ?? null, 0);
            continue;
          }
        }
        this.record(ray, origin, vec, n * 3, distance, normals, n * 3);
      }
    }
  }

  private singleNormal(): Buffer {
    const buffers = this.mujoco as unknown as { DoubleBuffer: new (size: number) => Buffer };
    this.normalOut ??= new buffers.DoubleBuffer(3);
    return this.normalOut;
  }

  private surface(mjModel: MjModel, mjData: MjData, geom: number): SurfaceTest {
    let test = this.surfaces.get(geom);
    if (!test) this.surfaces.set(geom, (test = surfaceTest(mjModel, mjData, geom)));
    return test;
  }

  /** One ray's distance, or -1 for a miss: `mj_ray`'s first hit but for a heightfield's that do not count. */
  private castOne(
    mjModel: MjModel,
    mjData: MjData,
    origin: readonly number[],
    direction: readonly number[],
    exclude: number,
    normalOut: Buffer | null,
  ): number {
    const buffers = this.mujoco as unknown as { IntBuffer: new (size: number) => Buffer };
    this.geomId ??= new buffers.IntBuffer(1);
    let travelled = 0;
    /** Heightfields the ray met from below, which it misses however often it meets them again. */
    let culled: number[] | null = null;
    for (let passed = 0; passed <= MAX_PASSED; passed++) {
      const start = [0, 1, 2].map((k) => origin[k] + direction[k] * travelled);
      const distance = this.mujoco.mj_ray(
        mjModel,
        mjData,
        start,
        direction as unknown as number[],
        this.geomGroup as unknown as number[],
        true,
        exclude,
        this.geomId,
        normalOut,
      );
      if (distance < 0) return -1;
      const geom = this.geomId.GetView()[0];
      if (mjModel.geom_type[geom] !== HFIELD) return travelled + distance;
      if (!culled?.includes(geom)) {
        const hit = this.surface(mjModel, mjData, geom)(start, direction, distance);
        if (hit === 'above') return travelled + distance;
        if (hit === 'below') (culled ??= []).push(geom);
      }
      travelled += distance + PAST;
    }
    return -1;
  }

  /** One ray's readings: its direction at `vec[at]`, its normal at `normal[normalAt]`. */
  private record(
    ray: number,
    origin: readonly number[],
    vec: ArrayLike<number>,
    at: number,
    distance: number,
    normal: ArrayLike<number> | null,
    normalAt: number,
  ): void {
    // mjlab treats an over-range hit as a miss too, not just "no geom".
    if (distance > this.descriptor.max_distance) distance = -1;
    this.distances[ray] = distance;
    const travelled = Math.max(distance, 0);
    for (let k = 0; k < 3; k++) {
      this.origins[ray * 3 + k] = origin[k];
      this.directions[ray * 3 + k] = vec[at + k];
      this.hitPos[ray * 3 + k] = origin[k] + vec[at + k] * travelled;
      if (normal) this.normals[ray * 3 + k] = distance >= 0 ? normal[normalAt + k] : 0;
    }
  }
}

function flatten(rows: ReadonlyArray<ArrayLike<number>>): Float32Array {
  const width = rows[0]?.length ?? 0;
  const out = new Float32Array(rows.length * width);
  rows.forEach((row, i) => out.set(Float32Array.from(row as number[]), i * width));
  return out;
}
