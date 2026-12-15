import * as THREE from 'three';
import type { MainModule, MjData, MjModel } from 'mujoco';
import { colorAsRgba } from '../scene/graphics';
import { TENDON_RGB, type TendonPaint, type TendonState } from '../scene/tendons';
import {
  bellyLengths,
  branchCount,
  MUSCLE_ACTIVE,
  MUSCLE_RELAXED,
  MUSCLE_UNIFORM,
  muscleActuators,
  muscleColour,
  muscleShapes,
  muscleTube,
  type MuscleShape,
  PATH_ACTIVE,
  PATH_RELAXED,
  tubeIndices,
  tubeVertices,
} from './tubes';

type Rgb = readonly [number, number, number];

/** How muscles are drawn: the panel's **Muscle** folder, and `MuscleConfig` in Python. */
export interface MuscleView {
  /** `normal`: the tendon path, as every tendon is drawn; `volumetric`: MyoSuite's volume-preserving tube along it. */
  type: 'normal' | 'volumetric';
  /** Colour by activation, from `relaxedRgb` to `activeRgb`; off, a path is a tendon's colour and a tube MyoSuite's red. */
  activationColor: boolean;
  /** The colour at 0% activation, read as a geom's `rgba` is; null, MyoSuite's for the type. */
  relaxedRgb: Rgb | null;
  /** The colour at 100% activation; null, MyoSuite's for the type. */
  activeRgb: Rgb | null;
  /** MyoSuite's `muscle_scale`: multiplies every tube's radius. */
  scale: number;
}

/** As every other tendon: what a scene without its own view draws. */
export const DEFAULT_MUSCLE_VIEW: MuscleView = Object.freeze({
  type: 'normal',
  activationColor: false,
  relaxedRgb: null,
  activeRgb: null,
  scale: 1,
});

const TYPES: readonly unknown[] = ['normal', 'volumetric'];

const isRgb = (v: unknown): boolean =>
  Array.isArray(v) && v.length === 3 && v.every((c) => typeof c === 'number' && Number.isFinite(c) && c >= 0 && c <= 1);

const frozenRgb = (rgb: Rgb | null): Rgb | null => rgb && (Object.freeze([...rgb]) as unknown as Rgb);

/** `view` over `base`, frozen as the state hands it out; a value `view` gets wrong keeps `base`'s, with a warning. */
export function mergeMuscleView(base: MuscleView, view: Partial<MuscleView>): MuscleView {
  const pick = <K extends keyof MuscleView>(key: K, valid: (value: unknown) => boolean): MuscleView[K] => {
    const value = view[key];
    if (value === undefined) return base[key];
    if (valid(value)) return value as MuscleView[K];
    console.warn(`[muscles] ignored ${key}: ${String(value)}`);
    return base[key];
  };
  return Object.freeze({
    type: pick('type', (v) => TYPES.includes(v)),
    activationColor: pick('activationColor', (v) => typeof v === 'boolean'),
    relaxedRgb: frozenRgb(pick('relaxedRgb', (v) => v === null || isRgb(v))),
    activeRgb: frozenRgb(pick('activeRgb', (v) => v === null || isRgb(v))),
    scale: pick('scale', (v) => typeof v === 'number' && Number.isFinite(v) && v > 0),
  });
}

/** The colours at 0% and 100% activation the view draws: its own, or MyoSuite's for its type. */
export function activationColors(view: MuscleView): [Rgb, Rgb] {
  const volumetric = view.type === 'volumetric';
  return [
    view.relaxedRgb ?? (volumetric ? MUSCLE_RELAXED : PATH_RELAXED),
    view.activeRgb ?? (volumetric ? MUSCLE_ACTIVE : PATH_ACTIVE),
  ];
}

/**
 * A view's colour as a hex swatch, for a colour input: the value as written, which is what
 * MuJoCo's classic renderer shows of an `rgba`, and Filament's when it decodes one.
 */
export function muscleRgbToHex(rgb: readonly number[]): string {
  return `#${[0, 1, 2].map((c) => Math.round(rgb[c] * 255).toString(16).padStart(2, '0')).join('')}`;
}

/** A colour input's hex as a view's colour, or null while the text is not a colour yet. */
export function hexToMuscleRgb(hex: string): [number, number, number] | null {
  const match = /^#?([0-9a-fA-F]{6})$/.exec(hex);
  if (!match) return null;
  const n = parseInt(match[1], 16);
  return [(n >> 16) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

/** Points per tube ring, as MyoSuite. */
const RING = 12;

/** Every muscle's tubes as one mesh; muscle `i` owns vertices `starts[i]` to `starts[i + 1]`. */
interface TubeMesh {
  group: THREE.Group;
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhongMaterial>;
  positions: THREE.BufferAttribute;
  normals: THREE.BufferAttribute;
  colors: THREE.BufferAttribute;
  starts: Int32Array;
}

/** A model's muscles, drawn as the view says; built with the model and disposed with it. */
export class Muscles {
  /** Read by the tendon drawing: each muscle's tendon in the view's colour, or hidden under its tube. */
  readonly paint: TendonPaint;
  private readonly actuators: Int32Array;
  private readonly actadr: Int32Array;
  private readonly tendons: Int32Array;
  private readonly branches: Int32Array;
  private view: MuscleView = DEFAULT_MUSCLE_VIEW;
  private shapes: MuscleShape[] | null = null;
  private tubes: TubeMesh | null = null;
  private readonly activations: Float64Array;
  // The loop forwards far more often than frames are drawn, so a forward only marks the
  // tubes stale and the next frame builds them from the tendon snapshot.
  private stale = false;
  /** False while a skin hides the tendons, the tubes with them. */
  private drawn = true;
  private readonly colour = new Float32Array(3);

  /** Null for a model without a muscle MyoSuite would draw. */
  static create(mujoco: MainModule, model: MjModel, root: THREE.Object3D): Muscles | null {
    const actuators = muscleActuators(mujoco, model);
    return actuators.length ? new Muscles(mujoco, model, root, actuators) : null;
  }

  private constructor(
    private readonly mujoco: MainModule,
    private readonly model: MjModel,
    private readonly root: THREE.Object3D,
    actuators: number[],
  ) {
    const trnid = model.actuator_trnid;
    const actadr = model.actuator_actadr;
    this.actuators = Int32Array.from(actuators);
    this.tendons = Int32Array.from(actuators, (a) => trnid[2 * a]);
    this.actadr = Int32Array.from(actuators, (a) => actadr[a]);
    this.branches = this.tendons.map((t) => branchCount(mujoco, model, t));
    this.activations = new Float64Array(actuators.length);
    const rgb = new Float32Array(3 * model.ntendon);
    for (let t = 0; t < model.ntendon; t++) rgb.set(TENDON_RGB, 3 * t);
    this.paint = { rgb, hidden: new Uint8Array(model.ntendon) };
  }

  get count(): number {
    return this.actuators.length;
  }

  setView(view: MuscleView): void {
    this.view = view;
    const volumetric = view.type === 'volumetric';
    for (const t of this.tendons) this.paint.hidden[t] = volumetric ? 1 : 0;
    if (!volumetric) {
      if (this.tubes) this.tubes.group.visible = false;
      this.paintTendons();
      return;
    }
    if (!this.tubes) this.buildTubes();
    this.tubes!.group.visible = this.drawn;
    this.colourTubes();
  }

  /** Hide the tubes with the tendons, as a skin does; shown again, they are built anew. */
  setDrawn(drawn: boolean): void {
    this.drawn = drawn;
    if (!this.tubes || this.view.type !== 'volumetric') return;
    this.tubes.group.visible = drawn;
    this.stale ||= drawn;
  }

  /** After each forward: the activations, the tendons' colours, and that the tubes are stale. */
  update(data: MjData): void {
    const act = data.act;
    const ctrl = data.ctrl;
    for (let i = 0; i < this.count; i++) {
      // Muscle gain without muscle dynamics keeps no activation: the control stands in.
      const adr = this.actadr[i];
      this.activations[i] = adr >= 0 ? act[adr] : ctrl[this.actuators[i]];
    }
    if (this.view.type === 'volumetric') this.stale = true;
    else if (this.view.activationColor) this.paintTendons();
  }

  /** Before each render: the tubes, from the paths the last forward left (`snapshotTendons`). */
  commit(tendons: TendonState): void {
    if (!this.stale || !this.drawn || !this.tubes || this.view.type !== 'volumetric') return;
    this.stale = false;
    this.buildFrame(this.tubes, tendons);
    // Without activation the colours hold from `setView`, and are neither filled nor uploaded again.
    if (this.view.activationColor) this.colourTubes();
  }

  dispose(): void {
    this.disposeTubes();
  }

  private buildFrame(tubes: TubeMesh, { wrapXpos, wrapObj, wrapadr, wrapnum }: TendonState): void {
    const shapes = (this.shapes ??= this.referenceShapes());
    const positions = tubes.positions.array as Float32Array;
    const normals = tubes.normals.array as Float32Array;
    for (let i = 0; i < this.count; i++) {
      const t = this.tendons[i];
      muscleTube(wrapXpos, wrapObj, wrapadr[t], wrapnum[t], this.branches[i], shapes[i], this.view.scale, RING, positions, normals, tubes.starts[i]);
    }
    tubes.positions.needsUpdate = true;
    tubes.normals.needsUpdate = true;
  }

  /** The muscle tendons by activation, or as every other tendon; the other tendons keep theirs. */
  private paintTendons(): void {
    const view = this.view;
    const [relaxed, active] = activationColors(view);
    for (let i = 0; i < this.count; i++) {
      const t = this.tendons[i];
      if (view.activationColor) muscleColour(this.activations[i], true, relaxed, active, this.paint.rgb, 3 * t);
      else this.paint.rgb.set(TENDON_RGB, 3 * t);
    }
  }

  private colourTubes(): void {
    const view = this.view;
    if (!this.tubes) return;
    if (!view.activationColor) {
      this.fillColours(() => MUSCLE_UNIFORM);
      return;
    }
    const [relaxed, active] = activationColors(view);
    this.fillColours((i) => {
      muscleColour(this.activations[i], false, relaxed, active, this.colour, 0);
      return this.colour;
    });
  }

  /** The muscles' bellies at keyframe 0, or `qpos0` without one, so every load draws them alike. */
  private referenceShapes(): MuscleShape[] {
    const mujoco = this.mujoco;
    const model = this.model;
    const data = new mujoco.MjData(model);
    try {
      if (model.nkey > 0) mujoco.mj_resetDataKeyframe(model, data, 0);
      mujoco.mj_forward(model, data);
      const lengths = bellyLengths(data.wrap_xpos, data.wrap_obj, data.ten_wrapadr, data.ten_wrapnum, this.tendons);
      return muscleShapes(model, Array.from(this.actuators), lengths);
    } finally {
      data.delete();
    }
  }

  private buildTubes(): void {
    const starts = new Int32Array(this.count + 1);
    for (let i = 0; i < this.count; i++) starts[i + 1] = starts[i] + this.branches[i] * tubeVertices(RING);
    const vertices = starts[this.count];
    const geometry = new THREE.BufferGeometry();
    const positions = new THREE.BufferAttribute(new Float32Array(3 * vertices), 3).setUsage(THREE.DynamicDrawUsage);
    const normals = new THREE.BufferAttribute(new Float32Array(3 * vertices), 3).setUsage(THREE.DynamicDrawUsage);
    const colors = new THREE.BufferAttribute(new Uint8Array(3 * vertices), 3, true).setUsage(THREE.DynamicDrawUsage);
    geometry.setAttribute('position', positions);
    geometry.setAttribute('normal', normals);
    geometry.setAttribute('color', colors);
    geometry.setIndex(new THREE.BufferAttribute(tubeIndices(vertices / tubeVertices(RING), RING), 1));
    // MyoSuite's colours are rgba, read as a geom's are, as the tendons' are.
    const mesh = new THREE.Mesh(geometry, colorAsRgba(new THREE.MeshPhongMaterial({ vertexColors: true })));
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    // Their bounds move every step; recomputing them would cost more than drawing.
    mesh.frustumCulled = false;
    // The tubes are in MuJoCo's frame (z up), which this turns into the scene's.
    const group = new THREE.Group();
    group.rotation.x = -Math.PI / 2;
    group.add(mesh);
    this.root.add(group);
    this.tubes = { group, mesh, positions, normals, colors, starts };
    this.stale = true;
  }

  private disposeTubes(): void {
    if (!this.tubes) return;
    this.tubes.group.removeFromParent();
    this.tubes.mesh.geometry.dispose();
    this.tubes.mesh.material.dispose();
    this.tubes = null;
  }

  private fillColours(colourOf: (i: number) => ArrayLike<number>): void {
    const tubes = this.tubes!;
    const colors = tubes.colors.array as Uint8Array;
    for (let i = 0; i < this.count; i++) {
      const rgb = colourOf(i);
      const r = Math.round(rgb[0] * 255), g = Math.round(rgb[1] * 255), b = Math.round(rgb[2] * 255);
      for (let v = tubes.starts[i]; v < tubes.starts[i + 1]; v++) {
        colors[3 * v] = r;
        colors[3 * v + 1] = g;
        colors[3 * v + 2] = b;
      }
    }
    tubes.colors.needsUpdate = true;
  }
}
