import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { XRHandModelFactory } from 'three/addons/webxr/XRHandModelFactory.js';
import type { MainModule, MjData, MjModel } from 'mujoco';
import {
  addSensorGeomMeshes,
  getPosition,
  getQuaternion,
  loadSceneFromURL,
  type ModelFormat,
} from '../scene/scene';
import { SensorCameraRenderer, type SensorCameraView } from '../scene/sensorCamera';
import {
  DEFAULT_GRAPHICS,
  NO_GRAPHICS_AVAILABLE,
  SceneGraphics,
  applyToRenderer,
  decodesBaseColor,
  mergeGraphics,
  type GraphicsAvailable,
  type GraphicsInput,
  type GraphicsSettings,
} from '../scene/graphics';
import { checkModelFormat, loadMjzFile, resetWorking, WORKING, type ArchiveLimits } from '../utils/mjzLoader';
import { type Bytes } from '../utils/bytes';
import type { EnginePlugins } from '../plugins';
import type { SplatTransform, SplatMesh } from '../scene/splat';
import { SeeThrough } from '../scene/seeThrough';
import type { Skin } from '../skin/skin';
import type { SkinConfig } from '../skin/config';
import { DEFAULT_MUSCLE_VIEW, mergeMuscleView, Muscles, type MuscleView } from '../muscle/muscles';
import { InteractionManager, type InteractionSim } from '../interaction/InteractionManager';
import { SurfacePicker, type PickHit } from '../interaction/pick';
import { GeomPreview, type PreviewInput, type PreviewListener } from '../scene/preview';
import type { InteractionModeId } from '../interaction/params';
import { createTendonState, snapshotTendons, updateTendonRendering } from '../scene/tendons';
import { lightSpecularRatio, updateHeadlightFromCamera, updateLightsFromData } from '../scene/lights';
import { mjcToThreeCoordinate, threeToMjcCoordinate } from '../scene/coordinate';
import { HandMocap, handWeldNames, injectHandMocapXml } from '../xr/handMocap';
import { WeldHold } from '../grab/weldHold';
import { isEntityPrefixed, readMjcfFile } from '../scene/mjcfInject';
import {
  POINTER_ANCHOR_BODY,
  POINTER_WELD,
  injectPointerGrabXml,
} from '../interaction/grabInject';
import { updateXrLocomotion } from '../xr/locomotion';
import { updateRigGrounding } from '../xr/grounding';
import {
  XR_SESSION_IDS,
  XR_SESSION_MODES,
  handTrackingBlocker,
  xrSessionInit,
  xrSessionReports,
  type XrSessionId,
  type XrSessionReport,
} from '../xr/session';
import { Passthrough } from '../xr/passthrough';
import {
  type CameraView,
  type ViewerConfig,
  type ViewerState,
  NEAR_PLANE,
  applyViewerConfig,
  cameraAngles,
  computeCameraPosition,
  nearPlane,
  updateCameraFromData,
} from './viewer_config';
import {
  clampActions,
  isTargetActuator,
  readClipActions,
  resolveActionClip,
  stepPhysics,
  substepOptions,
  type ControlType,
  type MuscleMode,
  type ResolvedActionTerm,
} from '../action/applyAction';
import { ActionManager, type ManagedActionTerm } from '../action/ActionManager';
import { ActuatorSet, targetKind } from '../actuator/ActuatorSet';
import { ActuatorGraph } from '../actuator/evaluator';
import { actuatorGraphRefs } from '../onnx/graphRefs';
import {
  OnnxActionProcess,
  type OnnxActionGraphConfig,
  type OnnxActionProcessConfig,
} from '../action/OnnxActionProcess';
import { applyResetTerms } from './resetChain';
import { endStep } from './stepEnd';
import { BetweenSteps } from './betweenSteps';
import { ControlStep } from './controlStep';
import { decimationFor } from './decimation';
import { yieldToBrowser } from './yieldToBrowser';
import { TerminationManager, type TerminationTermReport } from '../termination/TerminationManager';
import type * as ort from 'onnxruntime-web/wasm';
import { getOrt } from '../onnx/ortEnv';
import { BufferBudget, reserveTermFeeds } from '../policy/bufferBudget';
import { PolicyRunner } from '../policy/PolicyRunner';
import { OnnxModule } from '../policy/OnnxModule';
import { PolicyStateBuilder } from '../policy/PolicyStateBuilder';
import { buildJointBias } from '../policy/jointBias';
import type { ActionConfigEntry, PolicyConfig } from '../policy/types';
import { TrackingPolicy } from '../policy/modules/TrackingPolicy';
import { LocomotionPolicy } from '../policy/modules/LocomotionPolicy';
import { CommandManager, type CommandTermContext, type CommandsConfig } from '../command';
import { DebugViz, type ViewerSwitch } from '../debugViz/DebugViz';
import { EventManager, type EventControl, type EventTermReport } from '../event/EventManager';
import {
  ActivityLog,
  TermOverrides,
  freezeOf,
  isFreeze,
  type EventOverridePatch,
  type LoggedActivity,
  type OnFire,
  type TermActivity,
  type TermDefaults,
  type TerminationOverridePatch,
} from '../mdp/operator';
import { ModelFieldDefaults, restoreModelFields } from '../event/modelWrite';
import type { EventContext, TerrainData } from '../event/EventBase';
import { OnnxSessionCache, type SlotReader } from '../onnx/session';
import { CameraSensorSet, type CameraSensorDescriptor } from '../onnx/camera';
import { CameraFeeds } from '../scene/cameraFeeds';
import { ContactSensorSet, type ContactSensorDescriptor } from '../onnx/contact';
import type { RaycastSensorDescriptor } from '../onnx/raycast';
import { createSlotReader, sensorWindow } from '../onnx/slotReader';
import { SeededRng } from '../rng';

/** Fixed rather than time-derived, so a plain page load replays identically. */
const DEFAULT_TERM_SEED = 0x5eed;

/** The skin's Debug Viz switch, listed after mjlab's drawings and under "Enabled" alike. */
const XRAY_SWITCH = 'xray';

/**
 * Loaded with the first splat, not every scene (Spark is half a megabyte). Set before any
 * splat or collider exists, so code holding one can use them.
 */
let splatModule: typeof import('../scene/splat') | null = null;
let colliderModule: typeof import('../scene/collider') | null = null;


/**
 * The scene's drawn bounds without the viewer's injected bodies. Recursive because every
 * body hangs under body 0, so a flag checked on the root's children alone never matches.
 */
function expandSceneBounds(box: THREE.Box3, object: THREE.Object3D): void {
  // Infinite planes and the haze say nothing of where the scene is.
  if (object.userData.injected || object.userData.unbounded) return;
  if ((object as THREE.Mesh).isMesh) box.expandByObject(object);
  for (const child of object.children) expandSceneBounds(box, child);
}

const EMPTY_ACTIONS = new Float32Array(0);
/** Only the `direct` muscle mode reads an actuator range; the rest carry none. */
const EMPTY_CTRL_RANGE = new Float32Array(0);
/** What `applyAction` implements; a term of any other type is skipped with a warning. */
const SUPPORTED_CONTROL_TYPES: ReadonlySet<string> = new Set<ControlType>([
  'joint_position',
  'joint_position_reference',
  'joint_position_command',
  'joint_position_relative',
  'joint_velocity',
  'torque',
  'muscle_activation',
]);

/** A muscle term's mode, falling back to the pre-`mode` `normalize` flag. */
function readMuscleMode(term: Record<string, unknown>): MuscleMode {
  const mode = term.mode;
  if (mode === 'sigmoid' || mode === 'direct' || mode === 'excitation') return mode;
  return term.normalize === false ? 'excitation' : 'sigmoid';
}

/** Only for a policy-less scene; a policy carries its own rate in `controlDt`. */
const DEFAULT_VIEWER_CONTROL_DT = 0.02;

/** The frame time every XR rate is scaled by, capped so a slept tab is not a teleport. */
const MAX_XR_FRAME_SECONDS = 0.1;

/** mjlab's viewer stops a physics burst after one frame, so the renderer gets its turn. */
const BURST_MS = 1000 / 60;
/** The most often a host hears that the MDP changed: a held reset notifies every step. */
const MDP_NOTIFY_MS = 100;

/** The operator's view of the running MDP's terminations and events. */
export interface MdpReport {
  /** Resets since the engine started. */
  episode: number;
  /** Episode time, in seconds, as of this report. */
  time: number;
  /** `changed` when the operator moved a term off the build's default. */
  terminations: Array<TerminationTermReport & { changed: boolean }>;
  events: Array<EventTermReport & { changed: boolean }>;
  /** The soonest reset a delayed termination holds. */
  pendingReset: { term: string; at: number } | null;
  /**
   * The term whose freeze paused the simulation, until a reset ends it; `resumesAt` is when a
   * timed freeze does (`Date.now()` milliseconds), null for one that waits for a reset.
   */
  frozenBy: { term: string; at: number; resumesAt: number | null } | null;
  activity: ReadonlyArray<LoggedActivity>;
}

type StructuredSensorDescriptor =
  | RaycastSensorDescriptor
  | ContactSensorDescriptor
  | CameraSensorDescriptor;

/**
 * Descriptors for the structured sensors this policy's graphs read, by kind. Terminations
 * carry them too, not just observation groups (`ee_ground_collision` is termination-only).
 */
function collectStructuredSensors(config: PolicyConfig): {
  raycast: Record<string, RaycastSensorDescriptor>;
  contact: Record<string, ContactSensorDescriptor>;
  camera: Record<string, CameraSensorDescriptor>;
} {
  // No prototype: a sensor named `__proto__` is kept, counted and charged like any other.
  const raycast: Record<string, RaycastSensorDescriptor> = Object.create(null);
  const contact: Record<string, ContactSensorDescriptor> = Object.create(null);
  const camera: Record<string, CameraSensorDescriptor> = Object.create(null);
  const owners: Array<{ sensors?: Record<string, StructuredSensorDescriptor> }> = [
    ...Object.values(config.observations ?? {}),
    ...Object.values(config.terminations ?? {}),
  ] as Array<{ sensors?: Record<string, StructuredSensorDescriptor> }>;
  for (const owner of owners) {
    for (const [name, descriptor] of Object.entries(owner?.sensors ?? {})) {
      if (descriptor.kind === 'contact') contact[name] = descriptor;
      else if (descriptor.kind === 'camera') camera[name] = descriptor;
      else raycast[name] = descriptor;
    }
  }
  return { raycast, contact, camera };
}

/** A policy with its ONNX weights resolved to bytes; motion data stays lazy. */
export type ResolvedPolicy = {
  config: PolicyConfig;
  onnx: ArrayBuffer;
  /** Traced term graphs, keyed by the config-relative path. */
  graphs?: Array<{ name: string; data: ArrayBuffer }>;
  motions: Array<{ name: string; data: Bytes; default?: boolean }>;
  /** Policy-scoped custom terms (observations / terminations / commands). */
  plugins?: EnginePlugins;
};

/** A splat with its bytes resolved. */
export type ResolvedSplat = {
  data: ArrayBuffer;
  collider?: ArrayBuffer | null;
  transform?: SplatTransform;
};

/** A skin with its bytes resolved. */
export type ResolvedSkin = {
  data: ArrayBuffer;
  config: SkinConfig;
};

/** A full scene ready to build: model bytes plus resolved policy/splat/config. */
export type ResolvedScene = {
  model: ArrayBuffer;
  /** `mjz` unless the build wrote the scene from `add_scene(model=...)`. */
  modelFormat?: ModelFormat;
  policy?: ResolvedPolicy | null;
  splat?: ResolvedSplat | null;
  skin?: ResolvedSkin | null;
  /** The scene's own muscle view over the default, the one `resetMuscleView` returns to. */
  muscles?: Partial<MuscleView> | null;
  viewer?: ViewerConfig | null;
  /** How the scene is drawn; absent, as MuJoCo's classic renderer with its defaults. */
  graphics?: GraphicsInput | null;
  /** Spawn positions the event terms of any policy on this scene may draw from. */
  terrainData?: TerrainData | null;
  /** Seconds per control step (mjlab's `step_dt`). */
  controlDt?: number | null;
  /** Scene-scoped custom terms (events). */
  plugins?: EnginePlugins;
  /** What each term does when the scene opens, by name; `clearTermOverrides` returns to it. */
  termDefaults?: TermDefaults | null;
};

/** A session granted from the host's click, waiting for `startXr`. */
export type XrRequest = {
  id: XrSessionId;
  session: XRSession;
  /** Whether it asked for `hand-tracking`: a session granted without it tracks none. */
  hands: boolean;
};

type MotionCommandTerm = {
  setSelectedMotion(name: string | null): Promise<boolean> | boolean;
  getSelectedMotionName?(): string | null;
};

function isMotionCommandTerm(term: unknown): term is MotionCommandTerm {
  return (
    typeof term === 'object' &&
    term !== null &&
    typeof (term as MotionCommandTerm).setSelectedMotion === 'function'
  );
}

/** Thrown when a scene exceeds the browser's 2 GB WebAssembly memory limit. */
export class WasmMemoryLimitError extends Error {
  constructor() {
    super(
      "This scene cannot be loaded because it exceeds the browser's " +
        'WebAssembly 2 GB memory limit. ' +
        'Try closing other browser tabs or reloading the page to free memory.'
    );
    this.name = 'WasmMemoryLimitError';
  }
}

// mj_loadXML surfaces OOM via four distinct paths depending on which internal
// allocator hits the 2 GB ceiling first (null return, MuJoCo error string,
// lodepng error string, or raw bad_alloc).
function isWasmOom(error: unknown): boolean {
  const msg = error instanceof Error ? error.message : String(error);
  return (
    msg.includes('MjModel loading returned null') ||
    msg.includes('Could not allocate memory') ||
    msg.includes('memory allocation failed') ||
    msg.includes('bad_alloc')
  );
}

type BodyState = {
  position: THREE.Vector3;
  quaternion: THREE.Quaternion;
};

export class mjswanRuntime {
  private mujoco: MainModule;
  private container: HTMLElement;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private renderer: THREE.WebGLRenderer;
  private controls: OrbitControls;
  private mjModel: MjModel | null;
  private mjData: MjData | null;
  private bodies: Record<number, THREE.Group> | null;
  private lights: THREE.Light[];
  private mujocoRoot: THREE.Group | null;
  private lastSimState: {
    bodies: Map<number, BodyState>;
    tendons: ReturnType<typeof createTendonState>;
  };
  private dynamicBodyIds: Set<number> | null;
  private loopPromise: Promise<void> | null;
  private running: boolean;
  private timestep: number;
  /** The model's `vis.map.znear`, read once a load; MuJoCo's default until one loads. */
  private znear = 0.01;
  private decimation: number;
  private readonly controlStep = new ControlStep({
    decimation: () => this.decimation,
    begin: () => this.beginControlStep(),
    resume: (): Promise<void> => this.requests.landed(),
    physics: (from, to) => this.executeSimulationSteps(from, to),
    end: (diverged) => this.endControlStep(diverged),
    snapshot: () => this.updateCachedState(),
    halted: () => !this.running,
  });
  /** Null for a policy-less scene. */
  private controlDt: number | null;
  private loadingScene: Promise<void> | null;
  private resizeObserver: ResizeObserver | null;
  private readonly interaction: InteractionManager;
  /** The weld slots a scene carries, shared by the pointer and the tracked hands. */
  private readonly weldHold = new WeldHold();
  /** Whether this scene got the grab anchor (see `injectViewerBodies`). */
  private grabInjected = false;
  /** The anchor went into an unprefixed model only because no policy came with it. */
  private injectedWithoutPolicy = false;
  /** Every body the viewer added: never part of the scene's own bounds or camera target. */
  private injectedBodyIds: ReadonlySet<number> = new Set();
  /** A policy is loaded, or will load onto the model being built. */
  private sceneHasPolicy = false;
  /**
   * The scene came with a policy. Stays true once that policy is cleared: its policies are
   * sized to the model as loaded, so a rebuild adds nothing that would widen it.
   */
  private sceneLoadedWithPolicy = false;
  private policyRunner: PolicyRunner | null;
  private policyStateBuilder: PolicyStateBuilder | null;
  private initialQpos: number[] | null;
  private initialQvel: number[] | null;
  /**
   * The resets and events asked for by hand. An event graph runs one call at a time, so one in
   * flight across the reset chain would drop the reset's own write.
   */
  private readonly requests = new BetweenSteps({
    paused: () => !this.running,
    stepUnderWay: (): Promise<void> | null => this.controlStep.underWay(),
    settled: () => this.commandManager.settled(),
  });
  /** A frozen termination's reset, which waits for the freeze to end. Any reset settles it. */
  private resetOwed = false;
  private actionManager: ActionManager | null;
  private onnxModule: OnnxModule | null;
  private onnxInputDict: Record<string, ort.Tensor> | null;
  private onnxInferencing: boolean;
  private onnxTimeStep: number;
  /** The last inference error logged: one that repeats every frame is logged once. */
  private lastInferenceError: string | null = null;
  /** Control steps since the last reset: mjlab's `episode_length_buf`, which graphs read. */
  private episodeLength = 0;
  private terminationManager: TerminationManager | null;
  private eventManager: EventManager | null;
  private terrainData: TerrainData | null;
  /** A late async XR support check must not report after teardown. */
  private disposed = false;
  private readonly passthrough: Passthrough;
  /** What a host shows before it adds a geom, and where it would go. */
  private readonly preview: GeomPreview;
  /** The host's rules for a `.mjz` it did not build; none for one it did. */
  private readonly archive: ArchiveLimits | undefined;
  private readonly picker: SurfacePicker;
  private readonly handMocap: HandMocap;
  /** The hand-tracking switch, applied at the next model build. */
  private handTrackingEnabled: boolean;
  private modelHasHands = false;
  private xrSupported: Record<XrSessionId, boolean> = { vr: false, ar: false };
  /** Counts support checks, so a slower earlier one cannot overwrite a later answer. */
  private xrCheck = 0;
  /** The session `requestXr` was granted, until it ends. */
  private xrSession: XRSession | null = null;
  private activeXr: XrSessionId | null = null;
  private enteringXr = false;
  /** Called when `xrSessions()` or `handTrackingReport()` may have changed. */
  onXrChange: (() => void) | null = null;
  /** Called, at most every `MDP_NOTIFY_MS` and never inside a step, when `mdpReport()` may have changed. */
  onMdpChange: (() => void) | null = null;
  private mdpNotify: ReturnType<typeof setTimeout> | null = null;
  private lastMdpNotify = 0;
  /** The operator's overrides, by term name, outliving the MDP they were set on. */
  private readonly termOverrides = new TermOverrides();
  private readonly mdpActivity = new ActivityLog();
  /** Resets since the engine started, so an activity names its episode. */
  private episodeCount = 0;
  private frozenBy: MdpReport['frozenBy'] = null;
  /** `Date.now()` at the freeze, so a new timed freeze is counted from it. */
  private frozenSince = 0;
  /**
   * Called when a termination's freeze paused the loop, which no verb of the host's did, and
   * again when its timing changes: the host ends a timed freeze at `resumesAt`.
   */
  onFreeze: ((resumesAt: number | null) => void) | null = null;
  /** The scene MJCF as shipped, so a rebuild can add or drop the hands. Null for `.mjb`. */
  private sceneXml: { file: string; text: string } | null = null;
  /** When the last model's files were dated (`resetWorking`). */
  private workingTime = 0;
  private modelFormat: ModelFormat | null = null;
  private scenePrefixed = false;
  /** Loaded again onto the new model by a rebuild. */
  private currentPolicy: ResolvedPolicy | null = null;
  /** Parent of the camera and hands: what XR locomotion moves. Identity outside a session. */
  private readonly xrRig: THREE.Group;
  private readonly xrClock = new THREE.Clock(false);
  /** three has not written a head pose yet on a session's first frame. */
  private xrFirstFrame = true;
  /** Only an opaque session stands the viewer on the terrain; passthrough keeps the room's floor. */
  private groundsRig = false;
  /** The desktop camera from before a session, its position as an offset from the orbit target. */
  private preXrCamera: { offset: THREE.Vector3; fov: number } | null;
  private splatMesh: SplatMesh | null;
  private colliderMesh: THREE.Group | null;
  private currentSplatTransform: SplatTransform;
  /** The skin on show, posed from the robot's bodies; outside the model. */
  private skin: Skin | null = null;
  private muscleDefault: MuscleView = DEFAULT_MUSCLE_VIEW;
  private muscleView: MuscleView = DEFAULT_MUSCLE_VIEW;
  /** The model's muscles, rebuilt with it; null when it has none to draw. */
  private muscles: Muscles | null = null;
  /**
   * Draws the robot a skin hides through it, to see how the two line up. One switch for
   * every skin, so it holds when the menu picks another.
   */
  private readonly xraySwitch: ViewerSwitch = {
    label: 'Xray',
    enabled: false,
    apply: (visible) => {
      this.xray = visible;
      this.drawRobotUnderSkin();
    },
  };
  private xray = false;
  private readonly robotThrough = new SeeThrough();
  private cameraState: ViewerState;
  /** mjviser's "Track camera": whether the view follows the tracked body. */
  private cameraTracking = true;
  private commandManager: CommandManager;
  private readonly debugVizSet: DebugViz;
  private scenePlugins: EnginePlugins;
  private policyPlugins: EnginePlugins;
  /** Every traced graph of the current MDP: observations, terminations, commands, events. */
  private policyGraphs: OnnxSessionCache;
  /**
   * The compiled values of every `mjModel` field a startup randomization has touched, for
   * the life of the model. Restored before the next MDP's startup pass, so randomizations
   * never compound across a policy switch.
   */
  private modelFieldDefaults: ModelFieldDefaults | null;
  /**
   * Shared by every ONNX term's `rand` input. Reseeded at every scene load *and* every
   * policy load, so randomization is a function of (seed, MDP) rather than of playback
   * so far.
   */
  private termRng: SeededRng;
  /** Held so an app recording a session can persist the seed the run used. */
  private readonly termSeed: number;
  private readonly readOnnxSlot: SlotReader;
  private jointBias = new Map<string, number>();
  private clipActions: number | null = null;
  private raycastSensors: Record<string, RaycastSensorDescriptor> = {};
  /** Owned here, not by the slot reader: the history advances per substep. */
  private contactSensors = new ContactSensorSet();
  /** Owned here too: rendering one draws this scene. */
  private cameraSensors = new CameraSensorSet();
  private sensorCameraRenderer: SensorCameraRenderer | null = null;
  /** The loaded model's pieces of the scene's graphics: the reflection, the haze, the planes. */
  private sceneGraphics: SceneGraphics | null = null;
  /** The scene's own graphics settings, and the ones drawn now: a host may override them. */
  private sceneGraphicsSettings: GraphicsSettings = { ...DEFAULT_GRAPHICS };
  private graphics: GraphicsSettings = { ...DEFAULT_GRAPHICS };
  /** mjlab's Camera Feeds: what each camera sensor last saw, and its frustum. */
  readonly cameraFeeds = new CameraFeeds();

  constructor(
    mujoco: MainModule,
    container: HTMLElement,
    termSeed = DEFAULT_TERM_SEED,
    handTracking = false,
    archive?: ArchiveLimits,
  ) {
    this.mujoco = mujoco;
    this.archive = archive;
    this.container = container;
    this.termSeed = termSeed;
    this.commandManager = new CommandManager();
    this.debugVizSet = new DebugViz(this.commandManager, () => ({
      mjModel: this.mjModel,
      mjData: this.mjData,
    }));
    this.scenePlugins = {};
    this.policyPlugins = {};
    this.policyGraphs = new OnnxSessionCache();
    this.modelFieldDefaults = null;
    this.termRng = new SeededRng(termSeed);
    // Lazy: the context is rebuilt on every slot read, and only an `action` slot needs it.
    const lastActions = () => this.policyRunner?.getLastActions() ?? null;
    // Re-reads mjModel/mjData per call so a scene rebuild needs no rewiring.
    this.readOnnxSlot = createSlotReader(
      () => ({
        mujoco: this.mujoco,
        mjModel: this.mjModel,
        mjData: this.mjData,
        commandManager: this.commandManager,
        episodeLength: this.episodeLength,
        lastActions,
        actionTermField: (term, field) => this.actionManager?.getStateField(term, field) ?? null,
        modelDefaults: this.modelFieldDefaults,
      }),
      {
        jointBias: (name) => this.jointBias.get(name) ?? 0,
        raycastSensors: () => this.raycastSensors,
        contactSensors: () => this.contactSensors,
        cameraSensors: () => this.cameraSensors,
      },
    );

    const workingPath = WORKING;
    try {
      this.mujoco.FS.mkdir(workingPath);
    } catch (error: unknown) {
      if (error && typeof error === 'object' && 'code' in error && error.code !== 'EEXIST') {
        console.warn('Failed to create /working directory:', error);
      }
    }
    try {
      this.mujoco.FS.mount(this.mujoco.MEMFS, { root: '.' }, workingPath);
    } catch (error: unknown) {
      if (error && typeof error === 'object' && 'code' in error && error.code !== 'EEXIST' && error.code !== 'EBUSY') {
        console.warn('Failed to mount MEMFS at /working:', error);
      }
    }

    const { width, height } = this.getSize();

    this.scene = new THREE.Scene();
    this.scene.name = 'scene';

    this.camera = new THREE.PerspectiveCamera(45, width / height, NEAR_PLANE, 1000);
    this.camera.name = 'PerspectiveCamera';
    this.camera.position.set(2.0, 1.7, 1.7);
    this.xrRig = new THREE.Group();
    this.xrRig.name = 'XR Rig';
    this.xrRig.add(this.camera);
    this.scene.add(this.xrRig);

    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.xr.enabled = true;
    this.renderer.setPixelRatio(window.devicePixelRatio);
    this.renderer.setSize(width, height);
    // Always on: the shadow switches are the lights' (`SceneGraphics.apply`).
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    applyToRenderer(this.renderer, this.graphics);
    this.container.appendChild(this.renderer.domElement);

    // Always created: the hand spaces stay empty until a session is granted `hand-tracking`.
    const hands = [0, 1].map((i) => this.renderer.xr.getHand(i));
    // Spheres, not the `mesh` profile: that one fetches a glTF from a CDN, and a built
    // mjswan app is self-contained.
    const handModels = new XRHandModelFactory();
    for (const hand of hands) {
      hand.add(handModels.createHandModel(hand, 'spheres'));
      this.xrRig.add(hand);
    }
    this.handMocap = new HandMocap(hands, this.weldHold);
    this.handTrackingEnabled = handTracking;

    void this.checkXrSupport();
    navigator.xr?.addEventListener('devicechange', this.onXrDeviceChange);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(0, 0.2, 0);
    this.controls.panSpeed = 2;
    this.controls.zoomSpeed = 1;
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.1;
    this.controls.screenSpacePanning = true;
    this.controls.update();

    this.interaction = new InteractionManager({
      scene: this.scene,
      renderer: this.renderer,
      camera: this.camera,
      container: this.container,
      controls: this.controls,
      sim: () => this.interactionSim(),
      weld: this.weldHold,
      paused: () => !this.running,
    });

    this.passthrough = new Passthrough(this.scene);
    this.preview = new GeomPreview(this.scene, this.renderer.domElement, this.camera);
    this.picker = new SurfacePicker(mujoco);
    this.preXrCamera = null;
    this.renderer.xr.addEventListener('sessionstart', this.onXrSessionStart);
    this.renderer.xr.addEventListener('sessionend', this.onXrSessionEnd);

    this.renderer.setAnimationLoop(this.render);
    window.addEventListener('resize', this.onWindowResize);

    if ('ResizeObserver' in window) {
      this.resizeObserver = new ResizeObserver(() => this.onWindowResize());
      this.resizeObserver.observe(this.container);
    } else {
      this.resizeObserver = null;
    }

    this.lastSimState = {
      bodies: new Map(),
      tendons: createTendonState(),
    };
    this.dynamicBodyIds = null;

    this.mjModel = null;
    this.mjData = null;
    this.bodies = null;
    this.lights = [];
    this.mujocoRoot = null;
    this.loopPromise = null;
    this.running = false;
    this.timestep = 0.001;
    this.decimation = 1;
    this.controlDt = null;
    this.loadingScene = null;
    this.policyRunner = null;
    this.policyStateBuilder = null;
    this.initialQpos = null;
    this.initialQvel = null;
    this.actionManager = null;
    this.onnxModule = null;
    this.onnxInputDict = null;
    this.onnxInferencing = false;
    this.onnxTimeStep = 0;
    this.clipActions = null;
    this.terminationManager = null;
    this.eventManager = null;
    this.terrainData = null;
    this.splatMesh = null;
    this.colliderMesh = null;
    this.currentSplatTransform = {};
    this.cameraState = { trackBodyId: null, prevBodyPos: null };
  }

  async loadEnvironment(scene: ResolvedScene): Promise<void> {
    // Before anything is torn down, so a refused scene leaves the current one running.
    checkModelFormat(scene.modelFormat ?? 'mjz', this.archive);
    // Before the graph swap below, or a running term steps a session it just released.
    await this.stopForTeardown();
    this.scenePlugins = scene.plugins ?? {};
    this.terrainData = scene.terrainData ?? null;
    // Before `loadPolicyConfig`, which hands every term its override.
    this.termOverrides.setDefaults(scene.termDefaults);
    // Before the model is built: it decides whether the grab anchor is injected.
    this.sceneHasPolicy = !!scene.policy;
    this.sceneLoadedWithPolicy = !!scene.policy;
    // Needed before `buildSceneFromModel`, which derives `decimation` from it.
    this.controlDt = scene.controlDt && scene.controlDt > 0 ? scene.controlDt : null;
    // Reseed so two loads of the same scene draw the same randomness.
    this.termRng = new SeededRng(this.termSeed);
    // Events belong to the policy's MDP; `loadPolicyConfig` builds their manager.
    this.eventManager = null;
    this.modelFieldDefaults = null;

    // Dispose previous splat/collider before switching scenes
    if (this.splatMesh) {
      splatModule!.disposeSplat(this.splatMesh, this.scene);
      this.splatMesh = null;
    }
    if (this.colliderMesh) {
      colliderModule!.disposeCollider(this.colliderMesh, this.scene);
      this.colliderMesh = null;
    }
    this.disposeSkin();
    this.muscleDefault = mergeMuscleView(DEFAULT_MUSCLE_VIEW, scene.muscles ?? {});
    this.muscleView = this.muscleDefault;

    // Initialize CommandManager with default velocity commands
    this.initializeCommands();

    // A host's override lasts until the next load.
    this.sceneGraphicsSettings = mergeGraphics(DEFAULT_GRAPHICS, scene.graphics);
    this.graphics = this.sceneGraphicsSettings;

    // Clear current references before loading the new scene.
    this.releaseModel();
    this.bodies = null;
    this.lights = [];
    this.mujocoRoot = null;
    this.dynamicBodyIds = null;

    await this.buildSceneFromModel(scene.model, scene.modelFormat ?? 'mjz');
    // A fresh model: nothing snapshotted yet, nothing to restore.
    if (this.mjModel) this.modelFieldDefaults = new ModelFieldDefaults(this.mjModel);

    if (scene.splat) {
      await this.applySplat(scene.splat);
    }
    if (scene.skin) {
      await this.applySkin(scene.skin);
    }

    // Builds the MDP's event manager and fires its startup pass before the reset.
    await this.loadPolicyConfig(scene.policy ?? null);

    this.applyViewerConfig(scene.viewer ?? null);

    this.running = true;
    void this.startLoop();
  }

  /** Context every event term writes through; re-read per call (scene reloads). */
  private eventContext(): EventContext {
    return {
      mujoco: this.mujoco,
      mjModel: this.mjModel,
      mjData: this.mjData,
      modelDefaults: this.modelFieldDefaults,
      terrainData: this.terrainData,
    };
  }

  /** Clear only; terms are registered from the policy config in `loadPolicyConfig`. */
  private initializeCommands(): void {
    this.commandManager.clear();
  }

  /** Initialize commands from policy config */
  private initializeCommandsFromConfig(
    commands: CommandsConfig,
    context: CommandTermContext
  ): void {
    const commandManager = this.commandManager;
    commandManager.initialize(commands, context, this.policyPlugins.commands);
    console.log('[mjswanRuntime] Commands loaded from policy config:', Object.keys(commands));
  }

  /**
   * Reset the simulation; callable from the UI via the CommandManager. Deferred to the next
   * step boundary, as mjlab's viewer does, so it never lands mid-inference (`BetweenSteps`).
   */
  resetSimulation(): void {
    this.requests.request('reset', () => this.applyRequestedReset());
    console.log('[mjswanRuntime] Simulation reset');
  }

  /** mjlab's `env.reset()`: the whole `_reset_idx`, terminations included. */
  private async applyRequestedReset(): Promise<void> {
    try {
      await this.resetSimulationState();
    } catch (error) {
      console.warn('[mjswanRuntime] reset terms failed:', error);
    }
    this.terminationManager?.reset();
  }

  async setSelectedMotion(motionName: string | null): Promise<boolean> {
    const term = this.commandManager.getTerm('motion');
    if (!isMotionCommandTerm(term)) {
      return false;
    }
    const accepted = await term.setSelectedMotion(motionName);
    if (accepted) {
      this.resetSimulation();
    }
    return accepted;
  }

  getSelectedMotionName(): string | null {
    const term = this.commandManager.getTerm('motion');
    if (!isMotionCommandTerm(term)) {
      return null;
    }
    return term.getSelectedMotionName?.() ?? null;
  }

  private async buildScene(modelPath: string): Promise<void> {
    if (this.loadingScene) {
      await this.loadingScene;
    }

    this.loadingScene = (async () => {
      const existingRoot = this.scene.getObjectByName('MuJoCo Root');
      if (existingRoot) {
        this.scene.remove(existingRoot);
      }
      this.sceneGraphics?.dispose();
      this.sceneGraphics = null;

      const parent = { scene: this.scene };

      [this.mjModel, this.mjData, this.bodies, this.lights] = await loadSceneFromURL(
        this.mujoco,
        modelPath,
        parent,
        this.renderer.capabilities,
      );

      if (!this.mjModel || !this.mjData) {
        throw new Error('Failed to load MuJoCo model.');
      }

      this.mujocoRoot = this.scene.getObjectByName('MuJoCo Root') as THREE.Group | null;
      if (this.mujocoRoot) {
        this.sceneGraphics = new SceneGraphics(this.mujoco, this.mjModel, this.mujocoRoot, this.scene, this.lights);
      }
      this.applyGraphics();
      this.passthrough.refresh();

      this.mujoco.mj_forward(this.mjModel, this.mjData);
      updateLightsFromData(this.mujoco, this.mjData, this.lights);
      updateHeadlightFromCamera(this.camera, this.lights);
      this.dynamicBodyIds = this.computeDynamicBodyIds(this.mjModel);
      this.syncStaticBodiesFromData();

      if (this.modelHasHands) {
        this.handMocap.bind(this.mujoco, this.mjModel);
      } else {
        this.handMocap.clear();
      }
      this.weldHold.bind(this.mujoco, this.mjModel, [
        ...(this.grabInjected ? [POINTER_WELD] : []),
        ...(this.modelHasHands ? handWeldNames() : []),
      ]);
      // A scene with no policy never reaches `resetSimulationState`, and a keyframe
      // written before injection zero-pads the appended free joints: without this the
      // fingertips spawn at the world origin, inside the scene.
      if (this.modelHasHands) this.handMocap.park(this.mjData);
      // Tagged so `frameCamera` can leave them out: a parked hand waits 100 m up, and
      // with DEBUG_DRAW_BONES on it is drawn there.
      this.injectedBodyIds = this.collectInjectedBodyIds();
      for (const bodyId of this.injectedBodyIds) {
        if (this.bodies[bodyId]) {
          this.bodies[bodyId].userData.injected = true;
        }
      }

      this.znear = this.mjModel.vis.map.znear;
      const timestep = this.mjModel.opt.timestep;
      this.timestep = Number.isFinite(timestep) && timestep > 0 ? timestep : 0.001;
      // Never inferred: a wrong control rate runs the policy off-speed silently.
      this.decimation = decimationFor(this.controlDt ?? DEFAULT_VIEWER_CONTROL_DT, this.timestep);
      this.controlStep.restart();

      this.muscles = Muscles.create(this.mujoco, this.mjModel, this.mujocoRoot ?? this.scene);
      this.muscles?.setView(this.muscleView);

      this.lastSimState.bodies.clear();
      this.updateCachedState();
      // Now, not with the first frame: `frameCamera` measures what is drawn.
      this.mujocoRoot?.deformables?.update();

      this.interaction.onSceneLoaded();
      this.preview.onSceneLoaded();

      this.loadingScene = null;
    })();

    await this.loadingScene;
  }

  /** Frees the model on the WASM heap, which nothing else does. Call with the loop stopped. */
  private releaseModel(): void {
    this.muscles?.dispose();
    this.muscles = null;
    this.mjData?.delete();
    this.mjModel?.delete();
    this.mjData = null;
    this.mjModel = null;
  }

  // No scene cache to reclaim on OOM, so surface it as WasmMemoryLimitError directly.
  private async buildSceneFromModel(model: ArrayBuffer, format: ModelFormat): Promise<void> {
    try {
      // Nothing of the last model stays to be rebuilt: its files go with it.
      this.workingTime = resetWorking(this.mujoco, this.workingTime);
      this.sceneXml = null;
      let modelPath: string;
      this.modelFormat = format;
      if (format === 'mjb') {
        // `loadSceneFromURL` reads a `.mjb` path with `mj_loadModel`. A compiled model has
        // no XML to inject into, so the XR hands and Grab stay off.
        modelPath = 'scene.mjb';
        this.mujoco.FS.writeFile(`${WORKING}/${modelPath}`, new Uint8Array(model));
        this.scenePrefixed = false;
        this.grabInjected = false;
        this.injectedWithoutPolicy = false;
        this.modelHasHands = false;
      } else {
        modelPath = await loadMjzFile(this.mujoco, model, this.archive, this.workingTime);
        const text = readMjcfFile(this.mujoco, `${WORKING}/${modelPath}`);
        this.sceneXml = { file: modelPath, text };
        this.scenePrefixed = isEntityPrefixed(text);
        this.injectViewerBodies(this.wantsHands());
      }
      await this.buildScene(modelPath);
    } catch (error) {
      this.loadingScene = null;
      if (isWasmOom(error)) {
        throw new WasmMemoryLimitError();
      }
      throw error;
    }
  }

  /**
   * Write the scene MJCF to the VFS with the viewer's bodies added. Always starts from the
   * shipped text, so a rebuild can drop the hands as well as add them.
   *
   * For an unprefixed model of a policy scene, the grab anchor is skipped here and the hands
   * by `handTrackingBlocker`: `buildEntityIndex` counts every body of such a model as the
   * entity's, so extra bodies would widen a traced graph's input.
   */
  private injectViewerBodies(hands: boolean): void {
    if (!this.sceneXml) return;
    const { file, text } = this.sceneXml;
    let injected = text;
    this.modelHasHands = hands;
    if (hands) injected = injectHandMocapXml(injected);
    this.grabInjected = this.scenePrefixed || !this.policyScene;
    this.injectedWithoutPolicy = (this.grabInjected || hands) && !this.scenePrefixed;
    if (this.grabInjected) {
      injected = injectPointerGrabXml(injected);
    } else {
      console.warn(
        '[mjswan] grab is off for this scene: it has a policy and the model is not ' +
          'entity-prefixed, so an extra body would change a traced graph\'s input width.',
      );
    }
    this.mujoco.FS.writeFile(`${WORKING}/${file}`, injected);
  }

  async startLoop(): Promise<void> {
    // A load or rebuild finishing after dispose must not restart the loop.
    if (this.disposed) {
      this.running = false;
      return;
    }
    if (this.loopPromise) {
      return this.loopPromise;
    }
    this.running = true;
    this.loopPromise = this.mainLoop();
    return this.loopPromise;
  }

  async setSplat(splat: ResolvedSplat | null): Promise<void> {
    if (this.splatMesh) {
      splatModule!.disposeSplat(this.splatMesh, this.scene);
      this.splatMesh = null;
    }
    if (this.colliderMesh) {
      colliderModule!.disposeCollider(this.colliderMesh, this.scene);
      this.colliderMesh = null;
    }
    if (splat) {
      await this.applySplat(splat);
    }
  }

  private async applySplat(splat: ResolvedSplat): Promise<void> {
    this.currentSplatTransform = splat.transform ?? {};
    splatModule ??= await import('../scene/splat');
    this.splatMesh = splatModule.loadSplat(splat.data, this.currentSplatTransform, this.scene);
    if (splat.collider) {
      colliderModule ??= await import('../scene/collider');
      this.colliderMesh = await colliderModule.loadCollider(splat.collider, this.scene);
    }
  }

  /** `view` over the current one. */
  setMuscleView(view: Partial<MuscleView>): void {
    this.showMuscles(mergeMuscleView(this.muscleView, view));
  }

  resetMuscleView(): void {
    this.showMuscles(this.muscleDefault);
  }

  get muscleReport(): { view: MuscleView; count: number } {
    return { view: this.muscleView, count: this.muscles?.count ?? 0 };
  }

  private showMuscles(view: MuscleView): void {
    this.muscleView = view;
    this.muscles?.setView(view);
    // The loop redraws at its next step; a paused one has none.
    if (!this.running) this.updateCachedState();
  }

  /** Show `skin` in place of the current one (or none); live, the model untouched. */
  async setSkin(skin: ResolvedSkin | null): Promise<void> {
    this.disposeSkin();
    if (skin) await this.applySkin(skin);
  }

  /** Render only, so a file that does not load costs the skin and nothing else. */
  private async applySkin(input: ResolvedSkin): Promise<void> {
    try {
      // Only now: the skin module brings three-vrm and the spring model with it.
      const { Skin } = await import('../skin/skin');
      const skin = await Skin.load(input.data, input.config);
      if (this.disposed || !this.mjModel) {
        skin.dispose();
        return;
      }
      skin.bind(this.mujoco, this.mjModel);
      skin.setGraphics(this.graphics);
      this.scene.add(skin.root);
      this.skin = skin;
      this.drawRobotUnderSkin();
      if (skin.hiddenBodies.length) this.debugVizSet.addSwitch(XRAY_SWITCH, this.xraySwitch);
    } catch (error) {
      console.warn('[mjswanRuntime] skin not loaded; the scene runs without it:', error);
    }
  }

  private disposeSkin(): void {
    const skin = this.skin;
    if (!skin) return;
    this.skin = null;
    this.debugVizSet.removeSwitch(XRAY_SWITCH);
    this.robotThrough.restore();
    // The materials it kept missed any graphics change made meanwhile.
    this.sceneGraphics?.apply(this.graphics);
    this.drawRobot(this.robotUnder(skin), true);
    this.drawTendons(true);
    skin.dispose();
  }

  /** With `hide_robot`, the robot is drawn under its skin only see-through; with `hide_tendons`, its tendons not at all. */
  private drawRobotUnderSkin(): void {
    const skin = this.skin;
    if (!skin) return;
    const robot = this.robotUnder(skin);
    if (this.xray) this.robotThrough.apply(robot);
    else {
      this.robotThrough.restore();
      this.sceneGraphics?.apply(this.graphics);
    }
    this.drawRobot(robot, this.xray);
    this.drawTendons(!skin.hidesTendons);
  }

  private drawTendons(drawn: boolean): void {
    const root = this.mujocoRoot;
    if (root?.cylinders) root.cylinders.visible = drawn;
    if (root?.spheres) root.spheres.visible = drawn;
    this.muscles?.setDrawn(drawn);
  }

  /** What `skin` hides: its robot's bodies, and the model's flexes and skins that hang on them alone. */
  private robotUnder(skin: Skin): THREE.Object3D[] {
    if (!this.bodies) return [];
    const bodies: THREE.Object3D[] = skin.hiddenBodies.map((b) => this.bodies![b]);
    return bodies.concat(this.mujocoRoot?.deformables?.meshesOn(skin.hiddenBodies) ?? []);
  }

  /**
   * Hidden by material, each mesh's own: neither drawn nor shadowed, still hit by the
   * pointer's raycast, and the tracking ghost, a clone with materials of its own, shows.
   */
  private drawRobot(robot: THREE.Object3D[], drawn: boolean): void {
    for (const part of robot) {
      part.traverse((object) => {
        if (!(object as THREE.Mesh).isMesh) return;
        const material = (object as THREE.Mesh).material;
        for (const m of Array.isArray(material) ? material : [material]) m.visible = drawn;
      });
    }
  }

  /** The graphics settings drawn now. */
  getGraphics(): GraphicsSettings {
    return this.graphics;
  }

  /** Which of the three switches change anything in the loaded model. */
  getGraphicsAvailable(): GraphicsAvailable {
    return this.sceneGraphics?.available ?? NO_GRAPHICS_AVAILABLE;
  }

  /** Draw the scene otherwise until the next scene load; the model is untouched. */
  setGraphics(input: GraphicsInput): void {
    this.graphics = mergeGraphics(this.graphics, input);
    this.applyGraphics();
  }

  private applyGraphics(): void {
    applyToRenderer(this.renderer, this.graphics);
    this.sceneGraphics?.apply(this.graphics);
    this.skin?.setGraphics(this.graphics);
    this.preview.setBaseColorDecoded(decodesBaseColor(this.graphics));
  }

  /** Back to the scene's own graphics settings. */
  resetGraphics(): void {
    this.setGraphics(this.sceneGraphicsSettings);
  }

  /** Update transform of the existing splat without disposing/reloading (dev calibration). */
  calibrateSplat(transform: SplatTransform): void {
    this.currentSplatTransform = transform;
    if (this.splatMesh) {
      splatModule!.applySplatTransform(this.splatMesh, transform);
    }
  }

  setSplatVisible(visible: boolean): void {
    if (this.splatMesh) {
      this.splatMesh.visible = visible;
    }
  }

  // playback + commands (driven by the engine's verbs)
  /** Instance-scoped command manager the engine reads/writes and subscribes to. */
  get commands(): CommandManager {
    return this.commandManager;
  }

  get debugViz(): DebugViz {
    return this.debugVizSet;
  }

  /** The seed this instance's traced terms draw from, so an app can persist it. */
  get seed(): number {
    return this.termSeed;
  }

  /** The event controls this scene offers: a button per manual term, a checkbox per interval. */
  eventControls(): EventControl[] {
    return this.eventManager?.controls() ?? [];
  }

  /** Fire one `mode="manual"` event term, between control steps. */
  fireEvent(name: string): void {
    this.requestEvent(name, (events) => events.fire(name, this.eventContext()));
  }

  private requestEvent(name: string, run: (events: EventManager) => Promise<void>): void {
    this.requests.request('event', async () => {
      if (!this.eventManager || !this.mjModel || !this.mjData) return;
      try {
        await run(this.eventManager);
      } catch (error) {
        console.warn(`[mjswanRuntime] event "${name}" asked for by hand failed:`, error);
        return;
      }
      if (!this.mjModel || !this.mjData) return;
      // For the next observation, and for the operator, who sees the write even while paused.
      this.mujoco.mj_forward(this.mjModel, this.mjData);
      this.updateCachedState();
    });
  }

  /** Start or stop one `mode="interval"` term's schedule: the term's own on/off switch. */
  setEventArmed(name: string, armed: boolean): void {
    const term = this.eventManager?.describe().find((entry) => entry.name === name);
    if (term?.mode === 'interval') this.setEventOverride(name, { enabled: armed });
  }

  // operator overrides of MDP terms
  /** Control steps since the reset, in seconds: the clock every override's delay runs on. */
  private episodeTime(): number {
    return this.episodeLength * this.timestep * this.decimation;
  }

  private onTermActivity = (activity: TermActivity): void => {
    this.mdpActivity.push(activity, this.episodeCount);
    this.notifyMdp();
  };

  /** Deferred, so a listener never reads a manager mid-step, and throttled for the countdowns. */
  private notifyMdp(): void {
    if (this.mdpNotify !== null || !this.onMdpChange) return;
    const wait = Math.max(0, this.lastMdpNotify + MDP_NOTIFY_MS - performance.now());
    this.mdpNotify = setTimeout(() => {
      this.mdpNotify = null;
      this.lastMdpNotify = performance.now();
      if (!this.disposed) this.onMdpChange?.();
    }, wait);
  }

  /** Override a termination term, kept by name: one the loaded MDP lacks applies to the next that has it. */
  setTerminationOverride(name: string, patch: TerminationOverridePatch): void {
    const next = this.termOverrides.setTermination(name, patch);
    this.terminationManager?.setOverride(name, next);
    // A freeze set to another length is counted from when it froze.
    if (this.frozenBy?.term === name && isFreeze(next.onFire)) this.timeFreeze(next.onFire);
    this.notifyMdp();
  }

  /** Switch a reset or interval event term on or off, kept by name. */
  setEventOverride(name: string, patch: EventOverridePatch): void {
    this.eventManager?.setOverride(name, this.termOverrides.setEvent(name, patch));
    this.notifyMdp();
  }

  /** Run one event term's write, whatever its mode or switch, between control steps. */
  triggerEvent(name: string): void {
    this.requestEvent(name, (events) => events.trigger(name, this.eventContext()));
  }

  /** Every term back to the scene's defaults, mjlab's where it sets none. */
  clearTermOverrides(): void {
    this.termOverrides.clear();
    for (const { name } of this.terminationManager?.describe() ?? []) {
      this.terminationManager?.setOverride(name, this.termOverrides.termination(name));
    }
    for (const { name } of this.eventManager?.describe() ?? []) {
      this.eventManager?.setOverride(name, this.termOverrides.event(name));
    }
    this.notifyMdp();
  }

  mdpReport(): MdpReport {
    const terminations = this.terminationManager?.describe() ?? [];
    let pendingReset: MdpReport['pendingReset'] = null;
    for (const { name, resetAt } of terminations) {
      if (resetAt !== null && (pendingReset === null || resetAt < pendingReset.at)) {
        pendingReset = { term: name, at: resetAt };
      }
    }
    return {
      episode: this.episodeCount,
      time: this.episodeTime(),
      terminations: terminations.map((t) => ({ ...t, changed: this.termOverrides.changed('termination', t.name) })),
      events: (this.eventManager?.describe() ?? []).map((e) => ({ ...e, changed: this.termOverrides.changed('event', e.name) })),
      pendingReset,
      frozenBy: this.frozenBy,
      activity: this.mdpActivity.list(),
    };
  }

  /** Resume the physics loop (rendering runs continuously regardless). */
  play(): void {
    if (this.frozenBy) {
      this.frozenBy = null;
      this.notifyMdp();
    }
    this.running = true;
    void this.startLoop();
  }

  /** Halt physics; rendering continues so a frozen frame can be orbited. */
  pause(): void {
    // A held body would otherwise keep its force the moment play resumes.
    this.interaction.cancel();
    void this.stop();
    // What was asked for just before lands now, as what is asked for while paused does.
    this.requests.flush();
  }

  // pointer interaction

  getInteractionMode(): InteractionModeId {
    return this.interaction.getMode();
  }

  setInteractionMode(mode: InteractionModeId): void {
    this.interaction.setMode(mode);
  }

  getInteractionParams(mode: InteractionModeId): Readonly<Record<string, number>> {
    return this.interaction.getParams(mode);
  }

  setInteractionParam(mode: InteractionModeId, name: string, value: number): void {
    this.interaction.setParam(mode, name, value);
  }

  interactionModes(): ReturnType<InteractionManager['report']> {
    return this.interaction.report();
  }

  cancelInteraction(): void {
    this.interaction.cancel();
  }

  private interactionSim(): InteractionSim {
    return {
      mujoco: this.mujoco,
      mjModel: this.mjModel,
      mjData: this.mjData,
      dynamicBodyIds: this.dynamicBodyIds,
      controlDt: this.timestep * this.decimation,
      bodies: this.bodies,
    };
  }

  // WebXR

  /** The sessions this device can start. */
  xrSessions(): XrSessionReport[] {
    return xrSessionReports(this.xrSupported, this.activeXr);
  }

  /** Null on a device without VR, where no session could track hands. */
  handTrackingReport(): { available: boolean; reason?: string; enabled: boolean } | null {
    if (!this.xrSupported.vr) return null;
    const reason = this.handTrackingBlockerNow();
    return reason === null
      ? { available: true, enabled: this.handTrackingEnabled }
      : { available: false, reason, enabled: this.handTrackingEnabled };
  }

  setHandTracking(enabled: boolean): void {
    if (enabled === this.handTrackingEnabled) return;
    this.handTrackingEnabled = enabled;
    this.onXrChange?.();
  }

  /**
   * Asks for the session from the host's click: the browser grants one only inside that
   * gesture, so nothing is awaited before the request. `hand-tracking` is decided here,
   * since it has to be in the request. Null when no entry is possible now.
   */
  async requestXr(id: XrSessionId): Promise<XrRequest | null> {
    const xr = navigator.xr;
    if (this.disposed || !xr || !this.xrSupported[id] || this.enteringXr || this.xrSession) return null;
    this.enteringXr = true;
    const hands = this.wantsHands();
    try {
      const session = await xr.requestSession(XR_SESSION_MODES[id], xrSessionInit(id, hands));
      this.xrSession = session;
      session.addEventListener('end', () => this.onXrSessionClosed(session), { once: true });
      return { id, session, hands };
    } catch (error) {
      this.enteringXr = false;
      throw error;
    }
  }

  /**
   * Rebuilds the model when it disagrees with the hand switch, then hands the session to
   * three, which must not render a model about to be replaced. Runs once no other load
   * is, so the scene may have changed since the request, and the hands are decided again.
   */
  async startXr(request: XrRequest, onRebuild?: (addingHands: boolean) => void): Promise<void> {
    const { id, session } = request;
    try {
      // Disposed, or ended from the headset, while it waited.
      if (this.disposed || this.xrSession !== session) {
        await session.end().catch(() => {});
        return;
      }
      const hands = request.hands && this.wantsHands();
      try {
        // No model means an earlier rebuild failed; this retries it.
        if ((hands !== this.modelHasHands || !this.mjModel) && this.sceneXml) {
          onRebuild?.(hands);
          await this.rebuildModel(hands);
        }
        if (this.xrSession !== session) return;
        this.renderer.xr.setReferenceSpaceType('local-floor');
        await this.renderer.xr.setSession(session);
      } catch (error) {
        await session.end().catch(() => {});
        throw error;
      }
      this.activeXr = id;
      this.onXrChange?.();
    } finally {
      this.enteringXr = false;
    }
  }

  async exitXr(): Promise<void> {
    await this.xrSession?.end();
  }

  private onXrSessionClosed(session: XRSession): void {
    if (this.xrSession !== session) return;
    this.xrSession = null;
    this.activeXr = null;
    this.onXrChange?.();
  }

  private wantsHands(): boolean {
    return this.handTrackingEnabled && this.xrSupported.vr && this.handTrackingBlockerNow() === null;
  }

  private handTrackingBlockerNow(): string | null {
    if (this.modelFormat === null) return null;
    return handTrackingBlocker({
      format: this.modelFormat,
      prefixed: this.scenePrefixed,
      hasPolicy: this.policyScene,
    });
  }

  /** A policy runs on this model, or came with the scene and may run on it again. */
  private get policyScene(): boolean {
    return this.sceneHasPolicy || this.sceneLoadedWithPolicy;
  }

  /** Asked again on `devicechange`, since a PC headset can be plugged in after load. */
  private async checkXrSupport(): Promise<void> {
    const xr = navigator.xr;
    if (!xr) return;
    const check = ++this.xrCheck;
    const answers = await Promise.all(
      XR_SESSION_IDS.map(async (id) => {
        try {
          return await xr.isSessionSupported(XR_SESSION_MODES[id]);
        } catch (error: unknown) {
          // Throws in a frame not granted `xr-spatial-tracking`.
          console.warn(`[mjswan] isSessionSupported('${XR_SESSION_MODES[id]}') failed:`, error);
          return false;
        }
      }),
    );
    if (this.disposed || check !== this.xrCheck) return;
    const supported = { ...this.xrSupported };
    XR_SESSION_IDS.forEach((id, i) => {
      supported[id] = answers[i];
    });
    const changed = XR_SESSION_IDS.some((id) => supported[id] !== this.xrSupported[id]);
    this.xrSupported = supported;
    if (changed) this.onXrChange?.();
  }

  private onXrDeviceChange = (): void => {
    void this.checkXrSupport();
  };

  /**
   * Recompile the loaded scene with or without the hand bones, keeping the policy, motion,
   * command values, debug drawings, term overrides, splat and camera. The simulation
   * restarts as after a reset. The hands are appended, so original body ids (and a camera
   * tracking one) stay valid.
   */
  private async rebuildModel(hands: boolean): Promise<void> {
    const wasRunning = this.running;
    await this.stopForTeardown();
    this.interaction.cancel();
    const motion = this.getSelectedMotionName();
    const values = this.commandManager.getValues();
    const drawings = this.debugVizSet.entries();
    const kept = { module: this.onnxModule };

    // Drop everything holding the old model before freeing it: command terms read it every frame.
    this.commandManager.clear();
    this.eventManager = null;
    this.onnxModule = null;
    this.modelFieldDefaults = null;
    // The meshes go with the model: their own materials back, as the scene cache keeps them.
    this.robotThrough.restore();
    this.releaseModel();
    this.bodies = null;
    this.lights = [];
    this.mujocoRoot = null;
    this.dynamicBodyIds = null;

    this.injectViewerBodies(hands);
    try {
      await this.buildScene(this.sceneXml!.file);
    } catch (error) {
      // As `buildSceneFromModel` does, or the next scene load waits on this failure.
      this.loadingScene = null;
      // Free any half-built model, so the next entry finds none and retries.
      this.releaseModel();
      await kept.module?.dispose();
      throw isWasmOom(error) ? new WasmMemoryLimitError() : error;
    }
    if (this.mjModel) this.modelFieldDefaults = new ModelFieldDefaults(this.mjModel);
    // New body groups, all drawn; the skin's body ids hold, as the hands are appended.
    this.drawRobotUnderSkin();
    await this.loadPolicyConfig(this.currentPolicy, kept);
    if (motion !== null) await this.setSelectedMotion(motion);
    for (const [id, value] of Object.entries(values)) this.commandManager.setValue(id, value);
    for (const { id, enabled } of drawings) this.debugVizSet.set(id, enabled);

    if (wasRunning) {
      this.running = true;
      void this.startLoop();
    }
  }

  get isRunning(): boolean {
    return this.running;
  }

  // camera (spherical, MuJoCo coordinates)
  /** Read the current camera pose back in spherical MuJoCo coordinates. */
  getCameraView(): CameraView {
    const offset = threeToMjcCoordinate(this.camera.position.clone().sub(this.controls.target));
    const target = threeToMjcCoordinate(this.controls.target.clone());
    return {
      lookat: [target.x, target.y, target.z],
      ...cameraAngles(offset),
      fovy: this.camera.fov,
    };
  }

  get isCameraTracking(): boolean {
    return this.cameraTracking;
  }

  /** Turned back on, the view jumps to the body keeping its angle and zoom, as in mjviser. */
  setCameraTracking(enabled: boolean): void {
    if (enabled && !this.cameraTracking) {
      const body = this.cameraState.trackBodyId;
      if (body !== null && this.mjData) {
        const bodyPos = mjcToThreeCoordinate(this.mjData.xpos.slice(body * 3, body * 3 + 3));
        this.camera.position.add(bodyPos.clone().sub(this.controls.target));
        this.controls.target.copy(bodyPos);
        this.controls.update();
      }
      this.cameraState.prevBodyPos = null;
    }
    this.cameraTracking = enabled;
  }

  /** Overwrite the camera pose; body tracking and OrbitControls both stay live. */
  setCameraView(view: Partial<CameraView>): void {
    const cur = this.getCameraView();
    const lookat = view.lookat ?? cur.lookat;
    const distance = view.distance ?? cur.distance;
    const elevation = view.elevation ?? cur.elevation;
    const azimuth = view.azimuth ?? cur.azimuth;
    this.camera.fov = view.fovy ?? cur.fovy;
    this.camera.updateProjectionMatrix();
    this.camera.position.copy(computeCameraPosition(lookat, distance, elevation, azimuth));
    this.controls.target.copy(mjcToThreeCoordinate(lookat));
    this.controls.update();
  }

  /** A geom drawn where a host would add one, never simulated; a scene load keeps it. */
  showPreview(input: PreviewInput): void {
    this.preview.show(input, this.mjModel ? lightSpecularRatio(this.mjModel) : 1);
  }

  hidePreview(): void {
    this.preview.hide();
  }

  previewHit(clientX: number, clientY: number): boolean {
    return this.preview.hit(clientX, clientY);
  }

  onPreviewChange(listener: PreviewListener): () => void {
    return this.preview.onChange(listener);
  }

  /** The surface under a point of the canvas, or null over nothing or before a scene loads. */
  pickSurface(clientX: number, clientY: number): PickHit | null {
    if (!this.mjModel || !this.mjData) return null;
    const rect = this.renderer.domElement.getBoundingClientRect();
    return this.picker.pick(this.mjModel, this.mjData, this.camera, rect, clientX, clientY);
  }

  /** Re-fit the camera to the current scene bounds, keeping azimuth/elevation. */
  frameCamera(): void {
    if (!this.mujocoRoot) {
      return;
    }
    const box = new THREE.Box3();
    expandSceneBounds(box, this.mujocoRoot);
    if (box.isEmpty()) {
      return;
    }
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3()).length();
    const fov = (this.camera.fov * Math.PI) / 180;
    const fitDistance = size / (2 * Math.tan(fov / 2));
    const cur = this.getCameraView();
    const lookat = threeToMjcCoordinate(center);
    this.setCameraView({
      lookat: [lookat.x, lookat.y, lookat.z],
      distance: fitDistance > 0 ? fitDistance : cur.distance,
    });
  }

  async stop(): Promise<void> {
    this.running = false;
    const pending = this.loopPromise;
    if (pending) {
      await pending;
    }
    this.loopPromise = null;
  }

  /** `stop`, and nothing asked for by hand left to write the model about to be freed. */
  private async stopForTeardown(): Promise<void> {
    this.requests.clear();
    await this.stop();
    this.requests.clear();
    await this.requests.landed();
  }

  /**
   * Caught, or an escaping throw leaves `loopPromise` rejected for good: `startLoop`
   * returns it instead of restarting and `stop()` re-throws it, wedging `loadScene` too.
   * Stops rather than skips: what reaches here is config, identical next frame.
   */
  private async mainLoop(): Promise<void> {
    try {
      await this.runLoop();
    } catch (error) {
      this.running = false;
      console.error('[mjswanRuntime] simulation loop stopped:', error);
    } finally {
      this.loopPromise = null;
    }
  }

  private async runLoop(): Promise<void> {
    let budget = 0;
    let last = performance.now();
    while (this.running) {
      const now = performance.now();
      budget += now - last;
      last = now;
      const stepMs = this.timestep * 1000;
      if (!this.mjModel || !this.mjData) {
        budget = 0;
      } else if (budget >= stepMs) {
        budget = await this.controlStep.spend(budget, stepMs, now + BURST_MS);
      }
      if (budget < stepMs) {
        await new Promise((resolve) => setTimeout(resolve, stepMs - budget));
      } else {
        // Behind schedule: yield anyway, or rAF stops firing and the tab hangs at 100% CPU.
        await yieldToBrowser();
      }
    }
  }

  /**
   * A control step mirrors mjlab's `ManagerBasedRlEnv.step()`, one forward per step:
   * action → physics → term → interval event → reset → forward → command → obs. This is
   * the part before the physics, which starts at the observation.
   */
  private async beginControlStep(): Promise<void> {
    if (this.resetOwed) this.resetSimulation();
    await this.requests.drain();
    if (!this.policyRunner || !this.policyStateBuilder) return;
    // A traced command's update lands asynchronously; mjlab's step has it before the observation.
    await this.commandManager.settled();
    const state = this.policyStateBuilder.build();
    const obs = await this.policyRunner.collectObservationsByKey(state);
    const fresh = await this.runOnnxInference(obs);
    await this.processActions(fresh);
  }

  /** The part of a control step after the physics, in mjlab's order (`endStep`). */
  private async endControlStep(diverged: boolean): Promise<void> {
    if (!this.mjModel || !this.mjData) return;
    const target = this.timestep * this.decimation;
    this.episodeLength += 1;
    // Held across the awaits below: `setPolicy` can null the field mid-step.
    const terminations = this.terminationManager;

    await endStep({
      // Pre-forward, as in mjlab: derived state lags by one substep, consistently.
      terminate: async () => {
        // mj_step's own reset lands on qpos0 with no reset events: mjswan's full reset follows.
        if (diverged) return true;
        if (!terminations || !this.policyStateBuilder) return false;
        const verdict = await terminations.evaluate(this.policyStateBuilder.build());
        const freezeBy = verdict.frozen[0];
        if (freezeBy === undefined) return verdict.done;
        // The frame that made it fire stays on screen; a reset it owes waits for the freeze to end.
        this.resetOwed = this.requests.cancelResets() || verdict.done || this.resetOwed;
        this.freezeOnTerm(freezeBy);
        return false;
      },
      // Awaited so the terms resolve in config order, and before the reset writes over them.
      interval: async () => {
        try {
          await this.eventManager?.tick(target, this.eventContext());
        } catch (error) {
          console.warn('[mjswanRuntime] interval events failed:', error);
        }
      },
      // Awaited so the writes precede the forward; caught so a failure costs a reset.
      reset: async () => {
        try {
          await this.resetSimulationState({ forward: false });
        } catch (error) {
          console.warn('[mjswanRuntime] reset terms failed:', error);
        }
        // Last, as in mjlab's `_reset_idx`.
        terminations?.reset();
      },
      forward: () => {
        if (!this.mjModel || !this.mjData) return;
        this.mujoco.mj_forward(this.mjModel, this.mjData);
        this.updateCachedState();
      },
      commands: (afterReset) => {
        this.commandManager.update(target, afterReset);
        this.debugVizSet.update();
      },
    });
    if (this.terminationManager?.holding) this.notifyMdp();
  }

  /** A termination's freeze: the loop ends after this step, as `pause` would end it. */
  private freezeOnTerm(term: string): void {
    this.running = false;
    this.requests.flush();
    this.interaction.cancel();
    this.frozenSince = Date.now();
    this.frozenBy = { term, at: this.episodeTime(), resumesAt: null };
    this.onTermActivity({ kind: 'termination', name: term, what: 'frozen', time: this.episodeTime() });
    this.timeFreeze(this.termOverrides.termination(term).onFire);
  }

  /** When the freeze ends, as `onFire` says; the host is told either way. */
  private timeFreeze(onFire: OnFire): void {
    if (!this.frozenBy) return;
    const seconds = freezeOf(onFire);
    this.frozenBy = { ...this.frozenBy, resumesAt: seconds === null ? null : this.frozenSince + seconds * 1000 };
    this.onFreeze?.(this.frozenBy.resumesAt);
  }

  /** `kept` holds a rebuild's ONNX sessions: bound to no model, they are reused, not rebuilt. */
  async loadPolicyConfig(
    policy: ResolvedPolicy | null,
    kept?: { module: OnnxModule | null },
  ): Promise<void> {
    const outgoing = this.onnxModule;
    // Events asked of the outgoing MDP have nowhere to land, and the load is a reset itself.
    this.requests.clear();
    this.currentPolicy = policy;
    this.sceneHasPolicy = policy !== null;
    this.policyPlugins = policy?.plugins ?? {};
    this.policyRunner = null;
    this.policyStateBuilder = null;
    this.actionManager = null;
    this.onnxModule = null;
    this.onnxInputDict = null;
    this.onnxInferencing = false;
    this.onnxTimeStep = 0;
    this.lastInferenceError = null;
    this.terminationManager = null;
    // The outgoing MDP's events go with it; `terrainData` stays, it is the scene's.
    this.eventManager = null;
    // Before the releases below: `setPolicy` runs live.
    this.commandManager.clear();
    await outgoing?.dispose();
    if (!kept) await this.policyGraphs.clear();
    this.jointBias.clear();
    this.clipActions = null;
    this.raycastSensors = {};
    this.contactSensors = new ContactSensorSet();
    this.cameraSensors = new CameraSensorSet();
    this.cameraFeeds.clear();
    this.debugVizSet.clear();

    // An MDP switch, in order: restore every model field the previous startup pass
    // touched, reseed, then apply the incoming MDP's startup events over the compiled
    // values. Restoring runs even with no policy following, so clearing the policy leaves
    // the scene as compiled. See context/document.md.
    restoreModelFields(this.modelFieldDefaults, this.mujoco, this.mjModel, this.mjData);
    this.termRng = new SeededRng(this.termSeed);

    if (!policy) {
      // Start from a reset (keyframe 0, not qpos0), as a built mjlab env does, without a
      // removed policy's initial state.
      this.initialQpos = null;
      this.initialQvel = null;
      await this.resetSimulationState();
      return;
    }

    if (!this.mjModel || !this.mjData) {
      // A caller-ordering mistake, not a bad bundle: unreachable from the app.
      console.warn('Policy config loaded before MuJoCo model is ready.');
      return;
    }

    if (this.injectedWithoutPolicy) {
      // `injectViewerBodies` only saw the policy the model was built for, not this one.
      console.warn(
        '[mjswan] this scene was loaded without a policy, so the viewer added its grab ' +
          'anchor or tracked hands to a model that does not namespace its elements. A ' +
          'traced graph indexed by body or geom will be fed the wrong width. Load the ' +
          'scene with the policy selected to get the model without them.',
      );
    }

    try {
      const config = policy.config;
      const structured = collectStructuredSensors(config);
      // Before any graph runs: a startup event and a command reset run theirs during the load.
      const budget = new BufferBudget();
      reserveTermFeeds(config, budget, structured);
      // An actuator law is evaluated in step, never by ONNX Runtime.
      const actuatorRefs = actuatorGraphRefs(config);
      if (!kept) await this.policyGraphs.load((policy.graphs ?? []).filter((g) => !actuatorRefs.has(g.name)));
      if (config.events && config.events.length > 0) {
        this.eventManager = new EventManager(
          config.events,
          { ...this.scenePlugins.events, ...this.policyPlugins.events },
          {
            sessions: this.policyGraphs,
            rng: this.termRng,
            readSlot: this.readOnnxSlot,
          },
          { now: () => this.episodeTime(), onActivity: this.onTermActivity },
        );
        for (const [name, override] of this.termOverrides.eventEntries()) {
          this.eventManager.setOverride(name, override);
        }
        console.log(
          `[EventManager] ${this.eventManager.size} event term(s) loaded ` +
            `(${this.policyGraphs.size} traced graph(s) in this MDP)`,
        );
        // `mode="startup"` fires once per MDP before its first reset, as mjlab fires it
        // at env construction, over the model `restore()` just put back to compiled.
        await this.eventManager.startup(this.eventContext());
        this.mujoco.mj_forward(this.mjModel, this.mjData);
      }
      this.jointBias = buildJointBias(config);
      this.clipActions = readClipActions(config.clip_actions);
      this.raycastSensors = structured.raycast;
      this.contactSensors = new ContactSensorSet(structured.contact, budget);
      this.cameraSensors = new CameraSensorSet(structured.camera, (view) =>
        this.renderSensorView(view),
      );
      if (this.cameraSensors.size > 0 && this.bodies) {
        const groups = this.cameraSensors.geomGroups();
        addSensorGeomMeshes(
          this.mujoco,
          this.mjModel,
          { bodies: this.bodies },
          groups,
          this.renderer.capabilities,
        );
        this.cameraFeeds.load(
          this.cameraSensors.feeds(this.mjModel),
          this.mjModel,
          this.mujocoRoot ?? this.scene,
        );
      }
      this.debugVizSet.load(config.debug_vis, this.mujoco, this.mujocoRoot ?? this.scene);
      // Metadata comes from policy.json, bytes from the app; merge them by name.
      if (Array.isArray(config.motions)) {
        const dataByName = new Map(policy.motions.map((m) => [m.name, m.data]));
        config.motions = config.motions.map((motion) => ({
          ...motion,
          data: dataByName.get(motion.name),
        }));
      }
      if (config.commands?.motion && Array.isArray(config.motions)) {
        config.commands.motion = {
          ...config.commands.motion,
          motions: config.motions,
        };
      }
      this.initialQpos = Array.isArray(config.initial_qpos) ? (config.initial_qpos as number[]) : null;
      this.initialQvel = Array.isArray(config.initial_qvel) ? (config.initial_qvel as number[]) : null;
      // The first reset's sim reset and events; its term resets follow once the terms exist.
      await this.resetSimulationState();

      // Initialize commands from policy config if present
      if (config.commands && typeof config.commands === 'object') {
        this.initializeCommandsFromConfig(config.commands as CommandsConfig, {
          mujoco: this.mujoco,
          mjModel: this.mjModel,
          mjData: this.mjData,
          scene: this.scene,
          bodies: this.bodies,
          mujocoRoot: this.mujocoRoot,
          requestReset: () => this.resetSimulation(),
          resetActuators: () => this.actionManager?.resetActuators(),
          // Traced commands run a graph per frame off these.
          rng: this.termRng,
          onnxSessions: this.policyGraphs,
          readOnnxSlot: this.readOnnxSlot,
          maxInflatedBytes: this.archive?.maxInflatedBytes,
        });
        const motionTerm = this.commandManager.getTerm('motion');
        if (isMotionCommandTerm(motionTerm)) {
          await motionTerm.setSelectedMotion(
            config.motions?.find((motion) => motion.default)?.name
              ?? config.motions?.[0]?.name
              ?? null
          );
        }
        this.mujoco.mj_forward(this.mjModel, this.mjData);
        this.updateCachedState();
      }

      if (
        !(config.policy_num_actions as number | undefined) &&
        (!config.policy_joint_names || config.policy_joint_names.length === 0)
      ) {
        throw new Error('Policy config missing policy_joint_names.');
      }

      const runner = new PolicyRunner(config, {
        policyModules: {
          tracking: TrackingPolicy,
          locomotion: LocomotionPolicy,
        },
        observations: { ...this.policyPlugins.observations },
        // Custom terms read clip bytes via `runner.getMotionData` rather than fetching.
        motions: policy.motions,
        onnxSessions: this.policyGraphs,
        readOnnxSlot: this.readOnnxSlot,
        budget,
        rng: this.termRng,
      });

      await runner.init({
        mujoco: this.mujoco,
        mjModel: this.mjModel,
        mjData: this.mjData,
        scene: this.scene,
        commandManager: this.commandManager,
      });

      // Await observation preloads so clip-based obs don't return zeros on the first step.
      await runner.preloadAll();

      this.policyRunner = runner;
      this.policyStateBuilder = new PolicyStateBuilder(
        this.mujoco,
        this.mjModel,
        this.mjData,
        runner.getPolicyJointNames()
      );

      // The rest of the first reset, in mjlab's order: observations, actions, then commands.
      const state = this.policyStateBuilder.build();
      this.policyRunner.reset(state);
      const actuators = this.buildActuators(config, policy.graphs ?? []);
      const actions = this.buildActionManager(config, runner, this.policyStateBuilder, budget, actuators);
      await actions?.reset();
      // Before the commands' reset, which can read an action term.
      this.actionManager = actions;
      await this.commandManager.resetTerms();
      this.mujoco.mj_forward(this.mjModel, this.mjData);
      this.updateCachedState();

      // Initialize termination manager if termination config is present
      if (config.terminations && Object.keys(config.terminations).length > 0) {
        this.terminationManager = new TerminationManager(
          config.terminations,
          { ...this.policyPlugins.terminations },
          runner,
          {
            onnxSessions: this.policyGraphs,
            readOnnxSlot: this.readOnnxSlot,
            episodeLength: () => this.episodeLength,
            stepDt: this.timestep * this.decimation,
            onActivity: this.onTermActivity,
          }
        );
        for (const [name, override] of this.termOverrides.terminationEntries()) {
          this.terminationManager.setOverride(name, override);
        }
        console.log(`[TerminationManager] ${this.terminationManager.size} termination term(s) loaded`);
      }

      const module =
        kept?.module ?? new OnnxModule(policy.onnx, { in_keys: config.in_keys, out_keys: config.out_keys });
      if (module !== kept?.module) await module.init();
      this.onnxModule = module;
      this.onnxInputDict = module.initInput();

      console.log('[PolicyRunner] config loaded', {
        obsSize: runner.getObservationSize(),
        obsLayout: runner.getObservationLayout(),
        pdEnabled: this.actionManager !== null,
      });
    } catch (error) {
      // Everything above is load-bearing, so rethrow rather than report success, and
      // clear the partially-assigned fields so a failure leaves no policy, not half of one.
      await kept?.module?.dispose();
      this.policyRunner = null;
      this.policyStateBuilder = null;
      this.actionManager = null;
      this.onnxModule = null;
      this.onnxInputDict = null;
      this.terminationManager = null;
      this.eventManager = null;
      this.currentPolicy = null;
      this.sceneHasPolicy = false;
      throw error;
    }
  }

  /**
   * The policy's traced actuator laws, each over the model addresses of its joints, or
   * null when it has none (a document before format 11, or a robot of builtin actuators).
   */
  private buildActuators(
    config: PolicyConfig,
    graphs: ReadonlyArray<{ name: string; data: ArrayBuffer }>,
  ): ActuatorSet | null {
    const entries = Object.entries(config.actuators ?? {});
    if (entries.length === 0 || !this.mjModel || !this.mjData) return null;
    const bytes = new Map(graphs.map((g) => [g.name, g.data]));
    const actuators = entries.map(([name, entry]) => {
      const data = bytes.get(entry.onnx);
      if (!data) throw new Error(`Actuator "${name}": its graph ${entry.onnx} did not load.`);
      const mapping = new PolicyStateBuilder(this.mujoco, this.mjModel!, this.mjData!, entry.joints).getControlMapping();
      if (!mapping) throw new Error(`Actuator "${name}": a joint of ${entry.joints.join(', ')} has no actuator to drive.`);
      const graph = ActuatorGraph.fromOnnx(data, entry.joints.length, name, entry.state_fields);
      return { name, graph, ...mapping };
    });
    console.log(`[ActuatorSet] ${actuators.length} actuator law(s) loaded`);
    return new ActuatorSet(actuators);
  }

  private buildActionManager(
    config: PolicyConfig,
    runner: PolicyRunner,
    stateBuilder: PolicyStateBuilder,
    budget: BufferBudget,
    actuators: ActuatorSet | null = null,
  ): ActionManager | null {
    const jointNames = runner.getPolicyJointNames();
    const targetActuator = this.targetActuatorTest();

    const buildEntry = (
      termKey: string,
      controlType: string,
      mapping: {
        ctrlAdr: number[];
        qposAdr: number[];
        qvelAdr: number[];
        actionIndices: number[];
        jointNames?: string[];
      },
      actionTerm: ActionConfigEntry,
      useDefaultOffset: boolean,
    ): ResolvedActionTerm => {
      const n = mapping.qposAdr.length;
      const subsetJointNames = mapping.jointNames ?? mapping.actionIndices.map((i) => jointNames[i]);

      const actionScale = this.normalizeControlArray(actionTerm.scale, n, 1.0, subsetJointNames);
      const actionOffset = this.normalizeControlArray(actionTerm.offset, n, 0.0, subsetJointNames);

      // Default pose and encoder bias are indexed by policy joint, not command joint.
      const defaultJointPos = new Float32Array(n);
      const encoderBias = new Float32Array(n);
      if (!mapping.jointNames) {
        const allDefaultJointPos = useDefaultOffset
          ? runner.getDefaultJointPos()
          : new Float32Array(jointNames.length);
        const allEncoderBias = Array.isArray(config.encoder_bias)
          ? Float32Array.from(config.encoder_bias)
          : new Float32Array(jointNames.length);
        for (let i = 0; i < n; i++) {
          defaultJointPos[i] = allDefaultJointPos[mapping.actionIndices[i]];
          encoderBias[i] = allEncoderBias[mapping.actionIndices[i]] ?? 0.0;
        }
      }

      const kp = this.normalizeControlArray(actionTerm.stiffness, n, 0.0, subsetJointNames);
      const kd = this.normalizeControlArray(actionTerm.damping, n, 0.0, subsetJointNames);
      // A DC motor's torque-speed curve; Infinity leaves any other motor unclipped.
      const curve =
        actionTerm.saturation_effort !== undefined && actionTerm.velocity_limit !== undefined
          ? {
              saturationEffort: this.normalizeControlArray(actionTerm.saturation_effort, n, Infinity, subsetJointNames),
              velocityLimit: this.normalizeControlArray(actionTerm.velocity_limit, n, Infinity, subsetJointNames),
            }
          : {};
      // Pattern-keyed, unlike the exact-name siblings above.
      const { clipLo, clipHi } = resolveActionClip(actionTerm.clip, subsetJointNames, n);

      const kind = targetKind(controlType);
      const actuatorTargets = actuators ? mapping.qposAdr.map((adr) => actuators.targetOf(adr, kind)) : undefined;
      const positionActuator = mapping.ctrlAdr.map(targetActuator);
      const isPosition = positionActuator.some(Boolean);
      const isMotor = positionActuator.some((v) => !v);
      if (isPosition && isMotor) {
        console.warn(`[PolicyRunner] Action term "${termKey}": mixed actuator types detected.`);
      }
      const gain = controlType === 'joint_velocity' ? kd : kp;
      const bareMotor = positionActuator.some((v, i) => !v && !actuatorTargets?.[i]);
      if (bareMotor && controlType !== 'torque' && gain.every((v) => v === 0)) {
        console.error(
          `[PolicyRunner] Action term "${termKey}": motor actuators with no ` +
          `${controlType === 'joint_velocity' ? 'damping' : 'stiffness'}, so every ctrl ` +
          'will be zero. Set `stiffness`/`damping` on the action term.'
        );
      }
      console.log(
        `[PolicyRunner] Action term "${termKey}" (${controlType}): ${n} joint(s), ` +
        `mode: ${
          actuatorTargets?.some(Boolean)
            ? 'actuator law (ctrl=traced torque)'
            : isPosition
              ? 'actuator (ctrl=target)'
              : 'motor (ctrl=torque, external PD)'
        }`
      );

      return {
        controlType,
        ctrlAdr: mapping.ctrlAdr,
        qposAdr: mapping.qposAdr,
        qvelAdr: mapping.qvelAdr,
        actionIndices: mapping.actionIndices,
        actionScale,
        actionOffset,
        defaultJointPos,
        encoderBias,
        positionActuator,
        kp,
        kd,
        ...curve,
        muscleMode: 'sigmoid' as MuscleMode,
        muscleCtrlLo: EMPTY_CTRL_RANGE,
        muscleCtrlHi: EMPTY_CTRL_RANGE,
        clipLo,
        clipHi,
        processed: new Float32Array(n),
        active: false,
        ...substepOptions(actionTerm, subsetJointNames, termKey, this.termRng, budget),
        ...(actuatorTargets ? { actuatorTargets } : {}),
      };
    };

    // Legacy path: no `actions` block, use flat top-level fields
    const actionsConfig = config.actions;
    if (!actionsConfig || Object.keys(actionsConfig).length === 0) {
      const controlType = config.control_type ?? 'joint_position';
      if (controlType !== 'joint_position' && controlType !== 'torque') {
        console.warn(`[PolicyRunner] Unsupported control_type: ${controlType}`);
        return null;
      }
      const baseMapping = stateBuilder.getControlMapping();
      if (!baseMapping) {
        console.warn('[PolicyRunner] Failed to build control mapping.');
        return null;
      }
      const mapping = {
        ...baseMapping,
        actionIndices: Array.from({ length: baseMapping.qposAdr.length }, (_, i) => i),
      };
      const legacy: ActionConfigEntry = {
        type: controlType,
        scale: config.action_scale,
        stiffness: config.stiffness,
        damping: config.damping,
      };
      return new ActionManager(
        [{ name: 'legacy', term: buildEntry('legacy', controlType, mapping, legacy, true) }],
        actuators,
      );
    }

    // Multi-term path: iterate every entry in the `actions` block
    const results: ManagedActionTerm[] = [];

    for (const [termKey, actionTerm] of Object.entries(actionsConfig)) {
      const controlType = actionTerm.type ?? 'joint_position';
      if (!SUPPORTED_CONTROL_TYPES.has(controlType)) {
        console.warn(`[PolicyRunner] Action term "${termKey}": unsupported type "${controlType}", skipping.`);
        continue;
      }

      const patterns = actionTerm.actuator_names ?? ['.*'];

      if (controlType === 'muscle_activation') {
        const muscleMapping = stateBuilder.getCtrlMappingByActuatorNames(patterns);
        if (!muscleMapping) {
          console.warn(`[PolicyRunner] Action term "${termKey}": no actuators matched patterns [${patterns.join(', ')}], skipping.`);
          continue;
        }
        const n = muscleMapping.ctrlAdr.length;
        const actionScale = this.normalizeControlArray(actionTerm.scale, n, 1.0);
        const actionOffset = this.normalizeControlArray(actionTerm.offset, n, 0.0);
        const muscleMode = readMuscleMode(actionTerm as Record<string, unknown>);
        // `direct` writes the raw action, so it needs each actuator's own range.
        const ctrlRange = this.mjModel?.actuator_ctrlrange;
        const ctrlLoRange = new Float32Array(n);
        const ctrlHiRange = new Float32Array(n);
        for (let i = 0; i < n; i++) {
          const adr = muscleMapping.ctrlAdr[i];
          ctrlLoRange[i] = ctrlRange?.[2 * adr] ?? -1;
          ctrlHiRange[i] = ctrlRange?.[2 * adr + 1] ?? 1;
        }
        console.log(
          `[PolicyRunner] Action term "${termKey}" (muscle_activation): ${n} actuator(s), mode=${muscleMode}`
        );
        results.push({
          name: termKey,
          term: {
            controlType,
            ctrlAdr: muscleMapping.ctrlAdr,
            qposAdr: [],
            qvelAdr: [],
            actionIndices: muscleMapping.actionIndices,
            actionScale,
            actionOffset,
            defaultJointPos: new Float32Array(n),
            encoderBias: new Float32Array(n),
            positionActuator: new Array(n).fill(false),
            kp: new Float32Array(n),
            kd: new Float32Array(n),
            muscleMode,
            muscleCtrlLo: ctrlLoRange,
            muscleCtrlHi: ctrlHiRange,
            ...resolveActionClip(
              actionTerm.clip,
              muscleMapping.ctrlAdr.map((_, i) => patterns[i] ?? ''),
              n
            ),
            processed: new Float32Array(n),
            active: false,
            rampFrom: null,
            holdS: null,
            holding: false,
            delays: [],
          },
        });
        continue;
      }

      // If actuator_names is absent or [".*"], match all joints (backward-compatible).
      const isMatchAll = patterns.length === 1 && patterns[0] === '.*';

      let mapping: Parameters<typeof buildEntry>[2] | null;

      if (controlType === 'joint_position_command') {
        mapping = stateBuilder.getModelControlMappingFor(patterns);
        const commandName = String(actionTerm.command_name);
        const width = this.commandManager.getCommand(commandName).length;
        if (mapping && width !== mapping.qposAdr.length) {
          console.error(
            `[PolicyRunner] Action term "${termKey}": command "${commandName}" is ${width} ` +
            `wide but the term drives ${mapping.qposAdr.length} joint(s), skipping.`
          );
          continue;
        }
      } else if (isMatchAll) {
        const baseMapping = stateBuilder.getControlMapping();
        if (!baseMapping) {
          console.warn(`[PolicyRunner] Action term "${termKey}": failed to build control mapping, skipping.`);
          continue;
        }
        mapping = {
          ...baseMapping,
          actionIndices: Array.from({ length: baseMapping.qposAdr.length }, (_, i) => i),
        };
      } else {
        mapping = stateBuilder.getControlMappingFor(patterns, jointNames);
      }
      if (!mapping) {
        console.warn(`[PolicyRunner] Action term "${termKey}": no joints matched patterns [${patterns.join(', ')}], skipping.`);
        continue;
      }

      // A velocity term's default offset is a velocity, already folded into `offset`; a
      // reference term holds the default pose only until its clip loads.
      const useDefaultOffset = controlType === 'joint_velocity'
        ? false
        : controlType === 'joint_position_reference'
          ? true
          : actionTerm.use_default_offset !== undefined
            ? actionTerm.use_default_offset
            : controlType === 'joint_position';

      const entry = buildEntry(termKey, controlType, mapping, actionTerm, useDefaultOffset);
      if (controlType === 'joint_position_reference' || controlType === 'joint_position_command') {
        entry.commandName = String(actionTerm.command_name ?? 'motion');
      }
      const traced = actionTerm.process ? this.buildTracedProcess(termKey, actionTerm) : null;
      if (actionTerm.process && !traced) continue;
      results.push({ name: termKey, term: entry, traced });
    }

    if (results.length === 0) {
      console.warn('[PolicyRunner] No valid action terms found in config.actions.');
      return null;
    }
    return new ActionManager(results, actuators);
  }

  /** `isTargetActuator` against the loaded model, with this MuJoCo build's bias values. */
  private targetActuatorTest(): (adr: number) => boolean {
    const bias = {
      affine: this.mujoco.mjtBias?.mjBIAS_AFFINE?.value ?? 1,
      dcMotor: this.mujoco.mjtBias?.mjBIAS_DCMOTOR?.value ?? 3,
    };
    return (adr) => (this.mjModel ? isTargetActuator(this.mjModel, adr, bias) : false);
  }

  /** A traced term's process (and reset) graph, or `null` with an error when one is missing. */
  private buildTracedProcess(termKey: string, actionTerm: ActionConfigEntry): OnnxActionProcess | null {
    const process = actionTerm.process as OnnxActionProcessConfig;
    const reset = (actionTerm.reset as OnnxActionGraphConfig | undefined) ?? null;
    const processSession = this.policyGraphs.get(process.onnx);
    const resetSession = reset ? this.policyGraphs.get(reset.onnx) : null;
    if (!processSession || (reset && !resetSession)) {
      console.error(`[PolicyRunner] Action term "${termKey}": its traced graph did not load, skipping.`);
      return null;
    }
    return new OnnxActionProcess(termKey, process, reset, {
      process: processSession,
      reset: resetSession,
      rng: this.termRng,
      readSlot: this.readOnnxSlot,
    });
  }

  private normalizeControlArray(
    values: number[] | number | Record<string, number> | undefined,
    length: number,
    fallback: number,
    jointNames?: string[]
  ): Float32Array {
    const output = new Float32Array(length);
    output.fill(fallback);
    if (typeof values === 'number') {
      output.fill(values);
      return output;
    }
    if (Array.isArray(values)) {
      for (let i = 0; i < length; i++) {
        output[i] = typeof values[i] === 'number' ? values[i] : fallback;
      }
      return output;
    }
    if (values !== null && typeof values === 'object' && jointNames) {
      for (const [name, val] of Object.entries(values)) {
        const idx = jointNames.indexOf(name);
        if (idx >= 0 && idx < length) {
          output[idx] = val;
        } else {
          console.warn(`[PolicyRunner] Joint name "${name}" is not one of the term's joints; skipping.`);
        }
      }
      return output;
    }
    return output;
  }

  /**
   * Put the sim back to its initial state, fire `mode="reset"` events, then reset the
   * observations, the action terms and the command terms, in mjlab's order (see
   * `resetChain`).
   *
   * The sim state resets synchronously, before the first `await`, so a caller that
   * cannot await still gets an immediately-reset sim. Pass `forward: false` when the
   * caller runs its own `mj_forward` right after.
   */
  private async resetSimulationState({ forward = true }: { forward?: boolean } = {}): Promise<void> {
    if (!this.mjModel || !this.mjData) {
      return;
    }
    if (this.mjModel.nkey > 0) {
      this.mujoco.mj_resetDataKeyframe(this.mjModel, this.mjData, 0);
    } else {
      this.mujoco.mj_resetData(this.mjModel, this.mjData);
    }
    if (this.initialQpos) {
      const qpos = this.mjData.qpos;
      for (let i = 0; i < Math.min(this.initialQpos.length, this.mjModel.nq); i++) {
        qpos[i] = this.initialQpos[i];
      }
    }
    if (this.initialQvel) {
      const qvel = this.mjData.qvel;
      for (let i = 0; i < Math.min(this.initialQvel.length, this.mjModel.nv); i++) {
        qvel[i] = this.initialQvel[i];
      }
    }
    // After the qpos writes above, which do not cover the injected hand bodies.
    if (this.modelHasHands) this.handMocap.park(this.mjData);
    this.interaction.onReset();
    // With the sim state, as mjlab does: a force from before the reset would otherwise
    // keep an `illegal_contact` term firing.
    this.contactSensors.reset();
    // mjlab's `scene.reset` resets the actuators' command delays and targets with the entity.
    this.actionManager?.resetActuators();
    // Reset with the sim state, not the terms: it reads nothing from the scene.
    if (this.onnxModule) {
      this.onnxInputDict = this.onnxModule.initInput();
    }
    this.onnxTimeStep = 0;
    // Before the reset terms, not after as in mjlab: the loop may step while a UI reset's
    // terms run, and zeroing after them would drop that step. No reset term reads it: the
    // build refuses a traced action reset that does.
    this.episodeLength = 0;
    this.episodeCount += 1;
    this.frozenBy = null;
    // Settles a reset already asked for, so a frozen term's owed reset does not land again.
    this.requests.cancelResets();
    this.resetOwed = false;
    this.notifyMdp();
    // A reset landing between two slices drops the rest of the control step.
    this.controlStep.restart();
    this.lastSimState.bodies.clear();

    await applyResetTerms({
      events: this.eventManager,
      policy: this.policyRunner,
      actions: this.actionManager,
      commands: this.commandManager,
      context: this.eventContext(),
      // A thunk so it reads state after the events land.
      buildState: () => this.policyStateBuilder?.build(),
    });

    // Re-checked: the scene can be disposed while the reset events are in flight.
    if (forward && this.mjModel && this.mjData) {
      this.mujoco.mj_forward(this.mjModel, this.mjData);
      this.updateCachedState();
    }
  }

  /**
   * Physics steps `from` up to `to` of the control step under way; true when `mj_step` reset
   * the data itself.
   */
  private executeSimulationSteps(from: number, to: number): boolean {
    if (!this.mjModel || !this.mjData) {
      return false;
    }
    if (from === 0) {
      // Viewer-only: pointer modes and tracked hands, not part of the MDP.
      this.interaction.preStep();
      if (this.modelHasHands) this.handMocap.update(this.mjModel, this.mjData);
    }

    return stepPhysics(
      this.mujoco,
      this.mjModel,
      this.mjData,
      this.actionManager?.terms ?? [],
      this.decimation,
      undefined,
      // Per substep, not per control step, as mjlab rolls it from
      // `scene.update(dt=physics_dt)` inside its own decimation loop.
      this.contactSensors.size > 0 ? () => this.advanceContactSensors() : undefined,
      from,
      to,
      this.actionManager?.actuators ?? null,
    );
  }

  /**
   * mjlab's `action_manager.process_action`: every term's targets for this control step,
   * from the action just stored, before the substeps apply them. `fresh` is false when
   * inference stored no new action this step.
   */
  private async processActions(fresh: boolean): Promise<void> {
    // Held across the await: `setPolicy` can swap the manager mid-step.
    const actions = this.actionManager;
    if (!actions) return;
    this.refreshActionCommands(actions);
    try {
      await actions.process(
        this.policyRunner?.getLastActions() ?? EMPTY_ACTIONS,
        { episodeLength: this.episodeLength, stepDt: this.timestep * this.decimation },
        { fresh },
      );
    } catch (error) {
      console.error('[ActionManager] processing the action failed:', error);
    }
  }

  /** Hands each command-reading term this step's value, so `processAction` needs no command manager. */
  private refreshActionCommands(actions: ActionManager): void {
    for (const term of actions.terms) {
      if (term.commandName === undefined) continue;
      const command = this.commandManager.getTerm(term.commandName);
      if (term.controlType === 'joint_position_command') {
        term.commandValue = command?.getCommand() ?? null;
      } else {
        term.referenceJointPos = command?.getStateField?.('tracked_joint_pos') ?? null;
      }
    }
  }

  private advanceContactSensors(): void {
    if (!this.mjModel || !this.mjData) return;
    const mjModel = this.mjModel;
    this.contactSensors.advance(mjModel, this.mjData, (sensor) =>
      sensorWindow(mjModel, sensor),
    );
  }

  /** Run the policy and store its action; true only when this step stored a new one. */
  private async runOnnxInference(obs: Record<string, Float32Array>): Promise<boolean> {
    const module = this.onnxModule;
    if (!module || !this.policyRunner || this.onnxInferencing) {
      return false;
    }

    this.onnxInferencing = true;
    try {
      if (!this.onnxInputDict) {
        this.onnxInputDict = module.initInput();
      }
      const { Tensor } = getOrt();
      const input: Record<string, ort.Tensor> = { ...this.onnxInputDict };
      if (module.inKeys.includes('time_step')) {
        input.time_step = new Tensor('float32', new Float32Array([this.onnxTimeStep]), [1, 1]);
      }
      for (const [key, value] of Object.entries(obs)) {
        input[key] = new Tensor('float32', value, module.inputDims(key, value.length));
      }
      for (const key of module.inKeys) {
        if (!input[key]) {
          console.warn('[PolicyRunner] Missing ONNX input:', {
            key,
            available: Object.keys(input),
          });
          return false;
        }
      }

      const [result, carry] = await module.runInference(input);
      // `setPolicy` swapped the policy mid-run: this output is the old one's.
      if (this.onnxModule !== module) {
        return false;
      }
      if (Object.keys(carry).length > 0) {
        this.onnxInputDict = { ...this.onnxInputDict, ...carry };
      }
      if (module.inKeys.includes('time_step')) {
        this.onnxTimeStep += 1;
      }

      const outKey = module.outKeys[0];
      const actionTensor = result.action ?? (outKey ? result[outKey] : null) ?? result.policy ?? null;
      if (!actionTensor) {
        return false;
      }

      const raw = actionTensor.data as Float32Array | number[];
      const action = ArrayBuffer.isView(raw) ? new Float32Array(raw) : Float32Array.from(raw);
      const expectedActionCount = this.policyRunner?.getNumActions() ?? 0;
      if (this.actionManager && action.length !== expectedActionCount) {
        console.warn('[PolicyRunner] Action size mismatch:', {
          expected: expectedActionCount,
          got: action.length,
        });
        return false;
      }
      // Before `setLastActions`, which is what both the action terms and the
      // `action` observation slot read, mirroring rsl-rl, where the clamp lands
      // ahead of `env.step` and so ahead of the action manager recording the action.
      clampActions(action, this.clipActions);
      this.policyRunner.setLastActions(action);
      // So the same error, recurring after a recovery, is logged again.
      this.lastInferenceError = null;
      return true;
    } catch (error) {
      // An error, not a warning: until it clears, the policy acts no more.
      const message = String(error);
      if (message !== this.lastInferenceError) {
        this.lastInferenceError = message;
        console.error('[PolicyRunner] ONNX inference failed; the last action holds:', error);
      }
      return false;
    } finally {
      this.onnxInferencing = false;
    }
  }

  private updateCachedState(): void {
    if (!this.mjModel || !this.mjData || !this.bodies) {
      return;
    }
    const dynamicBodyIds = this.dynamicBodyIds;
    for (let b = 0; b < this.mjModel.nbody; b++) {
      if (dynamicBodyIds && !dynamicBodyIds.has(b)) {
        continue;
      }
      if (this.bodies[b]) {
        if (!this.lastSimState.bodies.has(b)) {
          this.lastSimState.bodies.set(b, {
            position: new THREE.Vector3(),
            quaternion: new THREE.Quaternion(),
          });
        }
        const state = this.lastSimState.bodies.get(b) as BodyState;
        getPosition(this.mjData.xpos, b, state.position);
        getQuaternion(this.mjData.xquat, b, state.quaternion);
      }
    }

    this.muscles?.update(this.mjData);
    snapshotTendons(this.mjData, this.lastSimState.tendons);
    this.mujocoRoot?.deformables?.snapshot(this.mjData);
  }

  private applyViewerConfig(config: ViewerConfig | null): void {
    this.cameraState = applyViewerConfig(
      config,
      this.camera,
      this.controls,
      this.mjModel,
      this.mjData,
      this.injectedBodyIds,
    );
  }

  /** Hand bones and the pointer's grab anchor, once the model is built. */
  private collectInjectedBodyIds(): Set<number> {
    const ids = new Set<number>(this.handMocap.bodyIds());
    if (this.mjModel && this.grabInjected) {
      const anchor = this.mujoco.mj_name2id(
        this.mjModel,
        this.mujoco.mjtObj.mjOBJ_BODY.value,
        POINTER_ANCHOR_BODY,
      );
      if (anchor > 0) ids.add(anchor);
    }
    return ids;
  }

  private computeDynamicBodyIds(mjModel: MjModel): Set<number> {
    const dynamic = new Set<number>();
    for (let bodyId = 1; bodyId < mjModel.nbody; bodyId++) {
      let current = bodyId;
      while (current > 0) {
        if (mjModel.body_jntnum[current] > 0) {
          dynamic.add(bodyId);
          break;
        }
        current = mjModel.body_parentid[current];
      }
    }
    return dynamic;
  }

  /**
   * A hand bone is resized every frame, but `CapsuleGeometry` is built once at load, so
   * the drawn capsule has to be remade to keep its ends on the joints. A no-op unless
   * `handMocap.ts`'s debug switch is drawing the bones: with it off they have no mesh.
   */
  private resizeHandBoneMeshes(): void {
    if (!this.mjModel || !this.bodies) {
      return;
    }
    for (const bodyId of this.handMocap.bodyIds()) {
      const mesh = this.bodies[bodyId]?.children[0] as THREE.Mesh | undefined;
      const geomId = mesh?.userData.geomId as number | undefined;
      if (!mesh || geomId === undefined) {
        continue;
      }
      const half = this.mjModel.geom_size[geomId * 3 + 1];
      // Half a millimetre is under what a headset resolves, and it keeps tracking noise
      // from rebuilding every geometry every frame.
      if (Math.abs(half - ((mesh.userData.drawnHalf as number) ?? 0)) < 0.0005) {
        continue;
      }
      mesh.userData.drawnHalf = half;
      mesh.geometry.dispose();
      mesh.geometry = new THREE.CapsuleGeometry(
        this.mjModel.geom_size[geomId * 3],
        half * 2.0,
        20,
        20
      );
    }
  }

  /** A camera sensor's view of the state the observation reads, not the last frame drawn. */
  private renderSensorView(view: SensorCameraView): Uint8Array | null {
    if (!this.mjModel || !this.mjData || !this.bodies) return null;
    for (const [id, body] of Object.entries(this.bodies)) {
      getPosition(this.mjData.xpos, Number(id), body.position);
      getQuaternion(this.mjData.xquat, Number(id), body.quaternion);
    }
    this.mujocoRoot?.deformables?.snapshot(this.mjData);
    this.mujocoRoot?.deformables?.update();
    updateLightsFromData(this.mujoco, this.mjData, this.lights);
    this.sensorCameraRenderer ??= new SensorCameraRenderer(this.renderer, this.scene, (useShadows, draw) =>
      this.robotThrough.asOwn(() => (this.sceneGraphics ? this.sceneGraphics.asSensor(useShadows, draw) : draw())),
    );
    const pixels = this.sensorCameraRenderer.render(view, this.mjModel, this.mjData, this.lights);
    this.cameraFeeds.update(view.cameraId, pixels, view.width, view.height);
    return pixels;
  }

  private syncStaticBodiesFromData(): void {
    if (!this.mjModel || !this.mjData || !this.bodies) {
      return;
    }
    const dynamicBodyIds = this.dynamicBodyIds;
    for (let bodyId = 0; bodyId < this.mjModel.nbody; bodyId++) {
      if (dynamicBodyIds?.has(bodyId)) {
        continue;
      }
      const body = this.bodies[bodyId];
      if (!body) {
        continue;
      }
      getPosition(this.mjData.xpos, bodyId, body.position);
      getQuaternion(this.mjData.xquat, bodyId, body.quaternion);
    }
  }

  private onXrSessionStart = (): void => {
    // A gesture held into the session would keep pulling with no cursor to show it.
    this.interaction.cancel();
    // The orbit target can keep tracking a moving body during the session.
    this.preXrCamera = {
      offset: this.camera.position.clone().sub(this.controls.target),
      fov: this.camera.fov,
    };
    this.xrClock.start();
    this.xrFirstFrame = true;
    // Blend mode rather than which button was pressed: anything but `opaque` composites
    // the room in behind the scene, so the scene has to stop covering it.
    const passthrough = this.renderer.xr.getEnvironmentBlendMode() !== 'opaque';
    if (passthrough) {
      this.passthrough.enter();
    }
    this.groundsRig = !passthrough;
    if (this.groundsRig) {
      // Where the viewer config points the desktop camera, beside the tracked body: the
      // world origin is a terrain generator's base plane, not a place to stand.
      this.xrRig.position.set(this.camera.position.x, 0, this.camera.position.z);
    }
  };

  private onXrSessionEnd = (): void => {
    this.passthrough.exit();
    this.groundsRig = false;
    this.xrClock.stop();
    // Back to the origin, so the desktop camera is handed back where it was.
    this.xrRig.position.set(0, 0, 0);
    this.xrRig.quaternion.identity();
    if (this.preXrCamera) {
      this.camera.position.copy(this.controls.target).add(this.preXrCamera.offset);
      this.camera.fov = this.preXrCamera.fov;
      this.camera.updateProjectionMatrix();
      this.preXrCamera = null;
    }
    this.controls.update();
    // `onXrSessionClosed` has already reported the headset's field of view.
    this.onXrChange?.();
  };

  private updateNearPlane(): void {
    const distance = this.camera.position.distanceTo(this.controls.target);
    const near = nearPlane(distance, this.znear, this.renderer.xr.isPresenting);
    if (near === this.camera.near) return;
    this.camera.near = near;
    this.camera.updateProjectionMatrix();
  }

  private render = (): void => {
    this.debugVizSet.update();

    // In a session the head pose owns the camera, and OrbitControls stays out of it, or its
    // next update rebuilds the orbit from the head.
    const presenting = this.renderer.xr.isPresenting;
    if (this.mjData) {
      if (this.cameraTracking) {
        updateCameraFromData(this.mjData, this.camera, this.controls, this.cameraState, presenting);
      }
    }
    if (presenting) {
      const seconds = Math.min(this.xrClock.getDelta(), MAX_XR_FRAME_SECONDS);
      if (this.xrFirstFrame) {
        this.xrFirstFrame = false;
      } else {
        updateXrLocomotion(this.xrRig, this.camera, this.renderer.xr.getSession(), seconds);
        if (this.groundsRig) {
          updateRigGrounding(
            this.xrRig,
            this.camera,
            this.mujoco,
            this.mjModel,
            this.mjData,
            seconds
          );
        }
      }
    } else {
      this.controls.update();
    }
    this.updateNearPlane();

    if (this.mjModel && this.mjData && this.bodies) {
      updateHeadlightFromCamera(this.camera, this.lights);

      for (const [b, state] of this.lastSimState.bodies) {
        const body = this.bodies[b];
        if (body) {
          body.position.copy(state.position);
          body.quaternion.copy(state.quaternion);
        }
      }
      // From the poses just drawn, so the skin is never a frame behind the robot.
      this.skin?.update(this.bodies, performance.now(), this.mjModel, this.mjData);

      this.resizeHandBoneMeshes();
      updateLightsFromData(this.mujoco, this.mjData, this.lights);
      this.cameraFeeds.pose(this.mjData);

      this.muscles?.commit(this.lastSimState.tendons);
      // Hidden under a skin: posed again from the latest snapshot once shown.
      if (this.mujocoRoot?.cylinders?.visible) {
        updateTendonRendering(
          this.mjModel,
          {
            cylinders: this.mujocoRoot.cylinders,
            spheres: this.mujocoRoot.spheres!,
          },
          this.lastSimState.tendons,
          this.muscles?.paint
        );
      }
      this.mujocoRoot?.deformables?.update();
    }

    this.interaction.frame();
    this.preview.update();
    this.sceneGraphics?.beforeRender(this.renderer, this.camera, presenting);
    this.renderer.render(this.scene, this.camera);
  };

  /**
   * Capture the current view as a JPEG Blob. Renders one frame and immediately
   * copies it into a 2D canvas in the same synchronous turn, so it works without
   * `preserveDrawingBuffer`: the WebGL drawing buffer is still intact before the
   * browser composites. Used by the upload preview's "Scan thumbnail".
   */
  async captureThumbnail(options: { maxDim?: number; quality?: number } = {}): Promise<Blob> {
    const { maxDim = 1280, quality = 0.85 } = options;
    const src = this.renderer.domElement;

    // The host may have moved the camera since the last frame.
    this.updateNearPlane();
    this.renderer.render(this.scene, this.camera);

    const sw = src.width;
    const sh = src.height;
    if (!sw || !sh) {
      throw new Error('mjswan: canvas has zero size; nothing to capture.');
    }

    const scale = Math.min(1, maxDim / Math.max(sw, sh));
    const dw = Math.max(1, Math.round(sw * scale));
    const dh = Math.max(1, Math.round(sh * scale));

    const out = document.createElement('canvas');
    out.width = dw;
    out.height = dh;
    const ctx = out.getContext('2d');
    if (!ctx) {
      throw new Error('mjswan: failed to get a 2D context for thumbnail capture.');
    }
    ctx.drawImage(src, 0, 0, dw, dh);

    return await new Promise<Blob>((resolve, reject) => {
      out.toBlob(
        (blob) => (blob ? resolve(blob) : reject(new Error('mjswan: toBlob returned null.'))),
        'image/jpeg',
        quality
      );
    });
  }

  private onWindowResize = (): void => {
    const { width, height } = this.getSize();
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
  };

  async dispose(): Promise<void> {
    this.disposed = true;
    if (this.mdpNotify !== null) clearTimeout(this.mdpNotify);
    navigator.xr?.removeEventListener('devicechange', this.onXrDeviceChange);
    // The headset would otherwise stay on a scene nothing renders any more.
    void this.xrSession?.end().catch(() => {});
    // Awaited so the loop halts before we free the state it reads.
    await this.stopForTeardown();
    this.policyRunner = null;
    this.policyStateBuilder = null;

    // Not cache-managed, so they leak across navigations unless freed here.
    const module = this.onnxModule;
    this.onnxModule = null;
    await module?.dispose();
    this.onnxInputDict = null;
    this.onnxInferencing = false;
    await this.policyGraphs.clear();
    this.modelFieldDefaults = null;
    if (this.splatMesh) {
      splatModule!.disposeSplat(this.splatMesh, this.scene);
      this.splatMesh = null;
    }
    if (this.colliderMesh) {
      colliderModule!.disposeCollider(this.colliderMesh, this.scene);
      this.colliderMesh = null;
    }
    this.disposeSkin();

    this.interaction.dispose();
    this.preview.dispose();
    this.picker.dispose();

    this.releaseModel();

    // NOTE: Do NOT dispose Three.js resources here as they may be cached The cache manager
    // will handle their disposal when evicting Just clear references
    // this.disposeThreeJSResources();

    window.removeEventListener('resize', this.onWindowResize);
    this.resizeObserver?.disconnect();
    this.resizeObserver = null;

    this.renderer.xr.removeEventListener('sessionstart', this.onXrSessionStart);
    this.renderer.xr.removeEventListener('sessionend', this.onXrSessionEnd);
    this.controls.dispose();
    this.renderer.setAnimationLoop(null);
    this.sensorCameraRenderer?.dispose();
    this.sensorCameraRenderer = null;
    this.sceneGraphics?.dispose();
    this.sceneGraphics = null;
    this.cameraFeeds.clear();
    this.renderer.dispose();

    if (this.renderer.domElement.parentElement) {
      this.renderer.domElement.parentElement.removeChild(this.renderer.domElement);
    }

    this.bodies = null;
    this.lights = [];
    this.mujocoRoot = null;
    this.dynamicBodyIds = null;
    this.lastSimState.bodies.clear();
    this.debugVizSet.clear();
    this.commandManager.dispose();
  }

  private disposeThreeJSResources(): void {
    if (!this.scene) {
      return;
    }

    this.scene.traverse((object) => {
      if ('geometry' in object && object.geometry) {
        (object.geometry as THREE.BufferGeometry).dispose();
      }
      if ('material' in object && object.material) {
        if (Array.isArray(object.material)) {
          object.material.forEach((material) => this.disposeMaterial(material));
        } else {
          this.disposeMaterial(object.material as THREE.Material);
        }
      }
    });

    while (this.scene.children.length > 0) {
      this.scene.remove(this.scene.children[0]);
    }
  }

  private disposeMaterial(material: THREE.Material): void {
    const anyMaterial = material as THREE.MeshStandardMaterial & {
      map?: THREE.Texture;
      aoMap?: THREE.Texture;
      emissiveMap?: THREE.Texture;
      metalnessMap?: THREE.Texture;
      normalMap?: THREE.Texture;
      roughnessMap?: THREE.Texture;
    };

    if (anyMaterial.map) {
      anyMaterial.map.dispose();
    }
    if (anyMaterial.aoMap) {
      anyMaterial.aoMap.dispose();
    }
    if (anyMaterial.emissiveMap) {
      anyMaterial.emissiveMap.dispose();
    }
    if (anyMaterial.metalnessMap) {
      anyMaterial.metalnessMap.dispose();
    }
    if (anyMaterial.normalMap) {
      anyMaterial.normalMap.dispose();
    }
    if (anyMaterial.roughnessMap) {
      anyMaterial.roughnessMap.dispose();
    }
    material.dispose();
  }

  private getSize(): { width: number; height: number } {
    const width = this.container.clientWidth || window.innerWidth;
    const height = this.container.clientHeight || window.innerHeight;
    return {
      width: Math.max(1, width),
      height: Math.max(1, height),
    };
  }
}
