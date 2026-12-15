/**
 * `createEngine`: the headless, instance-scoped mjswan engine.
 *
 * Wraps the React-free {@link mjswanRuntime}: loads the MuJoCo WASM module up
 * front, resolves app-supplied {@link Bytes} to concrete buffers, drives the
 * switch verbs, and folds the runtime's command events into one immutable state
 * snapshot for `subscribe`. No React, no catalog, no config.json, no fetch.
 */
import {
  mjswanRuntime,
  type ResolvedPolicy,
  type ResolvedScene,
  type ResolvedSkin,
  type ResolvedSplat,
} from '../core/engine/runtime';
import { type Bytes, resolveBytes } from '../core/utils/bytes';
import type { CommandDefinition, CommandEventListener } from '../core/command';
import type { PolicyConfig } from '../core/policy/types';
import { INTERACTION_MODES, INTERACTION_MODE_IDS } from '../core/interaction/params';
import { createSerial } from './serial';
import { FreezeTimer } from '../core/mdp/freezeTimer';
import { isFreeze, normalOnFire } from '../core/mdp/operator';
import type {
  CameraControls,
  CameraFeedControls,
  CommandControls,
  CommandDescriptor,
  CreateEngineOptions,
  DebugVisControls,
  EventControls,
  GraphicsControls,
  InteractionControls,
  MdpControls,
  MjswanEngine,
  InteractionModeId,
  MuscleControls,
  MjswanEngineState,
  PickHit,
  PolicyInput,
  PreviewControls,
  SceneInput,
  SkinInput,
  SplatInput,
  SplatTransform,
  XrControls,
  XrSessionId,
} from './types';

function toDescriptor(def: CommandDefinition): CommandDescriptor {
  const config = def.config;
  const base = { id: def.id, group: def.groupName, type: config.type, label: config.label };
  if (config.type === 'slider') {
    return {
      ...base,
      min: config.min,
      max: config.max,
      step: config.step,
      enabledWhen: config.enabled_when,
      adjustableRange: config.adjustable_range,
    };
  }
  return config.type === 'button' ? { ...base, icon: config.icon } : base;
}

/**
 * Resolve traced term graphs to bytes, in parallel. Eager unlike motions: a graph is
 * needed the moment its manager is constructed, and they are small.
 */
async function resolveGraphs(
  graphs: Record<string, Bytes> | undefined,
): Promise<Array<{ name: string; data: ArrayBuffer }>> {
  const entries = Object.entries(graphs ?? {});
  return Promise.all(
    entries.map(async ([name, bytes]) => ({ name, data: await resolveBytes(bytes) })),
  );
}

async function resolvePolicy(input: PolicyInput): Promise<ResolvedPolicy> {
  return {
    config: input.config as PolicyConfig,
    onnx: await resolveBytes(input.onnx),
    graphs: await resolveGraphs(input.graphs),
    // Motion bytes stay lazy: loaded on demand when a motion is selected.
    motions: (input.motions ?? []).map((m) => ({ name: m.name, data: m.data, default: m.default })),
    plugins: input.plugins,
  };
}

async function resolveSplat(input: SplatInput): Promise<ResolvedSplat> {
  return {
    data: await resolveBytes(input.data),
    collider: input.collider ? await resolveBytes(input.collider) : null,
    transform: input.transform,
  };
}

async function resolveSkin(input: SkinInput): Promise<ResolvedSkin> {
  return { data: await resolveBytes(input.data), config: input.config };
}

function asError(err: unknown): Error {
  return err instanceof Error ? err : new Error(String(err));
}

class Engine implements MjswanEngine {
  private readonly runtime: mjswanRuntime;
  private phase: 'running' | 'paused' = 'paused';
  private loading = false;
  private loadingMessage: string | null = null;
  /** Loads in flight: a scene load can wait behind an XR rebuild, and each clears only its own. */
  private loads = 0;
  private error: Error | null = null;
  /**
   * Scene and policy loads, motion switches and the XR rebuild each replace what the
   * others bind to the model, so they run one at a time, and `dispose` after them.
   */
  private readonly serial = createSerial();
  /** A timed freeze ends in a reset, which plays. */
  private readonly freezeTimer = new FreezeTimer(() => {
    if (this.frozenBy() !== null) this.reset();
  });
  private disposed = false;
  private state: MjswanEngineState;
  private readonly listeners = new Set<(state: MjswanEngineState) => void>();

  readonly camera: CameraControls;
  readonly graphics: GraphicsControls;
  readonly commands: CommandControls;
  readonly debugVis: DebugVisControls;
  readonly cameraFeeds: CameraFeedControls;
  readonly muscles: MuscleControls;
  readonly events: EventControls;
  readonly mdp: MdpControls;
  readonly interaction: InteractionControls;
  readonly xr: XrControls;
  readonly preview: PreviewControls;

  constructor(runtime: mjswanRuntime) {
    this.runtime = runtime;
    this.state = this.buildState();
    // The CommandManager outlives individual loads, so one listener covers every change.
    this.runtime.commands.addEventListener(this.onCommandEvent);
    // Device support resolves late, and sessions start and end outside any verb.
    this.runtime.onXrChange = () => this.refresh();
    // Terms fire and resets land inside the loop; the runtime throttles these.
    this.runtime.onMdpChange = () => this.refresh();
    // A termination's freeze pauses the loop with no verb of the host's behind it.
    this.runtime.onFreeze = (resumesAt) => {
      this.phase = 'paused';
      this.freezeTimer.set(resumesAt);
      this.refresh();
    };

    this.camera = {
      set: (view) => {
        this.runtime.setCameraView(view);
        this.refresh();
      },
      get: () => this.runtime.getCameraView(),
      frame: () => this.runtime.frameCamera(),
      setTracking: (enabled) => {
        this.runtime.setCameraTracking(enabled);
        this.refresh();
      },
    };
    this.graphics = {
      set: (input) => {
        this.runtime.setGraphics(input);
        this.refresh();
      },
      reset: () => {
        this.runtime.resetGraphics();
        this.refresh();
      },
    };
    this.commands = {
      set: (id, value) => this.runtime.commands.setValue(id, value),
      trigger: (id) => this.runtime.commands.triggerButton(id),
    };
    // A sensor or reward switch emits no command event, so these refresh themselves.
    this.debugVis = {
      setEnabled: (enabled) => {
        this.runtime.debugViz.setShown(enabled);
        this.refresh();
      },
      set: (id, enabled) => {
        this.runtime.debugViz.set(id, enabled);
        this.refresh();
      },
    };
    this.cameraFeeds = {
      attach: (id, canvas) => this.runtime.cameraFeeds.attach(id, canvas),
      setFrustum: (id, shown) => {
        this.runtime.cameraFeeds.setFrustum(id, shown);
        this.refresh();
      },
    };
    this.muscles = {
      set: (view) => {
        this.runtime.setMuscleView(view);
        this.refresh();
      },
      reset: () => {
        this.runtime.resetMuscleView();
        this.refresh();
      },
    };
    this.events = {
      // Only the arm toggle changes the snapshot; the panel reads its checkbox from it.
      fire: (name) => {
        void this.runtime.fireEvent(name);
      },
      setArmed: (name, armed) => {
        this.runtime.setEventArmed(name, armed);
        this.refresh();
      },
    };
    this.mdp = {
      terminations: {
        set: (name, patch) => {
          const next = patch.onFire === undefined ? null : normalOnFire(patch.onFire);
          const lifts = next !== null && !isFreeze(next) && this.frozenBy() === name;
          this.runtime.setTerminationOverride(name, patch);
          // Lifting the freeze that paused the simulation plays, which lands the reset it owes.
          if (lifts) this.play();
          else this.refresh();
        },
      },
      events: {
        set: (name, patch) => {
          this.runtime.setEventOverride(name, patch);
          this.refresh();
        },
        trigger: (name) => {
          void this.runtime.triggerEvent(name);
        },
      },
      clear: () => {
        const lifts = this.frozenBy() !== null;
        this.runtime.clearTermOverrides();
        if (lifts) this.play();
        else this.refresh();
      },
    };
    this.interaction = {
      // The setters refresh the snapshot themselves: the runtime emits no event for them.
      setMode: (id) => {
        this.runtime.setInteractionMode(id);
        this.refresh();
      },
      getMode: () => this.runtime.getInteractionMode(),
      setParam: (mode, name, value) => {
        this.runtime.setInteractionParam(mode, name, value);
        this.refresh();
      },
      getParams: (mode) => this.runtime.getInteractionParams(mode),
      cancel: () => this.runtime.cancelInteraction(),
    };
    this.xr = {
      enter: (id) => this.enterXr(id),
      exit: () => this.runtime.exitXr(),
      setHandTracking: (enabled) => this.runtime.setHandTracking(enabled),
    };
    this.preview = {
      show: (input) => this.runtime.showPreview(input),
      hide: () => this.runtime.hidePreview(),
      hit: (clientX, clientY) => !this.disposed && this.runtime.previewHit(clientX, clientY),
      onChange: (listener) => this.runtime.onPreviewChange(listener),
    };
  }

  pick(clientX: number, clientY: number): PickHit | null {
    return this.disposed ? null : this.runtime.pickSurface(clientX, clientY);
  }

  private onCommandEvent: CommandEventListener = () => this.refresh();

  private buildState(): MjswanEngineState {
    const cm = this.runtime.commands;
    return {
      phase: this.phase,
      loading: this.loading,
      loadingMessage: this.loadingMessage,
      error: this.error,
      commands: cm.getCommands().map(toDescriptor),
      commandValues: cm.getValues(),
      debugVis: this.runtime.debugViz.entries(),
      debugVisEnabled: this.runtime.debugViz.isShown(),
      cameraFeeds: this.runtime.cameraFeeds.list(),
      camera: { tracking: this.runtime.isCameraTracking, fovy: this.runtime.getCameraView().fovy },
      graphics: this.runtime.getGraphics(),
      graphicsAvailable: this.runtime.getGraphicsAvailable(),
      muscles: this.runtime.muscleReport,
      events: this.runtime.eventControls(),
      mdp: this.runtime.mdpReport(),
      interactions: this.runtime.interactionModes().map((mode) => ({
        ...mode,
        params: INTERACTION_MODES.find((spec) => spec.id === mode.id)?.params ?? [],
      })),
      interactionMode: this.runtime.getInteractionMode(),
      interactionParams: INTERACTION_MODE_IDS.reduce(
        (all, id) => ({ ...all, [id]: this.runtime.getInteractionParams(id) }),
        {} as Record<InteractionModeId, Readonly<Record<string, number>>>,
      ),
      xrSessions: this.runtime.xrSessions(),
      handTracking: this.runtime.handTrackingReport(),
      termSeed: this.runtime.seed,
    };
  }

  private beginLoad(message: string): void {
    this.loads += 1;
    this.loading = true;
    this.loadingMessage = message;
    this.refresh();
  }

  private endLoad(): void {
    this.loads -= 1;
    if (this.loads === 0) {
      this.loading = false;
      this.loadingMessage = null;
    }
    this.refresh();
  }

  /** Model work in turn; none starts once the engine is disposed. */
  private exclusive<T>(work: () => Promise<T>, whenDisposed: T): Promise<T> {
    return this.serial(() => (this.disposed ? Promise.resolve(whenDisposed) : work()));
  }

  private refresh(): void {
    // Nobody is listening, and the runtime may already be freed.
    if (this.disposed) return;
    this.state = this.buildState();
    for (const listener of this.listeners) {
      try {
        listener(this.state);
      } catch (err) {
        console.warn('[mjswan] subscribe listener error:', err);
      }
    }
  }

  async loadScene(input: SceneInput): Promise<void> {
    this.error = null;
    this.beginLoad('Loading scene…');
    try {
      // Resolved before taking a turn: a slow fetch must not hold up the others.
      const scene: ResolvedScene = {
        model: await resolveBytes(input.model),
        modelFormat: input.modelFormat,
        policy: input.policy ? await resolvePolicy(input.policy) : null,
        splat: input.splat ? await resolveSplat(input.splat) : null,
        skin: input.skin ? await resolveSkin(input.skin) : null,
        muscles: input.muscles ?? null,
        viewer: input.viewer ?? null,
        graphics: input.graphics ?? null,
        terrainData: input.terrainData ?? null,
        controlDt: input.controlDt ?? null,
        plugins: input.plugins,
        termDefaults: input.termDefaults ?? null,
      };
      await this.exclusive(() => this.runtime.loadEnvironment(scene), undefined);
      this.phase = this.runtime.isRunning ? 'running' : 'paused';
    } catch (err) {
      this.error = asError(err);
      throw err;
    } finally {
      this.endLoad();
    }
  }

  /**
   * Asks for the session at once, inside the host's click; only the rebuild waits its turn,
   * so a load already running delays entry.
   */
  private async enterXr(id: XrSessionId): Promise<void> {
    if (this.disposed) return;
    const request = await this.runtime.requestXr(id);
    if (!request) return;
    let rebuilt = false;
    try {
      // Not `exclusive`: after `dispose` this still has to end the granted session.
      await this.serial(() =>
        this.runtime.startXr(request, (addingHands) => {
          rebuilt = true;
          this.beginLoad(addingHands ? 'Adding tracked hands…' : 'Removing tracked hands…');
        }),
      );
    } catch (err) {
      // A failed rebuild leaves no model, which the host must hear about as a failed load.
      if (rebuilt) this.error = asError(err);
      throw err;
    } finally {
      if (rebuilt) {
        this.phase = this.runtime.isRunning ? 'running' : 'paused';
        this.endLoad();
      }
    }
  }

  async setPolicy(input: PolicyInput | null): Promise<void> {
    // Records and rethrows like `loadScene`. `refresh()` runs either way, so a rejected
    // `setPolicy` still leaves the snapshot describing what is loaded (on failure, nothing).
    try {
      const policy = input ? await resolvePolicy(input) : null;
      await this.exclusive(() => this.runtime.loadPolicyConfig(policy), undefined);
    } catch (err) {
      this.error = asError(err);
      throw err;
    } finally {
      this.refresh();
    }
  }

  async setSplat(input: SplatInput | null): Promise<void> {
    await this.runtime.setSplat(input ? await resolveSplat(input) : null);
  }

  async setSkin(input: SkinInput | null): Promise<void> {
    const skin = input ? await resolveSkin(input) : null;
    // Binds to the model, so it waits its turn; the snapshot lists its Debug Viz switch.
    await this.exclusive(() => this.runtime.setSkin(skin), undefined);
    this.refresh();
  }

  setMotion(name: string | null): Promise<boolean> {
    return this.exclusive(() => this.runtime.setSelectedMotion(name), false);
  }

  calibrateSplat(transform: SplatTransform): void {
    this.runtime.calibrateSplat(transform);
  }

  play(): void {
    this.freezeTimer.cancel();
    this.runtime.play();
    this.phase = 'running';
    this.refresh();
  }

  pause(): void {
    // A host's pause holds the frame: a timed freeze waits for play like any pause.
    this.freezeTimer.cancel();
    this.runtime.pause();
    this.phase = 'paused';
    this.refresh();
  }

  reset(): void {
    // A reset ends a freeze. Playing first lets the loop land the reset at its step boundary.
    if (this.frozenBy() !== null) this.play();
    this.runtime.resetSimulation();
  }

  /** The termination whose freeze holds the simulation paused, if one does. */
  private frozenBy(): string | null {
    return this.runtime.mdpReport().frozenBy?.term ?? null;
  }

  getState(): MjswanEngineState {
    return this.state;
  }

  subscribe(listener: (state: MjswanEngineState) => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  captureThumbnail(options?: { maxDim?: number; quality?: number }): Promise<Blob> {
    return this.runtime.captureThumbnail(options);
  }

  dispose(): void {
    this.disposed = true;
    this.freezeTimer.cancel();
    this.runtime.onFreeze = null;
    this.runtime.onXrChange = null;
    this.runtime.commands.removeEventListener(this.onCommandEvent);
    this.listeners.clear();
    // Behind the model work in flight, which would otherwise rebuild what dispose frees.
    void this.serial(() => this.runtime.dispose());
  }
}

/**
 * Prepare an engine (MuJoCo WASM + WebGL) in `element`, then `loadScene(...)`.
 * `multithreaded` lazily loads `mujoco/mt`, which needs COOP/COEP, so it is the app's call.
 */
export async function createEngine(
  element: HTMLElement,
  options: CreateEngineOptions = {},
): Promise<MjswanEngine> {
  const mujocoModule = options.multithreaded ? await import('mujoco/mt') : await import('mujoco');
  const mujoco = await mujocoModule.default();
  return new Engine(
    new mjswanRuntime(mujoco, element, options.termSeed, options.handTracking, options.archive),
  );
}
